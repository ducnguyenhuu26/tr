"""Runnable objective-matched CNN path; independent of the legacy MLP runner."""
from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset,Subset
from .cnn_v2 import RankingCNN
from .datasets_v2 import stratified_split,make_probe_bank,DatasetSpec,TinyImageNetDataset,torchvision_cifar
from .experiments import uniform_wrong_labels,atomic_save,atomic_csv,config_hash,initialize_cuda_device
from .diagnostics import aggregate_diagnostics
from .spectral_v2 import spectral_optimizer_step
from .interventions import gradients_for_task_and_local,evaluate_matched_steps,metric_interventions
from .objectives import pair_loss

def run(config,out,device="cpu",resume=False,max_hours=None):
    cfg=dict(config); out=Path(out); out.mkdir(parents=True,exist_ok=True); run_id=str(cfg.get("run_id",out.name))
    if cfg["method"] not in ("ranking_ffa","threshold_ffa","aggregate_bp"): raise ValueError("unknown method")
    if cfg["dataset"]=="synthetic":
        if cfg.get("protocol")!="smoke": raise ValueError("synthetic is restricted to smoke")
        gen=torch.Generator().manual_seed(cfg["seed"]); classes=int(cfg.get("classes",10)); count=int(cfg.get("examples",40))
        x=torch.randn(count,3,16,16,generator=gen); y=torch.arange(count)%classes
        full=TensorDataset(x,y); labels=y.tolist()
    elif cfg["dataset"] in ("cifar10","cifar100"):
        from torchvision.transforms import ToTensor
        classes=10 if cfg["dataset"]=="cifar10" else 100
        full=torchvision_cifar(cfg["dataset"],cfg.get("data_root"),train=True)
        full.transform=ToTensor(); labels=full.targets
    elif cfg["dataset"]=="tiny_imagenet":
        classes=200
        full=TinyImageNetDataset(cfg.get("data_root"),split="train",expected_classes=classes,image_size=64)
        labels=full.targets
    else: raise ValueError("unsupported dataset")
    train_ids,val_ids=stratified_split(labels,cfg["seed"],float(cfg.get("validation_fraction",.2)))
    sample_ids=getattr(full,"sample_ids",list(range(len(labels))))
    probe_count=int(cfg.get("diagnostic_per_class",1))
    image_size=64 if cfg["dataset"]=="tiny_imagenet" else (32 if cfg["dataset"].startswith("cifar") else 16)
    probes=make_probe_bank([labels[i] for i in val_ids],[sample_ids[i] for i in val_ids],DatasetSpec(cfg["dataset"],classes,3,image_size,probe_count),cfg["seed"]+101,batches=1,per_class=probe_count)
    (out/"diagnostic_samples.json").write_text(json.dumps(probes,indent=2))
    train=DataLoader(Subset(full,train_ids),batch_size=cfg["batch_size"],shuffle=True,generator=torch.Generator().manual_seed(cfg["seed"]+1))
    val=DataLoader(Subset(full,val_ids),batch_size=cfg["batch_size"],shuffle=False)
    device=initialize_cuda_device(device)
    if device.type=="cuda": torch.cuda.manual_seed_all(int(cfg["seed"]))
    torch.manual_seed(cfg["seed"]); random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
    model=RankingCNN(cfg["architecture"],classes=classes,width_multiplier=float(cfg.get("width_multiplier",1.)),residual_blocks=int(cfg.get("residual_blocks",6))).to(device)
    parameter_count=sum(p.numel() for p in model.parameters())
    key=config_hash(cfg)
    resolved={**cfg,"run_id":run_id,"experiment_config_id":key,"resolved_architecture":cfg["architecture"],"parameter_count":parameter_count,"class_count":classes,"objective":"CNN mean-layer ranking / threshold adaptation","optimizer":"SGD","train_examples":len(train_ids),"validation_examples":len(val_ids),"train_index_sha256":__import__("hashlib").sha256(json.dumps(train_ids).encode()).hexdigest(),"validation_index_sha256":__import__("hashlib").sha256(json.dumps(val_ids).encode()).hexdigest(),"diagnostic_probe_bank":probes,"heldout_evaluation":"separate explicit final_evaluation command"}
    (out/"config_resolved.json").write_text(json.dumps(resolved,indent=2))
    opt=torch.optim.SGD(model.parameters(),lr=cfg["lr"]); checkpoint=out/"checkpoint.pt"; start=0; rows=[]; credit=[]; steps=[]; intervention_rows=[]
    if resume and checkpoint.exists():
        state=torch.load(checkpoint,map_location="cpu",weights_only=False)
        if state["config_hash"]!=key: raise ValueError("resume configuration mismatch")
        model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"]); start=state["epoch"]
        torch.set_rng_state(state["torch_rng"]); train.generator.set_state(state["loader_rng"])
        if device.type=="cuda":
            if state.get("cuda_rng") is None or len(state["cuda_rng"])!=torch.cuda.device_count(): raise RuntimeError("checkpoint CUDA RNG state is incompatible with this runtime")
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        elif state.get("cuda_rng") is not None: raise RuntimeError("checkpoint contains CUDA RNG state but CPU was selected")
        random.setstate(state["python_rng"]); np.random.set_state(state["numpy_rng"])
        rows=state["rows"]; credit=state.get("credit",[]); steps=state.get("steps",[]); intervention_rows=state.get("interventions",[])
    def persist(epoch,train_loss):
        model.eval(); correct=seen=0; loss_total=0.
        with torch.no_grad():
            for vx,vy in val:
                vx=vx.to(device); vy=vy.to(device); scores=model.candidate_scores(vx,int(cfg.get("candidate_chunk",10))); correct+=int((scores.argmax(1)==vy).sum()); loss_total+=float(F.cross_entropy(scores,vy))*len(vy); seen+=len(vy)
        rows[:]=[r for r in rows if int(r["epoch"])!=epoch]
        rows.append({"run_id":run_id,"epoch":epoch,"train_loss":train_loss,"val_acc":correct/seen,"val_accuracy":correct/seen,"val_loss":loss_total/seen,"validation_examples":seen,"official_test_evaluated":False})
        if int(cfg.get("horizon",1))==1:
            probe=probes[0]; index_by_id={sample_ids[i]:i for i in range(len(sample_ids))}; indices=[index_by_id[sid] for sid in probe["sample_ids"]]
            batch=next(iter(DataLoader(Subset(full,indices),batch_size=len(indices))))
            px,py=batch[0].to(device),batch[1].to(device); pn=torch.tensor(probe["negative_labels"],device=device)
            diag=aggregate_diagnostics(model,px,py,pn,local_kind="threshold" if cfg["method"]=="threshold_ffa" else "ranking",threshold=float(cfg.get("threshold",2.)),gradient_kind="actual_bp" if cfg["method"]=="aggregate_bp" else "actual_local",goodness_pairs=int(cfg.get("goodness_gram_pairs",0)))
            tolerance=float(cfg.get("diagnostic_balance_tolerance",1e-7))
            if not np.isfinite(diag.balance_error_scaled) or diag.balance_error_scaled>tolerance: raise RuntimeError(f"diagnostic balance tolerance failed: {diag.balance_error_scaled} > {tolerance}")
            credit[:]=[r for r in credit if int(r["epoch"])!=epoch]
            credit.append({"run_id":run_id,"epoch":epoch,"D":diag.D,"O":diag.O,"CUE":diag.CUE,"B":diag.B,"Q":diag.Q,"V":diag.V,"X":diag.X,"ELC":diag.ELC,"ELC_per_layer":diag.ELC_per_layer,"balance_error_scaled":diag.balance_error_scaled,"terminal_residual":diag.terminal_residual,"diagnostic_status":"ok"})
            intervention_epochs=set(int(v) for v in cfg.get("intervention_epochs",[1,5,int(cfg["epochs"])]))
            if cfg.get("run_matched_norm",False) and epoch in intervention_epochs:
                local_kind="threshold" if cfg["method"]=="threshold_ffa" else "ranking"; is_bp=cfg["method"]=="aggregate_bp"
                task,blocks,local_g,task_b,direct_d=gradients_for_task_and_local(model,px,py,pn,local_kind,float(cfg.get("threshold",2.)),actual_bp=is_bp)
                def task_fn():
                    margins,_,_=model.margins(px,py,pn); return pair_loss(torch.stack(margins).mean(0))
                evaluated=evaluate_matched_steps(model,task_fn,blocks,local_g,task_b,float(cfg["lr"]),compute_curvature=bool(cfg.get("directional_curvature",True)),seed=int(cfg["seed"])+epoch)
                steps[:]=[r for r in steps if int(r["epoch"])!=epoch]
                steps.extend({"run_id":run_id,"epoch":epoch,"seed":cfg["seed"],"method":cfg["method"],**v} for v in evaluated)
                weighted=metric_interventions([[len(model.blocks)*q for q in block] for block in task_b],local_g,direct_d,len(model.blocks))
                intervention_rows[:]=[r for r in intervention_rows if int(r["epoch"])!=epoch]
                intervention_rows.extend({"run_id":run_id,"epoch":epoch,"seed":cfg["seed"],"method":cfg["method"],**v} for v in weighted)
        else:
            credit[:]=[r for r in credit if int(r["epoch"])!=epoch]
            credit.append({"run_id":run_id,"epoch":epoch,"diagnostic_status":"not_applicable_to_strict_direct_credit","reason":f"horizon={cfg['horizon']} groups local objectives across block boundaries; strict block-local credit is not the executed gradient"})
        atomic_csv(out/"training.csv",rows,("run_id","epoch")); atomic_csv(out/"credit.csv",credit,("run_id","epoch")); atomic_csv(out/"steps.csv",steps,("run_id","epoch","direction","alpha")); atomic_csv(out/"interventions.csv",intervention_rows,("run_id","epoch","treatment"))
        atomic_save({"model":model.state_dict(),"optimizer":opt.state_dict(),"epoch":epoch,"config":cfg,"config_hash":key,"rows":rows,"credit":credit,"steps":steps,"interventions":intervention_rows,"torch_rng":torch.get_rng_state(),"python_rng":random.getstate(),"numpy_rng":np.random.get_state(),"loader_rng":train.generator.get_state(),"cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else None},checkpoint)
    began=time.monotonic(); run_status="ok"
    if not (resume and checkpoint.exists()): persist(0,None)
    for epoch in range(start+1,int(cfg["epochs"])+1):
        model.train(); total=0.; batches=0
        for x,y in train:
            x=x.to(device); y=y.to(device); neg=uniform_wrong_labels(y,classes)
            opt.zero_grad(set_to_none=True); loss=model.losses(x,y,neg,cfg["method"],int(cfg.get("horizon",1)),float(cfg.get("threshold",2.)))
            loss.backward(); spectral_optimizer_step(opt,model.parameters(),float(cfg.get("spectral_rho",0.))); total+=float(loss.detach()); batches+=1
        persist(epoch,total/max(batches,1))
        if epoch<int(cfg["epochs"]) and max_hours is not None and max_hours*3600-(time.monotonic()-began)<120: run_status="pending_budget"; break
    completed=max((int(r["epoch"]) for r in rows),default=-1)
    status={"run_id":run_id,"status":run_status,"completed_epochs":completed,"architecture":cfg["architecture"],"classes":classes,"parameters":parameter_count,"config_hash":key,"official_test_evaluated":False,"peak_cuda_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None}
    (out/"status.json").write_text(json.dumps(status,indent=2)); return status

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--out",required=True); ap.add_argument("--device",default="cpu"); ap.add_argument("--resume",action="store_true"); a=ap.parse_args()
    print(json.dumps(run(json.loads(Path(a.config).read_text()),a.out,a.device,a.resume),indent=2))
if __name__=="__main__": main()
