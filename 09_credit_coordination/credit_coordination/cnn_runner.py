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
from .experiments import uniform_wrong_labels,atomic_save,atomic_csv,config_hash,initialize_cuda_device,scientific_config
from .diagnostics import aggregate_diagnostics,grouped_cnn_diagnostics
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
    train_ids,val_ids=stratified_split(labels,cfg["seed"],float(cfg.get("validation_fraction",.1)))
    sample_ids=getattr(full,"sample_ids",list(range(len(labels))))
    probe_count=int(cfg.get("diagnostic_per_class",1))
    image_size=64 if cfg["dataset"]=="tiny_imagenet" else (32 if cfg["dataset"].startswith("cifar") else 16)
    diagnostic_probe_per_class=int(cfg.get("diagnostic_probe_per_class",min(2,probe_count)))
    val_labels=[labels[i] for i in val_ids]; available=min(sum(y==k for y in val_labels) for k in range(classes))
    n_probe_batches=min(int(cfg.get("diagnostic_probe_batches",3)),available//diagnostic_probe_per_class)
    if n_probe_batches<1: raise ValueError("validation split is too small for one fixed class-stratified diagnostic probe")
    probes=make_probe_bank(val_labels,[sample_ids[i] for i in val_ids],DatasetSpec(cfg["dataset"],classes,3,image_size,diagnostic_probe_per_class),cfg["seed"]+101,batches=n_probe_batches,per_class=diagnostic_probe_per_class)
    (out/"diagnostic_samples.json").write_text(json.dumps(probes,indent=2))
    train=DataLoader(Subset(full,train_ids),batch_size=cfg["batch_size"],shuffle=True,generator=torch.Generator().manual_seed(cfg["seed"]+1))
    val=DataLoader(Subset(full,val_ids),batch_size=cfg["batch_size"],shuffle=False)
    device=initialize_cuda_device(device)
    if device.type=="cuda": torch.cuda.manual_seed_all(int(cfg["seed"]))
    torch.manual_seed(cfg["seed"]); random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
    model=RankingCNN(cfg["architecture"],classes=classes,width_multiplier=float(cfg.get("width_multiplier",1.)),residual_blocks=int(cfg.get("residual_blocks",6))).to(device)
    parameter_count=sum(p.numel() for p in model.parameters())
    calibration_count=min(int(cfg.get("calibration_examples",max(8,classes))),len(train_ids)); calibration_ids=[sample_ids[i] for i in train_ids[:calibration_count]]
    calibration_loader=DataLoader(Subset(full,train_ids[:calibration_count]),batch_size=calibration_count,shuffle=False)
    cx,cy=next(iter(calibration_loader)); cx=cx.to(device); cy=cy.to(device)
    with torch.no_grad():
        ch=model.forward_chain(cx,cy); calibrated_threshold=float(torch.stack([model.goodness(q).mean() for q in ch]).mean())
    if cfg["method"]!="threshold_ffa": calibrated_threshold=float(cfg.get("threshold",2.0))
    objective={"ranking_ffa":"sum candidate paired-ranking loss per physical block","threshold_ffa":"sum candidate threshold goodness loss per physical block","aggregate_bp":"candidate paired-ranking loss on mean scores"}[cfg["method"]]
    resolved={**cfg,"run_id":run_id,"resolved_architecture":cfg["architecture"],"physical_block_count":len(model.blocks),"parameter_count":parameter_count,"class_count":classes,"objective":objective,"objective_pairwise":"candidate paired-ranking loss","objective_ce":"candidate CE over class scores","calibrated_threshold":calibrated_threshold,"threshold_calibration_sample_ids":calibration_ids,"threshold_calibration_split":"training-only","optimizer":"SGD","train_examples":len(train_ids),"validation_examples":len(val_ids),"validation_fraction":float(cfg.get("validation_fraction",.1)),"train_index_sha256":__import__("hashlib").sha256(json.dumps(train_ids).encode()).hexdigest(),"validation_index_sha256":__import__("hashlib").sha256(json.dumps(val_ids).encode()).hexdigest(),"diagnostic_probe_bank":probes,"heldout_evaluation":"separate explicit final_evaluation command"}
    key=config_hash(scientific_config(resolved)); resolved["experiment_config_id"]=key
    (out/"config_resolved.json").write_text(json.dumps(resolved,indent=2))
    opt=torch.optim.SGD(model.parameters(),lr=cfg["lr"]); checkpoint=out/"checkpoint.pt"; start=0; rows=[]; credit=[]; layer_rows=[]; steps=[]; intervention_rows=[]; spectral_rows=[]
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
        rows=state["rows"]; credit=state.get("credit",[]); layer_rows=state.get("layers",[]); steps=state.get("steps",[]); intervention_rows=state.get("interventions",[]); spectral_rows=state.get("spectral",[])
    def persist(epoch,train_loss):
        model.eval(); correct=seen=0; loss_total=0.
        with torch.no_grad():
            for vx,vy in val:
                vx=vx.to(device); vy=vy.to(device); scores=model.candidate_scores(vx,int(cfg.get("candidate_chunk",10))); correct+=int((scores.argmax(1)==vy).sum()); loss_total+=float(F.cross_entropy(scores,vy))*len(vy); seen+=len(vy)
        rows[:]=[r for r in rows if int(r["epoch"])!=epoch]
        rows.append({"run_id":run_id,"epoch":epoch,"train_loss":train_loss,"val_acc":correct/seen,"val_accuracy":correct/seen,"val_loss":loss_total/seen,"validation_examples":seen,"official_test_evaluated":False})
        probe_rows=[]; probe_layers=[]; index_by_id={sample_ids[i]:i for i in range(len(sample_ids))}; probe_batches=[]
        horizon=int(cfg.get("horizon",1))
        for pi,probe in enumerate(probes):
            indices=[index_by_id[sid] for sid in probe["sample_ids"]]
            px0,py0=next(iter(DataLoader(Subset(full,indices),batch_size=len(indices),shuffle=False)))
            px,py=px0.to(device),py0.to(device); pn=torch.tensor(probe["negative_labels"],device=device); probe_batches.append((px,py,pn,probe,pi))
            diag=grouped_cnn_diagnostics(model,px,py,pn,cfg["method"],calibrated_threshold,horizon,int(cfg.get("goodness_gram_pairs",0)) if pi==0 else 0)
            if horizon==1 and diag["balance_error_scaled"] is not None:
                tolerance=float(cfg.get("diagnostic_balance_tolerance",1e-7))
                if not np.isfinite(diag["balance_error_scaled"]) or diag["balance_error_scaled"]>tolerance: raise RuntimeError(f"diagnostic balance tolerance failed: {diag['balance_error_scaled']} > {tolerance}")
            probe_id=f"probe_{pi}"
            probe_rows.append({"run_id":run_id,"epoch":epoch,"diag_batch_id":probe_id,"probe_sample_ids":json.dumps(probe["sample_ids"]),"n_probes":len(probes),"D":diag["D"],"O":diag["O"],"CUE":diag["CUE"],"B":diag["B"],"Q":diag["Q"],"V":diag["V"],"X":diag["X"],"ELC":diag["ELC"],"ELC_valid":diag["ELC_valid"],"ELC_invalid_reason":diag["ELC_invalid_reason"],"balance_error_scaled":diag["balance_error_scaled"],"diagnostic_status":"ok" if diag["valid"] else "undefined","gradient_kind":diag["gradient_kind"],"objective":diag["objective"],"balance_reason":diag.get("balance_reason"),"invalid_reason":diag["invalid_reason"]})
            strict_by_layer={int(row["layer_id"]):row["gradient_norm"] for row in diag["strict_local_layers"]}
            probe_layers.extend({"run_id":run_id,"epoch":epoch,"diag_batch_id":probe_id,"probe_sample_ids":json.dumps(probe["sample_ids"]),**row,"strict_gradient_kind":"strict_local_counterfactual","strict_local_gradient_norm":strict_by_layer.get(int(row["layer_id"]))} for row in diag["layers"])
        credit[:]=[r for r in credit if not (r.get("run_id")==run_id and int(r["epoch"])==epoch)]
        credit.extend(probe_rows)
        credit.append({"run_id":run_id,"epoch":epoch,"diag_batch_id":"seed_mean","n_probes":len(probe_rows),**{k:float(np.mean([r[k] for r in probe_rows if r.get(k) is not None])) if any(r.get(k) is not None for r in probe_rows) else None for k in ("D","O","CUE","B","Q","V","X","ELC","balance_error_scaled")},"gradient_kind":probe_rows[0]["gradient_kind"],"objective":objective,"ELC_invalid_reason":"; ".join(sorted({str(r['ELC_invalid_reason']) for r in probe_rows if r.get('ELC_invalid_reason')})) or None,"diagnostic_status":"per_probe_mean"})
        layer_rows[:]=[r for r in layer_rows if not (r.get("run_id")==run_id and int(r["epoch"])==epoch)]; layer_rows.extend(probe_layers)
        if probe_batches:
            px,py,pn,probe,_=probe_batches[0]
            intervention_epochs=set(int(v) for v in cfg.get("intervention_epochs",[1,5,int(cfg["epochs"])]))
            if cfg.get("run_matched_norm",False) and epoch in intervention_epochs:
                local_kind="threshold" if cfg["method"]=="threshold_ffa" else "ranking"; is_bp=cfg["method"]=="aggregate_bp"
                task,blocks,local_g,task_b,direct_d=gradients_for_task_and_local(model,px,py,pn,local_kind,calibrated_threshold,actual_bp=is_bp)
                def task_fn():
                    margins,_,_=model.margins(px,py,pn); return pair_loss(torch.stack(margins).mean(0))
                evaluated=evaluate_matched_steps(model,task_fn,blocks,local_g,task_b,float(cfg["lr"]),compute_curvature=bool(cfg.get("directional_curvature",True)),seed=int(cfg["seed"])+epoch)
                steps[:]=[r for r in steps if int(r["epoch"])!=epoch]
                steps.extend({"run_id":run_id,"epoch":epoch,"seed":cfg["seed"],"method":cfg["method"],**v} for v in evaluated)
                weighted=metric_interventions([[len(model.blocks)*q for q in block] for block in task_b],local_g,direct_d,len(model.blocks))
                intervention_rows[:]=[r for r in intervention_rows if int(r["epoch"])!=epoch]
                intervention_rows.extend({"run_id":run_id,"epoch":epoch,"seed":cfg["seed"],"method":cfg["method"],**v} for v in weighted)
        atomic_csv(out/"training.csv",rows,("run_id","epoch")); atomic_csv(out/"credit.csv",credit,("run_id","epoch","diag_batch_id")); atomic_csv(out/"layer.csv",layer_rows,("run_id","epoch","diag_batch_id","layer_id")); atomic_csv(out/"steps.csv",steps,("run_id","epoch","direction","alpha")); atomic_csv(out/"interventions.csv",intervention_rows,("run_id","epoch","treatment")); atomic_csv(out/"spectral.csv",spectral_rows,("run_id","epoch","step","parameter_index"))
        payload={"model":model.state_dict(),"optimizer":opt.state_dict(),"epoch":epoch,"config":cfg,"config_hash":key,"rows":rows,"credit":credit,"layers":layer_rows,"steps":steps,"interventions":intervention_rows,"spectral":spectral_rows,"torch_rng":torch.get_rng_state(),"python_rng":random.getstate(),"numpy_rng":np.random.get_state(),"loader_rng":train.generator.get_state(),"cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else None}
        atomic_save(payload,checkpoint)
        retained=set(int(v) for v in cfg.get("retain_checkpoint_epochs",[0,1,5,10,20,50,100,200,int(cfg["epochs"])]))
        if epoch in retained: atomic_save(payload,out/"checkpoints"/f"epoch_{epoch:04d}.pt")
    began=time.monotonic(); run_status="ok"
    if not (resume and checkpoint.exists()): persist(0,None)
    for epoch in range(start+1,int(cfg["epochs"])+1):
        model.train(); total=0.; batches=0
        spectral_epochs=set(int(v) for v in cfg.get("spectral_diagnostic_epochs",[1,int(cfg["epochs"])]))
        for batch_index,(x,y) in enumerate(train):
            x=x.to(device); y=y.to(device); neg=uniform_wrong_labels(y,classes)
            opt.zero_grad(set_to_none=True); loss=model.losses(x,y,neg,cfg["method"],int(cfg.get("horizon",1)),calibrated_threshold)
            collect_spectrum=bool(cfg.get("spectral_diagnostics",False) and epoch in spectral_epochs and batch_index==0)
            task_grads=None
            if collect_spectrum:
                conv_params=[p for p in model.parameters() if p.ndim==4 and p.requires_grad]
                buffers=[(b,b.detach().clone()) for b in model.buffers()]
                thp=model.forward_chain(x,y,horizon=None); thn=model.forward_chain(x,neg,horizon=None); tm=[model.goodness(a)-model.goodness(b) for a,b in zip(thp,thn)]; full_task=pair_loss(torch.stack(tm).mean(0))
                task_grads=torch.autograd.grad(full_task,conv_params,allow_unused=True)
                with torch.no_grad():
                    for b,saved in buffers: b.copy_(saved)
            loss.backward(); specs=spectral_optimizer_step(opt,model.parameters(),float(cfg.get("spectral_rho",0.)),task_grads,collect=collect_spectrum)
            for spec in specs: spectral_rows.append({"run_id":run_id,"epoch":epoch,"step":(epoch-1)*len(train)+batch_index+1,"gradient_kind":"raw_optimizer_delta_vs_transformed_applied_delta","task_objective":"mean paired-ranking task loss","parameter_name":"conv_weight","ELC_source":"separate layer.csv activation error; spectral rank is not ELC","raw_participation_rank":spec["raw_spectrum"]["participation_rank"],"raw_numerical_rank":spec["raw_spectrum"]["numerical_rank"],"raw_singular_values":json.dumps(spec["raw_spectrum"]["singular_values"]),"applied_participation_rank":spec["applied_spectrum"]["participation_rank"],"applied_numerical_rank":spec["applied_spectrum"]["numerical_rank"],"applied_singular_values":json.dumps(spec["applied_spectrum"]["singular_values"]),"raw_task_alignment_cosine":(spec.get("raw_task_alignment") or {}).get("cosine"),"applied_task_alignment_cosine":(spec.get("applied_task_alignment") or {}).get("cosine"),"raw_task_alignment_dot":(spec.get("raw_task_alignment") or {}).get("dot"),"applied_task_alignment_dot":(spec.get("applied_task_alignment") or {}).get("dot"),**{k:v for k,v in spec.items() if k not in {"raw_spectrum","applied_spectrum","raw_task_alignment","applied_task_alignment"}}})
            total+=float(loss.detach()); batches+=1
        if collect_spectrum: atomic_csv(out/"spectral.csv",spectral_rows,("run_id","epoch","step","parameter_index"))
        persist(epoch,total/max(batches,1))
        if epoch<int(cfg["epochs"]) and max_hours is not None and max_hours*3600-(time.monotonic()-began)<120: run_status="pending_budget"; break
    completed=max((int(r["epoch"]) for r in rows),default=-1)
    status={"run_id":run_id,"status":run_status,"completed_epochs":completed,"architecture":cfg["architecture"],"classes":classes,"parameters":parameter_count,"config_hash":key,"official_test_evaluated":False,"peak_cuda_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None}
    (out/"status.json").write_text(json.dumps(status,indent=2)); return status

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--out",required=True); ap.add_argument("--device",default="cpu"); ap.add_argument("--resume",action="store_true"); a=ap.parse_args()
    print(json.dumps(run(json.loads(Path(a.config).read_text()),a.out,a.device,a.resume),indent=2))
if __name__=="__main__": main()
