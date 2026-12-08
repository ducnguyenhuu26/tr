from __future__ import annotations
import argparse,csv,hashlib,json,os,platform,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset,Subset
from .models import TheoryResidualMLP
from .objectives import pair_loss,threshold_loss
from .diagnostics import aggregate_diagnostics

def upstream_commit():
    try:
        import subprocess
        return subprocess.check_output(["git","rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
    except Exception:
        for p in (Path(__file__).resolve().parents[1]/"package_manifest.json",Path(__file__).resolve().parents[2]/"package_manifest.json"):
            if p.exists():
                try: return json.loads(p.read_text()).get("upstream_commit","unknown")
                except Exception: pass
        return "unknown"

def load_config(p):
    c=json.loads(Path(p).read_text()); required={"protocol","dataset","methods","depths","seeds","epochs","width","batch_size","lr"}
    missing=required-c.keys()
    if missing: raise ValueError(f"config missing keys: {sorted(missing)}")
    if c["protocol"] not in ("theory_aligned","smoke"): raise ValueError("only theory_aligned and explicit smoke protocols are implemented")
    return c
def config_hash(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()[:16]
def run_id(c,upstream="unknown"):
    return config_hash({"upstream_commit":upstream,**c})
def make_jobs(c):
    return [dict(protocol=c["protocol"],dataset=c["dataset"],method=m,depth=int(d),seed=int(s),epochs=int(c["epochs"]),width=int(c["width"]),batch_size=int(c["batch_size"]),lr=float(c["lr"]),threshold=float(c.get("threshold",2.0)),optimizer="SGD",goodness="sum squared activation",objective="mean-layer aggregate ranking",lr_scaling="fixed",data_split=c.get("data_split","official-train stratified 90/10")) for m in c["methods"] for d in c["depths"] for s in c["seeds"]]
def plan_jobs(config_path,out,only_runs=None):
    c=load_config(config_path); jobs=make_jobs(c)
    commit=upstream_commit()
    for j in jobs: j["run_id"]=run_id(j,commit)
    if only_runs: jobs=[j for j in jobs if j["run_id"] in set(only_runs.split(","))]
    out=Path(out); out.mkdir(parents=True,exist_ok=True); (out/"plan.json").write_text(json.dumps({"config":c,"runs":jobs,"unresolved_adapters":["native CNN3/6/9 E7","spectral intervention E5","grouped locality E6","ResNet detached readout adapter E7 optional"],"note":"Theory-aligned residual MLP adaptation; no upstream native training code modified."},indent=2))
    print(f"Planned {len(jobs)} runs")
    for j in jobs: print(f"{j['run_id']} {j['dataset']} {j['method']} L={j['depth']} seed={j['seed']} epochs={j['epochs']}")
    return jobs

def environment():
    info={"python":platform.python_version(),"torch":torch.__version__,"torchvision":None,"cuda_available":torch.cuda.is_available(),"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"git_commit":None}
    try:
        import torchvision; info["torchvision"]=torchvision.__version__
    except Exception as e: info["torchvision_error"]=repr(e)
    try:
        import subprocess; info["git_commit"]=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    except Exception: pass
    return info
def rng_state(loader_gen):
    return {"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,"loader":loader_gen.get_state()}
def restore_rng(s,loader_gen):
    random.setstate(s["python"]); np.random.set_state(s["numpy"]); torch.set_rng_state(s["torch"]); loader_gen.set_state(s["loader"])
    if s["cuda"] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(s["cuda"])
def atomic_save(payload,path):
    path=Path(path); tmp=path.with_suffix(path.suffix+".tmp"); torch.save(payload,tmp); os.replace(tmp,path)

def dataset(config,seed):
    if config["dataset"]=="synthetic":
        if config["protocol"]!="smoke": raise ValueError("synthetic data is allowed only for explicit smoke protocol")
        g=torch.Generator().manual_seed(seed); x=torch.randn(config.get("smoke_examples",128),3,32,32,generator=g); y=torch.randint(0,10,(len(x),),generator=g)
        return TensorDataset(x,y),TensorDataset(x,y)
    if config["dataset"]!="cifar10": raise ValueError("implemented dataset is CIFAR-10; attach local extracted CIFAR-10 data")
    root=config.get("data_root")
    if not root: raise ValueError("set --data-root to a local CIFAR-10 directory; downloads are disabled")
    try: from torchvision.datasets import CIFAR10
    except Exception as e: raise RuntimeError(f"torchvision CIFAR-10 loader unavailable: {e}") from e
    train=CIFAR10(root=root,train=True,download=False,transform=None); test=CIFAR10(root=root,train=False,download=False,transform=None)
    # Deterministic class-stratified validation split, without touching official test data.
    rng=np.random.default_rng(seed); labels=np.asarray(train.targets); tr=[]; va=[]
    for cls in range(10):
        idx=np.flatnonzero(labels==cls); rng.shuffle(idx); n=max(1,int(.1*len(idx))); va.extend(idx[:n]); tr.extend(idx[n:])
    mean=torch.tensor((.4914,.4822,.4465))[:,None,None]; std=torch.tensor((.2470,.2435,.2616))[:,None,None]
    class Wrapped(torch.utils.data.Dataset):
        def __init__(self,base,indices=None): self.base=base; self.indices=indices
        def __len__(self): return len(self.base) if self.indices is None else len(self.indices)
        def __getitem__(self,i):
            if self.indices is not None: i=int(self.indices[i])
            im,y=self.base[i]; a=torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/255.; return (a-mean)/std,int(y)
    return Wrapped(train,tr),Wrapped(train,va),Wrapped(test)

def eval_accuracy(model,loader,device,max_batches=None):
    model.eval(); n=correct=0
    with torch.no_grad():
        for i,(x,y) in enumerate(loader):
            if max_batches and i>=max_batches: break
            x=x.to(device); y=y.to(device); pred=model.candidate_scores(x).argmax(1); correct+=int((pred==y).sum()); n+=len(y)
    return correct/n if n else float("nan")

def execute_job(job,base_config,data_root,out,device,max_hours=None,resume=False):
    cfg={**base_config,"data_root":data_root}; rid=job["run_id"]; rd=Path(out)/"runs"/rid; rd.mkdir(parents=True,exist_ok=True)
    resolved={**job,"data_root":str(data_root) if data_root else None,"device":device,"schema_version":1,"block_definition":"each residual Linear weight; fixed stem/label embedding excluded","local_objective":"pair ranking" if job["method"]=="ranking_ffa" else job["method"],"diagnostic_mode":"eval","transport_assumptions":"fixed-width residual chain; LayerNorm-GELU; positive stabilizer"}
    (rd/"config_resolved.json").write_text(json.dumps(resolved,indent=2)); (rd/"environment.json").write_text(json.dumps(environment(),indent=2))
    ds=dataset(cfg,job["seed"])
    if len(ds)==2: train_ds,val_ds=ds; test_ds=None
    else: train_ds,val_ds,test_ds=ds
    gen=torch.Generator().manual_seed(job["seed"]+313); train_dl=DataLoader(train_ds,batch_size=job["batch_size"],shuffle=True,generator=gen,num_workers=0); val_dl=DataLoader(val_ds,batch_size=job["batch_size"],shuffle=False,num_workers=0)
    torch.manual_seed(job["seed"]); device=torch.device(device)
    model=TheoryResidualMLP(job["depth"],job["width"]).to(device); optim=torch.optim.SGD(model.blocks.parameters(),lr=job["lr"]); start=0; step=0
    ckpt=rd/"checkpoint.pt"
    cfg_hash=config_hash(resolved)
    train_rows=[]; credit_rows=[]; layer_rows=[]
    for name, target in (("training.csv", "training"), ("credit.csv", "credit"), ("layer.csv", "layer")):
        existing=rd/name
        if resume and existing.exists():
            with existing.open(newline="") as f:
                old=list(csv.DictReader(f))
            if target=="training": train_rows=old
            elif target=="credit": credit_rows=old
            else: layer_rows=old
    if resume and ckpt.exists():
        state=torch.load(ckpt,map_location=device,weights_only=False)
        if state["config_hash"]!=cfg_hash: raise ValueError("checkpoint resolved-config hash mismatch")
        model.load_state_dict(state["model"]); optim.load_state_dict(state["optimizer"]); start=state["epoch"]+1; step=state["step"]; restore_rng(state["rng"],gen)
    start_time=time.monotonic(); status="ok"; err=None
    try:
        for epoch in range(start,job["epochs"]):
            model.train(); losses=[]
            for x,y in train_dl:
                x=x.to(device); y=y.to(device); neg=torch.randint(0,10,y.shape,device=device); neg=torch.where(neg==y,(neg+1)%10,neg)
                if job["method"]=="aggregate_bp":
                    margins,_,_=model.margins(x,y,neg); loss=pair_loss(torch.stack(margins).mean(0)); optim.zero_grad(set_to_none=True); loss.backward(); optim.step()
                else:
                    # Raw local updates, each isolated at a detached incoming state.
                    if job["method"]=="threshold_ffa":
                        hp=model.forward_chain(x,y,detach_between=True); hn=model.forward_chain(x,neg,detach_between=True)
                        scores=[(model.goodness(a),model.goodness(b)) for a,b in zip(hp,hn)]
                    else: margins,_,_=model.margins(x,y,neg,detach_between=True)
                    optim.zero_grad(set_to_none=True); epoch_losses=[]
                    for j,block in enumerate(model.blocks):
                        if job["method"]=="ranking_ffa": loss=pair_loss(margins[j])
                        elif job["method"]=="threshold_ffa": loss=threshold_loss(*scores[j],float(cfg.get("threshold",2.0)))
                        else: raise ValueError(f"unknown method {job['method']}")
                        grads=torch.autograd.grad(loss,list(block.parameters()),retain_graph=True,allow_unused=True)
                        for p,g in zip(block.parameters(),grads): p.grad=None if g is None else g.detach()
                        epoch_losses.append(loss.detach())
                    optim.step(); loss=torch.stack(epoch_losses).mean()
                losses.append(float(loss.detach())); step+=1
            model.eval(); val_loss=[]
            with torch.no_grad():
                for i,(x,y) in enumerate(val_dl):
                    if i>=8: break
                    x=x.to(device); y=y.to(device); neg=(y+1)%10; m,_,_=model.margins(x,y,neg); val_loss.append(float(pair_loss(torch.stack(m).mean(0))))
            accuracy=eval_accuracy(model,val_dl,device,max_batches=8) if epoch in (0,job["epochs"]-1) or epoch%5==0 else None
            train_rows.append({"run_id":rid,"epoch":epoch+1,"step":step,"train_loss":float(np.mean(losses)),"val_loss":float(np.mean(val_loss)) if val_loss else None,"val_acc":accuracy,"test_acc_if_final":None,"lr":job["lr"],"elapsed_sec":time.monotonic()-start_time})
            if epoch in (0,1,4) or (epoch+1)%5==0 or epoch==job["epochs"]-1:
                x,y=next(iter(val_dl)); x=x.to(device); y=y.to(device); neg=(y+1)%10
                kind="threshold" if job["method"]=="threshold_ffa" else "ranking"
                gkind="actual_bp" if job["method"]=="aggregate_bp" else "actual_local"
                diag=aggregate_diagnostics(model,x,y,neg,local_kind=kind,threshold=float(cfg.get("threshold",2.0)),gradient_kind=gkind)
                row={"run_id":rid,"epoch":epoch+1,"step":step,"diag_batch_id":"fixed_val_first_batch","objective":"mean-layer paired ranking","gradient_kind":"actual_bp" if gkind=="actual_bp" else "raw local","D":diag.D,"O":diag.O,"CUE":diag.CUE,"B":diag.B,"Q":diag.Q,"V":diag.V,"X":diag.X,"B_over_O":diag.B/diag.O if diag.O else None,"Q_over_O":diag.Q/diag.O if diag.O else None,"V_over_O":diag.V/diag.O if diag.O else None,"X_over_O":diag.X/diag.O if diag.O else None,"ELC":diag.ELC,"ELC_per_layer":diag.ELC_per_layer,"zero_error_layers":diag.zero_error_layers,"balance_error_abs":diag.balance_error_abs,"balance_error_scaled":diag.balance_error_scaled,"terminal_residual":diag.terminal_residual,"valid":diag.valid,"invalid_reason":diag.invalid_reason}; credit_rows.append(row)
                for layer in diag.layers: layer_rows.append({"run_id":rid,"epoch":epoch+1,"diag_batch_id":"fixed_val_first_batch",**layer})
            atomic_save({"model":model.state_dict(),"optimizer":optim.state_dict(),"epoch":epoch,"step":step,"rng":rng_state(gen),"config_hash":cfg_hash,"resolved_config":resolved},ckpt)
            if max_hours is not None and (max_hours*3600-(time.monotonic()-start_time))<120: status="pending_budget"; break
        if status=="ok" and test_ds is not None:
            test_dl=DataLoader(test_ds,batch_size=job["batch_size"],shuffle=False,num_workers=0); test_acc=eval_accuracy(model,test_dl,device); train_rows[-1]["test_acc_if_final"]=test_acc
    except torch.cuda.OutOfMemoryError as e:
        status="oom"; err=f"{type(e).__name__}: {e}"; torch.cuda.empty_cache()
    except Exception as e: status="failed"; err=f"{type(e).__name__}: {e}"; (rd/"traceback.txt").write_text(traceback.format_exc())
    for name,rows in (("training.csv",train_rows),("credit.csv",credit_rows),("layer.csv",layer_rows)):
        if rows:
            with (rd/name).open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    st={"run_id":rid,"status":status,"error":err,"runtime_sec":time.monotonic()-start_time,"step":step,"completed_epochs":len(train_rows),"checkpoint":str(ckpt) if ckpt.exists() else None}; (rd/"status.json").write_text(json.dumps(st,indent=2)); return st

def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest="cmd",required=True)
    for name in ("plan","run"):
        p=sub.add_parser(name); p.add_argument("--config",required=True); p.add_argument("--out",required=True); p.add_argument("--device",default="cpu"); p.add_argument("--data-root"); p.add_argument("--only-runs"); p.add_argument("--seed",type=int); p.add_argument("--seeds"); p.add_argument("--depths"); p.add_argument("--max-hours",type=float); p.add_argument("--resume",action="store_true"); p.add_argument("--dry-run",action="store_true")
    a=ap.parse_args(); c=load_config(a.config)
    if a.seed is not None: c["seeds"]=[a.seed]
    if a.seeds: c["seeds"]=[int(v) for v in a.seeds.split(",") if v.strip()]
    if a.depths: c["depths"]=[int(v) for v in a.depths.split(",") if v.strip()]
    filtered=bool(a.seed is not None or a.seeds or a.depths)
    if not filtered: jobs=plan_jobs(a.config,a.out,a.only_runs)
    else:
        jobs=make_jobs(c)
        commit=upstream_commit()
        for j in jobs: j["run_id"]=run_id(j,commit)
        if a.only_runs: jobs=[j for j in jobs if j["run_id"] in set(a.only_runs.split(","))]
        Path(a.out).mkdir(parents=True,exist_ok=True); (Path(a.out)/"plan.json").write_text(json.dumps({"config":c,"runs":jobs,"unresolved_adapters":["native CNN3/6/9 E7","spectral intervention E5","grouped locality E6"],"note":"Theory-aligned residual MLP adaptation."},indent=2))
        print(f"Planned {len(jobs)} filtered runs")
        for j in jobs: print(f"{j['run_id']} {j['dataset']} {j['method']} L={j['depth']} seed={j['seed']} epochs={j['epochs']}")
    if a.cmd=="plan" or a.dry_run: return
    if a.device.startswith("cuda") and not torch.cuda.is_available(): raise SystemExit("CUDA requested but unavailable; refusing silent CPU fallback")
    started=time.monotonic(); statuses=[]
    for j in jobs:
        remaining=None if a.max_hours is None else a.max_hours-(time.monotonic()-started)/3600
        if remaining is not None and remaining<2/60: break
        statuses.append(execute_job(j,c,a.data_root,a.out,a.device,remaining,a.resume))
        if statuses[-1]["status"] in ("failed","oom"): continue
    out=Path(a.out); (out/"status_manifest.json").write_text(json.dumps({"completed":statuses,"pending_run_ids":[j["run_id"] for j in jobs[len(statuses):]]},indent=2))
    if statuses:
        metadata={j["run_id"]:j for j in jobs}
        rows=[]
        for st in statuses:
            j=metadata[st["run_id"]]
            rows.append({**{k:j.get(k) for k in ("run_id","protocol","dataset","method","depth","width","seed","epochs","batch_size","lr","threshold","optimizer","data_split")},"n_params":None,"status":st["status"],"runtime_sec":st["runtime_sec"],"peak_cuda_bytes":None,"error":st.get("error")})
        with (out/"runs.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(statuses,indent=2))
if __name__=="__main__": main()

