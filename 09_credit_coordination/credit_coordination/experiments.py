from __future__ import annotations
import argparse,csv,hashlib,json,os,platform,random,time,traceback,subprocess,sys,threading,signal
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from itertools import product
from torch.utils.data import DataLoader,TensorDataset,Subset,Dataset
from .models import TheoryResidualMLP
from .objectives import pair_loss,threshold_loss
from .diagnostics import aggregate_diagnostics
from .interventions import evaluate_matched_steps,metric_interventions,gradients_for_task_and_local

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
    valid_methods={"ranking_ffa","threshold_ffa","aggregate_bp","ce_bp","vanilla_ffa_native","symba","layer_collab","lpredsim","deeperforward","sgr"}
    if not set(c["methods"]).issubset(valid_methods): raise ValueError(f"unknown methods: {sorted(set(c['methods'])-valid_methods)}")
    architecture_set={"cnn3","cnn6","cnn9","cnn12","residual_cnn","resnet18","resnet56"}
    if c.get("architecture") is not None and c["architecture"] not in architecture_set: raise ValueError("unknown architecture adapter")
    if c.get("architectures") is not None and (not c["architectures"] or not set(c["architectures"]).issubset(architecture_set)): raise ValueError("architectures contains an unknown/empty adapter list")
    if c["dataset"] not in {"synthetic","cifar10","cifar100","tiny_imagenet"}: raise ValueError(f"unknown dataset {c['dataset']}")
    if c["dataset"] in {"cifar100","tiny_imagenet"} and not (c.get("architecture") or c.get("architectures")):
        raise ValueError("CIFAR-100 and Tiny ImageNet currently require the CNN architecture adapter")
    native={"ce_bp","vanilla_ffa_native","symba","layer_collab","lpredsim","deeperforward"}
    if set(c["methods"])&native and c["dataset"]!="cifar10": raise ValueError("audited pinned native baselines currently support CIFAR-10 only")
    return c
def config_hash(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()[:16]
_EXECUTION_CONFIG_KEYS={"device","devices","data_root","out","output_dir","workers","worker_count","baseline_source_root","deeperforward_source_root","deeperforward_devices","max_hours","run_id","execution_id","experiment_config_id"}
def scientific_config(config):
    """Canonical behavior-only configuration; paths/devices never poison resume identity."""
    def clean(value):
        if isinstance(value,dict): return {k:clean(v) for k,v in value.items() if k not in _EXECUTION_CONFIG_KEYS}
        if isinstance(value,list): return [clean(v) for v in value]
        if isinstance(value,tuple): return [clean(v) for v in value]
        return value
    return clean(config)
def behavior_config(config):
    return {k:v for k,v in scientific_config(config).items() if k not in {"methods","depths","seeds"}}
def run_id(c,upstream="unknown",config=None):
    job={k:v for k,v in c.items() if k!="run_id"}
    return config_hash({"upstream_commit":upstream,"job":scientific_config(job),"experiment_config":behavior_config(config or {})})
def make_jobs(c):
    scalings=c.get("lr_scalings",["fixed"])
    if any(v not in ("fixed","depth_scaled") for v in scalings): raise ValueError("lr_scalings accepts fixed and depth_scaled")
    jobs=[]
    architectures=c.get("architectures",[c.get("architecture")])
    width_multipliers=c.get("width_multipliers",[c.get("width_multiplier",1.0)])
    horizons=c.get("horizons",[c.get("horizon",1)])
    spectral_rhos=c.get("spectral_rhos",[c.get("spectral_rho",0.0)])
    for scale in scalings:
        for m in c["methods"]:
            for d in c["depths"]:
                for s in c["seeds"]:
                    for architecture,width_multiplier,horizon,rho in product(architectures,width_multipliers,horizons,spectral_rhos):
                        job=dict(protocol=c["protocol"],dataset=c["dataset"],method=m,depth=int(d),seed=int(s),epochs=int(c["epochs"]),width=int(c["width"]),batch_size=int(c["batch_size"]),base_lr=float(c["lr"]),threshold=float(c.get("threshold",2.0)),optimizer="SGD",goodness="sum squared activation",objective="mean-layer aggregate ranking",lr_scaling=scale,data_split=c.get("data_split","official-train stratified 90/10"))
                        if architecture:
                            job.update(architecture=architecture,width_multiplier=float(width_multiplier),horizon=int(horizon),spectral_rho=float(rho),optimizer=c.get("optimizer","SGD"),objective="CNN per-block objective-matched ranking adaptation")
                        jobs.append(job)
    return jobs
def plan_jobs(config_path,out,only_runs=None):
    c=load_config(config_path); jobs=make_jobs(c)
    commit=upstream_commit()
    for j in jobs: j["run_id"]=run_id(j,commit,c)
    if only_runs: jobs=[j for j in jobs if j["run_id"] in set(only_runs.split(","))]
    out=Path(out); out.mkdir(parents=True,exist_ok=True); (out/"plan.json").write_text(json.dumps({"config":c,"runs":jobs,"unresolved_adapters":["native upstream FFA mid-epoch resume hooks","SGR/native CNN/ResNet statistical comparability outside its declared recipe","GPU/CIFAR/Tiny ImageNet execution and multi-GPU runtime verification"],"note":"Run identities include architecture, width, horizon, spectral rho, optimizer, split, seeds and training budget; original MLP job identity remains unchanged when no architecture axis is configured."},indent=2))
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
def rng_state(loader_gen,diagnostic_gen=None):
    return {"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,"loader":loader_gen.get_state(),"diagnostic":diagnostic_gen.get_state() if diagnostic_gen is not None else None}
def restore_rng(s,loader_gen,diagnostic_gen=None):
    random.setstate(s["python"]); np.random.set_state(s["numpy"]); torch.set_rng_state(s["torch"]); loader_gen.set_state(s["loader"])
    if s["cuda"] is not None:
        if not torch.cuda.is_available(): raise RuntimeError("checkpoint contains CUDA RNG state but CUDA is unavailable")
        if len(s["cuda"])!=torch.cuda.device_count(): raise RuntimeError("checkpoint CUDA device count differs from current runtime")
        torch.cuda.set_rng_state_all(s["cuda"])
    elif torch.cuda.is_available(): raise RuntimeError("checkpoint has no CUDA RNG state; refusing a non-reproducible CUDA resume")
    if diagnostic_gen is not None and s.get("diagnostic") is not None: diagnostic_gen.set_state(s["diagnostic"])
def initialize_cuda_device(device):
    device=torch.device(device)
    if device.type!="cuda": return device
    if not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    torch.cuda.init()
    index=torch.cuda.current_device() if device.index is None else int(device.index)
    torch.cuda.set_device(index)
    torch.cuda.reset_peak_memory_stats(index)
    return torch.device("cuda",index)
def atomic_save(payload,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp"); torch.save(payload,tmp); os.replace(tmp,path)

def atomic_csv(path,rows,key_fields):
    if not rows: return
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); unique={}
    for row in rows: unique[tuple(row.get(k) for k in key_fields)]=row
    ordered=sorted(unique.values(),key=lambda r:tuple(str(r.get(k,"")) for k in key_fields))
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(ordered[0])); writer.writeheader(); writer.writerows(ordered)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def uniform_wrong_labels(labels:torch.Tensor,num_classes:int,generator:torch.Generator|None=None)->torch.Tensor:
    """Sample uniformly from the num_classes-1 incorrect labels for each target."""
    if num_classes<2 or torch.any((labels<0)|(labels>=num_classes)): raise ValueError("labels outside declared class range")
    draw=torch.randint(num_classes-1,labels.shape,device=labels.device,generator=generator)
    return draw+(draw>=labels).to(draw.dtype)

class IndexedTensorDataset(Dataset):
    def __init__(self,x,y): self.x=x; self.targets=y.tolist(); self.sample_ids=list(range(len(y)))
    def __len__(self): return len(self.targets)
    def __getitem__(self,i): return self.x[i],self.targets[i]

def stratified_diagnostic_indices(dataset,per_class:int,seed:int,num_classes:int=10):
    targets=np.asarray(dataset.targets); ids=[]; indices=[]; rng=np.random.default_rng(seed)
    for cls in range(num_classes):
        candidates=np.flatnonzero(targets==cls)
        if len(candidates)<per_class: raise ValueError(f"validation split has {len(candidates)} examples for class {cls}; need {per_class}")
        chosen=rng.choice(candidates,size=per_class,replace=False).tolist(); indices.extend(chosen)
    rng.shuffle(indices); ids=[int(dataset.sample_ids[i]) for i in indices]
    return indices,ids

@torch.no_grad()
def calibrate_initial_goodness(model,x,labels,target_mean:float):
    """Scale fixed stem/label inputs to a declared mean goodness target before epoch zero."""
    if target_mean<=0: raise ValueError("initial goodness target must be positive")
    factors=[]; before=None
    for _ in range(32):
        acts=model.forward_chain(x,labels)
        mean=float(torch.stack([model.goodness(h).mean() for h in acts]).mean())
        if before is None: before=mean
        if not np.isfinite(mean) or mean<=0: raise RuntimeError(f"initial goodness is not calibratable: {mean}")
        if abs(mean-target_mean)<=max(1e-8,1e-6*target_mean): break
        factor=float(np.sqrt(target_mean/mean)); factors.append(factor)
        # Keep normalized label embeddings fixed; calibrate only the data stem.
        model.stem.weight.mul_(factor); model.stem.bias.mul_(factor)
    acts=model.forward_chain(x,labels); after=float(torch.stack([model.goodness(h).mean() for h in acts]).mean())
    norms=torch.linalg.vector_norm(model.label.weight.detach(),dim=1).cpu().tolist()
    if abs(after-target_mean)>max(1e-5,1e-4*target_mean): raise RuntimeError(f"initial goodness calibration failed: target={target_mean}, observed={after}")
    return {"target_mean_goodness":float(target_mean),"mean_goodness_before":before,"mean_goodness_after":after,"input_scale_factors":factors,"label_embedding_norms":norms}

def dataset(config,seed):
    if config["dataset"]=="synthetic":
        if config["protocol"]!="smoke": raise ValueError("synthetic data is allowed only for explicit smoke protocol")
        g=torch.Generator().manual_seed(seed); x=torch.randn(config.get("smoke_examples",128),3,32,32,generator=g); y=torch.arange(len(x))%10
        ds=IndexedTensorDataset(x,y); ids=np.arange(len(y)); rng=np.random.default_rng(seed); tr=[]; va=[]
        for cls in range(10):
            ix=ids[y.numpy()==cls]; rng.shuffle(ix); n=max(1,min(len(ix)-1,int(.2*len(ix)))) if len(ix)>1 else len(ix); va.extend(ix[:n]); tr.extend(ix[n:])
        return SubsetWithMetadata(ds,tr),SubsetWithMetadata(ds,va)
    if config["dataset"]!="cifar10": raise ValueError("implemented dataset is CIFAR-10; attach local extracted CIFAR-10 data")
    root=config.get("data_root")
    if not root: raise ValueError("set --data-root to a local CIFAR-10 directory; downloads are disabled")
    try: from torchvision.datasets import CIFAR10
    except Exception as e: raise RuntimeError(f"torchvision CIFAR-10 loader unavailable: {e}") from e
    train=CIFAR10(root=root,train=True,download=False,transform=None)
    # Deterministic class-stratified validation split, without touching official test data.
    rng=np.random.default_rng(seed); labels=np.asarray(train.targets); tr=[]; va=[]
    for cls in range(10):
        idx=np.flatnonzero(labels==cls); rng.shuffle(idx); n=max(1,int(.1*len(idx))); va.extend(idx[:n]); tr.extend(idx[n:])
    mean=torch.tensor((.4914,.4822,.4465))[:,None,None]; std=torch.tensor((.2470,.2435,.2616))[:,None,None]
    class Wrapped(torch.utils.data.Dataset):
        def __init__(self,base,indices=None):
            self.base=base; self.indices=list(range(len(base))) if indices is None else [int(i) for i in indices]
            self.targets=[int(base.targets[i]) for i in self.indices]; self.sample_ids=list(self.indices)
        def __len__(self): return len(self.base) if self.indices is None else len(self.indices)
        def __getitem__(self,i):
            i=int(self.indices[i])
            im,y=self.base[i]; a=torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).float()/255.; return (a-mean)/std,int(y)
    return Wrapped(train,tr),Wrapped(train,va)

class SubsetWithMetadata(Subset):
    def __init__(self,dataset,indices):
        super().__init__(dataset,indices); self.targets=[dataset.targets[i] for i in indices]; self.sample_ids=[dataset.sample_ids[i] for i in indices]

def evaluate_validation(model,loader,negative_labels,device):
    """Full validation accuracy and paired task loss using fixed uniform wrong labels."""
    model.eval(); n=correct=0; loss_sum=0.0; offset=0
    with torch.no_grad():
        for x,y in loader:
            x=x.to(device); y=y.to(device); neg=negative_labels[offset:offset+len(y)].to(device); offset+=len(y)
            pred=model.candidate_scores(x).argmax(1); correct+=int((pred==y).sum())
            margins,_,_=model.margins(x,y,neg); task=pair_loss(torch.stack(margins).mean(0))
            loss_sum+=float(task)*len(y); n+=len(y)
    return (correct/n if n else float("nan"),loss_sum/n if n else float("nan"),n)

def execute_job(job,base_config,data_root,out,device,max_hours=None,resume=False):
    if job["method"]=="sgr":
        from .sgr_runner import run as run_sgr
        rid=job["run_id"]; rd=Path(out)/"runs"/rid
        sgr_cfg={**base_config,"run_id":rid,"data_root":data_root,"seed":job["seed"],"architecture":job.get("architecture","cnn3"),"epochs":job["epochs"],"batch_size":job["batch_size"],"lr":job["base_lr"],"width_multiplier":job.get("width_multiplier",base_config.get("width_multiplier",1.0))}
        began=time.monotonic(); result=run_sgr(sgr_cfg,rd,device,resume,max_hours=max_hours)
        return {"run_id":rid,"status":result["status"],"error":None,"runtime_sec":time.monotonic()-began,"step":result["completed_epochs"],"completed_epochs":result["completed_epochs"],"checkpoint":str(rd/"checkpoint.pt"),"peak_cuda_bytes":result.get("peak_cuda_bytes"),"parameters":result.get("parameter_count"),"architecture":result.get("architecture"),"official_test_evaluated":False}
    native_methods={"ce_bp","vanilla_ffa_native","symba","layer_collab","lpredsim","deeperforward"}
    if job["method"] in native_methods:
        deeper=job["method"]=="deeperforward"
        source=base_config.get("deeperforward_source_root" if deeper else "baseline_source_root")
        if not source: raise ValueError("set baseline_source_root to the verified pinned upstream checkout")
        rid=job["run_id"]; rd=Path(out)/"runs"/rid; rd.mkdir(parents=True,exist_ok=True)
        if resume and deeper and not (rd/"deeperforward_checkpoint.pt").exists(): raise ValueError("cannot resume DeeperForward without its checkpoint")
        if resume and not deeper: raise ValueError("pinned native FFA baseline entry points lack epoch-resume hooks; refusing to overwrite from epoch zero")
        cmd=[sys.executable,"-m","credit_coordination.external_baselines","--baseline",job["method"],"--source-root",str(source),"--data-root",str(data_root or base_config.get("data_root","")),"--out",str(rd),"--device",str(device),"--epochs",str(job["epochs"]),"--batch-size",str(job["batch_size"]),"--seed",str(job["seed"]),"--arch",base_config.get("deeperforward_arch","resnet") if deeper else job.get("architecture",base_config.get("native_arch","cnn3"))]
        if deeper and max_hours is not None: cmd += ["--max-hours",str(max_hours)]
        if deeper: cmd += ["--resume"] if resume else []
        if deeper and base_config.get("deeperforward_devices"): cmd += ["--devices",",".join(base_config["deeperforward_devices"])]
        began=time.monotonic()
        with (rd/"worker.log").open("w",encoding="utf-8") as log: subprocess.run(cmd,cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=subprocess.STDOUT,check=True)
        filename="deeperforward_result.json" if deeper else "native_result.json"; result=json.loads((rd/filename).read_text())
        checkpoint_file=result["checkpoint"]
        return {"run_id":rid,"status":result["status"],"error":None,"runtime_sec":time.monotonic()-began,"step":result.get("epochs",result.get("epochs_completed")),"completed_epochs":result.get("epochs",result.get("epochs_completed")),"checkpoint":str(rd/checkpoint_file),"peak_cuda_bytes":result.get("peak_cuda_bytes"),"parameters":result.get("parameters",result.get("parameter_count")),"architecture":result.get("arch",result.get("architecture")),"official_test_evaluated":False,"validation_accuracy":result.get("validation_accuracy_final")}
    if job.get("architecture"):
        from .cnn_runner import run as run_cnn
        rid=job["run_id"]; rd=Path(out)/"runs"/rid
        cnn_cfg={**base_config,"run_id":rid,"data_root":data_root,"seed":job["seed"],"architecture":job["architecture"],"method":job["method"],"epochs":job["epochs"],"batch_size":job["batch_size"],"lr":job["base_lr"]*(job["depth"] if job["lr_scaling"]=="depth_scaled" else 1.0),"width_multiplier":float(job.get("width_multiplier",base_config.get("width_multiplier",1.0))),"horizon":int(job.get("horizon",base_config.get("horizon",1))),"spectral_rho":float(job.get("spectral_rho",base_config.get("spectral_rho",0.0)))}
        began=time.monotonic(); result=run_cnn(cnn_cfg,rd,device=device,resume=resume,max_hours=max_hours)
        return {"run_id":rid,"status":result["status"],"error":result.get("error"),"runtime_sec":time.monotonic()-began,"step":result.get("completed_epochs"),"completed_epochs":result.get("completed_epochs"),"checkpoint":str(rd/"checkpoint.pt"),"peak_cuda_bytes":result.get("peak_cuda_bytes"),"parameters":result.get("parameters"),"architecture":result.get("architecture"),"official_test_evaluated":False}
    cfg={**base_config,"data_root":data_root}; rid=job["run_id"]; rd=Path(out)/"runs"/rid; rd.mkdir(parents=True,exist_ok=True)
    ds=dataset(cfg,job["seed"]); train_ds,val_ds=ds
    diag_per_class=int(cfg.get("diagnostic_per_class",2)); diag_indices,diag_ids=stratified_diagnostic_indices(val_ds,diag_per_class,job["seed"]+101)
    diag_ds=Subset(val_ds,diag_indices); diag_dl=DataLoader(diag_ds,batch_size=len(diag_indices),shuffle=False,num_workers=0)
    gen=torch.Generator().manual_seed(job["seed"]+313)
    train_dl=DataLoader(train_ds,batch_size=job["batch_size"],shuffle=True,generator=gen,num_workers=0)
    val_dl=DataLoader(val_ds,batch_size=job["batch_size"],shuffle=False,num_workers=0)
    torch.manual_seed(job["seed"]); device=initialize_cuda_device(device)
    model=TheoryResidualMLP(job["depth"],job["width"],norm_placement=cfg.get("norm_placement","post_linear"),label_embedding_norm=float(cfg.get("label_embedding_norm",1.0))).to(device)
    dx,dy=next(iter(diag_dl)); dx=dx.to(device); dy=dy.to(device)
    calibration_per_class=int(cfg.get("calibration_per_class",1))
    calibration_indices,calibration_ids=stratified_diagnostic_indices(train_ds,calibration_per_class,job["seed"]+211)
    calibration_dl=DataLoader(Subset(train_ds,calibration_indices),batch_size=len(calibration_indices),shuffle=False,num_workers=0)
    cx,cy=next(iter(calibration_dl)); cx=cx.to(device); cy=cy.to(device)
    calibration=calibrate_initial_goodness(model,cx,cy,float(cfg.get("initial_goodness_target",job["width"])))
    diagnostic_generator=torch.Generator().manual_seed(job["seed"]+919)
    dneg=uniform_wrong_labels(dy.detach().cpu(),10,diagnostic_generator).to(device)
    validation_generator=torch.Generator().manual_seed(job["seed"]+1217)
    validation_negatives=uniform_wrong_labels(torch.as_tensor(val_ds.targets,dtype=torch.long),10,validation_generator)
    with torch.no_grad():
        calibration_negatives=uniform_wrong_labels(cy.detach().cpu(),10,torch.Generator().manual_seed(job["seed"]+221)).to(device)
        _,dhp,dhn=model.margins(cx,cy,calibration_negatives)
        threshold=float(torch.stack([torch.cat([model.goodness(a),model.goodness(b)]) for a,b in zip(dhp,dhn)]).mean())
    if job["method"]!="threshold_ffa": threshold=float(cfg.get("threshold",threshold))
    lr=float(job["base_lr"])*(job["depth"] if job["lr_scaling"]=="depth_scaled" else 1.0)
    exp_cfg=behavior_config(cfg)
    exp_id=config_hash({"experiment_config":exp_cfg,"job":scientific_config({k:v for k,v in job.items() if k not in {"run_id","seed"}})})
    resolved={**job,"lr":lr,"base_lr":float(job["base_lr"]),"calibrated_threshold":threshold,"goodness_calibration":calibration,"norm_placement":model.norm_placement,"label_embedding_norm_target":model.label_embedding_norm,"initial_goodness_target":float(cfg.get("initial_goodness_target",job["width"])),"experiment_config":cfg,"experiment_config_id":exp_id,"calibration_sample_ids":calibration_ids,"calibration_labels":cy.detach().cpu().tolist(),"data_root":str(data_root) if data_root else None,"device":str(device),"schema_version":3,"block_definition":"each residual Linear weight; fixed stem and label embedding excluded","diagnostic_mode":"eval","diagnostic_split":"fixed class-stratified validation batch","diagnostic_sample_ids":diag_ids,"diagnostic_negative_labels":dneg.detach().cpu().tolist(),"official_test_evaluation":"disabled for smoke, pilot and tuning","transport_assumptions":"fixed-width residual chain; primary GELU(LayerNorm(Wx)); positive stabilizer"}
    (rd/"config_resolved.json").write_text(json.dumps(resolved,indent=2)); (rd/"diagnostic_samples.json").write_text(json.dumps({"sample_ids":diag_ids,"positive_labels":dy.detach().cpu().tolist(),"negative_labels":dneg.detach().cpu().tolist(),"classes_covered":sorted(set(dy.detach().cpu().tolist()))},indent=2)); (rd/"calibration_samples.json").write_text(json.dumps({"sample_ids":calibration_ids,"labels":cy.detach().cpu().tolist(),"split":"training"},indent=2)); (rd/"environment.json").write_text(json.dumps(environment(),indent=2))
    optim=torch.optim.SGD(model.blocks.parameters(),lr=lr); start=1; step=0; ckpt=rd/"checkpoint.pt"; cfg_hash=config_hash(scientific_config(resolved))
    train_rows=[]; credit_rows=[]; layer_rows=[]; step_rows=[]; intervention_rows=[]
    for name,target in (("training.csv","training"),("credit.csv","credit"),("layer.csv","layer"),("steps.csv","steps"),("interventions.csv","interventions")):
        existing=rd/name
        if resume and existing.exists():
            with existing.open(newline="",encoding="utf-8") as f: old=list(csv.DictReader(f))
            if target=="training": train_rows=old
            elif target=="credit": credit_rows=old
            elif target=="layer": layer_rows=old
            elif target=="steps": step_rows=old
            else: intervention_rows=old
    if resume and ckpt.exists():
        state=torch.load(ckpt,map_location="cpu",weights_only=False)
        if state["config_hash"]!=cfg_hash: raise ValueError("checkpoint resolved-config hash mismatch")
        model.load_state_dict(state["model"]); optim.load_state_dict(state["optimizer"]); start=max(1,int(state["epoch"])+1); step=int(state["step"]); restore_rng(state["rng"],gen,diagnostic_generator)
    start_time=time.monotonic(); status="ok"; err=None
    try:
        diagnostic_epochs={0,1,5,*range(10,job["epochs"]+1,10),job["epochs"]}
        def record_epoch(epoch,train_loss):
            nonlocal train_rows,credit_rows,layer_rows,step_rows,intervention_rows
            val_acc,val_loss,val_n=evaluate_validation(model,val_dl,validation_negatives,device)
            row={"run_id":rid,"epoch":epoch,"step":step,"train_loss":train_loss,"val_loss":val_loss,"val_acc":val_acc,"test_acc_if_final":None,"lr":lr,"elapsed_sec":time.monotonic()-start_time,"validation_examples":val_n,"official_test_evaluated":False}
            train_rows=[r for r in train_rows if not (r.get("run_id")==rid and int(r["epoch"])==epoch)]+[row]
            if epoch in diagnostic_epochs:
                kind="threshold" if job["method"]=="threshold_ffa" else "ranking"; gkind="actual_bp" if job["method"]=="aggregate_bp" else "actual_local"
                diag=aggregate_diagnostics(model,dx,dy,dneg,local_kind=kind,threshold=threshold,gradient_kind=gkind,goodness_pairs=int(cfg.get("goodness_gram_pairs",2)))
                tolerance=float(cfg.get("diagnostic_balance_tolerance",1e-7))
                if not np.isfinite(diag.balance_error_scaled) or diag.balance_error_scaled>tolerance:
                    raise RuntimeError(f"diagnostic balance tolerance failed: observed={diag.balance_error_scaled}, tolerance={tolerance}")
                meta={"run_id":rid,"epoch":epoch,"step":step,"diag_batch_id":"fixed_stratified_val","objective":"mean-layer paired ranking","gradient_kind":"actual_bp" if gkind=="actual_bp" else "raw local","D":diag.D,"O":diag.O,"CUE":diag.CUE,"B":diag.B,"Q":diag.Q,"V":diag.V,"X":diag.X,"B_over_O":diag.B/diag.O if diag.O is not None and diag.O>0 else None,"Q_over_O":diag.Q/diag.O if diag.O is not None and diag.O>0 else None,"V_over_O":diag.V/diag.O if diag.O is not None and diag.O>0 else None,"X_over_O":diag.X/diag.O if diag.O is not None and diag.O>0 else None,"ELC":diag.ELC,"ELC_per_layer":diag.ELC_per_layer,"ELC_valid":diag.ELC_valid,"ELC_invalid_reason":diag.ELC_invalid_reason,"zero_error_layers":diag.zero_error_layers,"balance_error_abs":diag.balance_error_abs,"balance_error_scaled":diag.balance_error_scaled,"terminal_residual":diag.terminal_residual,"valid":diag.valid,"invalid_reason":diag.invalid_reason,"diagnostic_sample_ids":json.dumps(diag_ids),"negative_labels":json.dumps(dneg.detach().cpu().tolist()),"norm_placement":model.norm_placement,"local_objective":kind}
                credit_rows=[r for r in credit_rows if not (r.get("run_id")==rid and int(r["epoch"])==epoch)]+[meta]
                layer_rows=[r for r in layer_rows if not (r.get("run_id")==rid and int(r["epoch"])==epoch)]+[{"run_id":rid,"epoch":epoch,"diag_batch_id":"fixed_stratified_val",**v} for v in diag.layers]
                intervention_epochs=set(int(v) for v in cfg.get("intervention_epochs",[1,5,job["epochs"]]))
                if cfg.get("run_matched_norm",False) and epoch in intervention_epochs:
                    task,blocks,local_g,task_b,direct_d=gradients_for_task_and_local(model,dx,dy,dneg,kind,threshold,actual_bp=(gkind=="actual_bp"))
                    def task_fn():
                        mm,_,_=model.margins(dx,dy,dneg)
                        return pair_loss(torch.stack(mm).mean(0))
                    matched=evaluate_matched_steps(model,task_fn,blocks,local_g,task_b,lr,compute_curvature=bool(cfg.get("directional_curvature",True)),seed=job["seed"]+epoch)
                    step_rows=[r for r in step_rows if not (r.get("run_id")==rid and int(r["epoch"])==epoch)]+[{"run_id":rid,"epoch":epoch,"diag_batch_id":"fixed_stratified_val","seed":job["seed"],"method":job["method"],**v} for v in matched]
                    weighted=metric_interventions([[job["depth"]*q for q in block] for block in task_b],local_g,direct_d,job["depth"])
                    intervention_rows=[r for r in intervention_rows if not (r.get("run_id")==rid and int(r["epoch"])==epoch)]+[{"run_id":rid,"epoch":epoch,"seed":job["seed"],"method":job["method"],"paired_state_id":f"{rid}:{epoch}",**v} for v in weighted]
            # Metrics reach disk atomically before the checkpoint advances its epoch.
            atomic_csv(rd/"training.csv",train_rows,("run_id","epoch")); atomic_csv(rd/"credit.csv",credit_rows,("run_id","epoch")); atomic_csv(rd/"layer.csv",layer_rows,("run_id","epoch","layer_id")); atomic_csv(rd/"steps.csv",step_rows,("run_id","epoch","direction","alpha")); atomic_csv(rd/"interventions.csv",intervention_rows,("run_id","epoch","treatment"))
            payload={"model":model.state_dict(),"optimizer":optim.state_dict(),"epoch":epoch,"step":step,"rows":train_rows,"rng":rng_state(gen,diagnostic_generator),"config_hash":cfg_hash,"resolved_config":resolved}
            atomic_save(payload,ckpt)
            retained=set(int(v) for v in cfg.get("retain_checkpoint_epochs",[0,1,5,10,20,50,100,200,job["epochs"]]))
            if epoch in retained: atomic_save(payload,rd/"checkpoints"/f"epoch_{epoch:04d}.pt")
        if not (resume and ckpt.exists()):
            record_epoch(0,None)
        for epoch in range(start,job["epochs"]+1):
            model.train(); losses=[]
            for x,y in train_dl:
                x=x.to(device); y=y.to(device); neg=uniform_wrong_labels(y,10)
                if job["method"]=="aggregate_bp":
                    margins,_,_=model.margins(x,y,neg); loss=pair_loss(torch.stack(margins).mean(0)); optim.zero_grad(set_to_none=True); loss.backward(); optim.step()
                else:
                    if job["method"]=="threshold_ffa":
                        hp=model.forward_chain(x,y,detach_between=True); hn=model.forward_chain(x,neg,detach_between=True); scores=[(model.goodness(a),model.goodness(b)) for a,b in zip(hp,hn)]
                    else: margins,_,_=model.margins(x,y,neg,detach_between=True)
                    optim.zero_grad(set_to_none=True); epoch_losses=[]
                    for j,block in enumerate(model.blocks):
                        loss=pair_loss(margins[j]) if job["method"]=="ranking_ffa" else threshold_loss(*scores[j],threshold)
                        grads=torch.autograd.grad(loss,list(block.parameters()),retain_graph=True,allow_unused=True)
                        for p,g in zip(block.parameters(),grads): p.grad=None if g is None else g.detach()
                        epoch_losses.append(loss.detach())
                    optim.step(); loss=torch.stack(epoch_losses).mean()
                losses.append(float(loss.detach())); step+=1
            record_epoch(epoch,float(np.mean(losses)))
            if max_hours is not None and (max_hours*3600-(time.monotonic()-start_time))<120: status="pending_budget"; break
    except torch.cuda.OutOfMemoryError as e:
        status="oom"; err=f"{type(e).__name__}: {e}"; torch.cuda.empty_cache()
    except Exception as e: status="failed"; err=f"{type(e).__name__}: {e}"; (rd/"traceback.txt").write_text(traceback.format_exc())
    st={"run_id":rid,"status":status,"error":err,"runtime_sec":time.monotonic()-start_time,"step":step,"completed_epochs":max((int(r["epoch"]) for r in train_rows),default=-1),"checkpoint":str(ckpt) if ckpt.exists() else None,"peak_cuda_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,"official_test_evaluated":False}; (rd/"status.json").write_text(json.dumps(st,indent=2)); return st

def schedule_jobs(jobs,base_config,data_root,out,devices,max_hours=None,resume=False):
    """Threaded dispatcher, isolated subprocess training, atomic ownership/status."""
    out=Path(out); out.mkdir(parents=True,exist_ok=True); next_job=0; lock=threading.Lock(); began=time.monotonic()
    def live_lease(lease):
        try:
            info=json.loads(lease.read_text()); pid=int(info["pid"])
            os.kill(pid,0)
            return True
        except (OSError,ValueError,KeyError,json.JSONDecodeError): return False
    def atomic_json(path,payload):
        tmp=path.with_suffix(path.suffix+".tmp"); tmp.write_text(json.dumps(payload,indent=2),encoding="utf-8"); os.replace(tmp,path)
    def worker(device):
        nonlocal next_job
        completed=[]
        while True:
            with lock:
                if next_job>=len(jobs): return completed
                index=next_job; next_job+=1; job=jobs[index]
            remaining=None if max_hours is None else max_hours-(time.monotonic()-began)/3600
            if remaining is not None and remaining<2/60:
                completed.append({"run_id":job["run_id"],"status":"pending_budget","error":"less than two minutes remain for safe checkpoint cleanup","runtime_sec":0.,"peak_cuda_bytes":None}); continue
            rd=out/"runs"/job["run_id"]; rd.mkdir(parents=True,exist_ok=True); lease=rd/"worker.lock"
            previous=rd/"status.json"
            if resume and previous.exists():
                try:
                    old=json.loads(previous.read_text())
                    old_checkpoint=old.get("checkpoint")
                    if old.get("status")=="ok" and old_checkpoint and Path(old_checkpoint).exists():
                        completed.append(old); continue
                except (OSError,json.JSONDecodeError): pass
            try:
                with lease.open("x",encoding="utf-8") as f: f.write(json.dumps({"pid":os.getpid(),"device":str(device),"started":time.time()}))
            except FileExistsError:
                if live_lease(lease):
                    completed.append({"run_id":job["run_id"],"status":"already_owned","error":"run is held by a live worker","runtime_sec":0.,"peak_cuda_bytes":None}); continue
                stale=lease.with_suffix(f".stale.{int(time.time()*1000)}")
                try: os.replace(lease,stale); stale.unlink()
                except OSError:
                    completed.append({"run_id":job["run_id"],"status":"already_owned","error":"stale lease is concurrently being recovered","runtime_sec":0.,"peak_cuda_bytes":None}); continue
                try:
                    with lease.open("x",encoding="utf-8") as f: f.write(json.dumps({"pid":os.getpid(),"device":str(device),"started":time.time()}))
                except FileExistsError:
                    completed.append({"run_id":job["run_id"],"status":"already_owned","error":"run was claimed during stale lease recovery","runtime_sec":0.,"peak_cuda_bytes":None}); continue
            atomic_json(previous,{"run_id":job["run_id"],"status":"running","device":str(device),"started":time.time()})
            payload={"job":job,"config":base_config,"data_root":data_root,"out":str(out),"device":str(device),"max_hours":remaining,"resume":bool(resume)}
            request=rd/"worker_request.json"; atomic_json(request,payload)
            began_job=time.monotonic()
            try:
                with (rd/"worker.log").open("w",encoding="utf-8") as log:
                    child=subprocess.Popen([sys.executable,"-m","credit_coordination.worker",str(request)],cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=subprocess.STDOUT)
                    atomic_json(lease,{"pid":child.pid,"device":str(device),"started":time.time(),"run_id":job["run_id"]})
                    return_code=child.wait()
                if return_code!=0: raise subprocess.CalledProcessError(return_code,child.args)
                status=json.loads(previous.read_text(encoding="utf-8"))
                status["runtime_sec"]=float(status.get("runtime_sec",time.monotonic()-began_job))
            except Exception as exc:
                status={"run_id":job["run_id"],"status":"failed","error":f"{type(exc).__name__}: {exc}","runtime_sec":0.,"peak_cuda_bytes":None}
                (rd/"traceback.txt").write_text(traceback.format_exc(),encoding="utf-8")
            atomic_json(previous,status)
            try: lease.unlink()
            except OSError: pass
            completed.append(status)
    statuses=[]
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures=[pool.submit(worker,device) for device in devices]
        for future in futures: statuses.extend(future.result())
    by_id={s["run_id"]:s for s in statuses}
    return [by_id.get(j["run_id"],{"run_id":j["run_id"],"status":"pending","error":None,"runtime_sec":0.}) for j in jobs]

def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest="cmd",required=True)
    for name in ("plan","run"):
        p=sub.add_parser(name); p.add_argument("--config",required=True); p.add_argument("--out",required=True); p.add_argument("--device",default="cpu"); p.add_argument("--devices"); p.add_argument("--workers",type=int,default=1); p.add_argument("--data-root"); p.add_argument("--baseline-source-root"); p.add_argument("--deeperforward-source-root"); p.add_argument("--deeperforward-devices"); p.add_argument("--only-runs"); p.add_argument("--seed",type=int); p.add_argument("--seeds"); p.add_argument("--depths"); p.add_argument("--max-hours",type=float); p.add_argument("--resume",action="store_true"); p.add_argument("--dry-run",action="store_true")
    a=ap.parse_args(); c=load_config(a.config)
    if a.baseline_source_root: c["baseline_source_root"]=a.baseline_source_root
    if a.deeperforward_source_root: c["deeperforward_source_root"]=a.deeperforward_source_root
    if a.deeperforward_devices: c["deeperforward_devices"]=[v.strip() for v in a.deeperforward_devices.split(",") if v.strip()]
    if a.seed is not None: c["seeds"]=[a.seed]
    if a.seeds: c["seeds"]=[int(v) for v in a.seeds.split(",") if v.strip()]
    if a.depths: c["depths"]=[int(v) for v in a.depths.split(",") if v.strip()]
    filtered=bool(a.seed is not None or a.seeds or a.depths)
    if not filtered: jobs=plan_jobs(a.config,a.out,a.only_runs)
    else:
        jobs=make_jobs(c)
        commit=upstream_commit()
        for j in jobs: j["run_id"]=run_id(j,commit,c)
        if a.only_runs: jobs=[j for j in jobs if j["run_id"] in set(a.only_runs.split(","))]
        Path(a.out).mkdir(parents=True,exist_ok=True); (Path(a.out)/"plan.json").write_text(json.dumps({"config":c,"runs":jobs,"unresolved_adapters":["native CNN3/6/9 E7","spectral intervention E5","grouped locality E6"],"note":"Theory-aligned residual MLP adaptation."},indent=2))
        print(f"Planned {len(jobs)} filtered runs")
        for j in jobs: print(f"{j['run_id']} {j['dataset']} {j['method']} L={j['depth']} seed={j['seed']} epochs={j['epochs']}")
    if a.cmd=="plan" or a.dry_run: return
    devices=[d.strip() for d in a.devices.split(",") if d.strip()] if a.devices else [a.device]*max(1,a.workers)
    if a.workers<1 or (a.devices and len(devices)!=a.workers): raise SystemExit("--workers must equal the count of --devices")
    cuda_devices=[str(torch.device(d)) for d in devices if str(d).startswith("cuda")]
    if cuda_devices and not torch.cuda.is_available(): raise SystemExit("CUDA requested but unavailable; refusing silent CPU fallback")
    if len(cuda_devices)!=len(set(cuda_devices)): raise SystemExit("parallel CUDA workers must use distinct devices")
    statuses=schedule_jobs(jobs,c,a.data_root,a.out,devices,a.max_hours,a.resume)
    out=Path(a.out); manifest=out/"status_manifest.json"; temp=manifest.with_suffix(".json.tmp"); temp.write_text(json.dumps({"completed":statuses,"pending_run_ids":[s["run_id"] for s in statuses if s["status"].startswith("pending") or s["status"]=="already_owned"]},indent=2)); os.replace(temp,manifest)
    if statuses:
        metadata={j["run_id"]:j for j in jobs}
        rows=[]
        for st in statuses:
            j=metadata[st["run_id"]]
            rows.append({**{k:j.get(k) for k in ("run_id","protocol","dataset","method","architecture","depth","width","width_multiplier","horizon","spectral_rho","seed","epochs","batch_size","base_lr","lr_scaling","threshold","optimizer","data_split")},"n_params":st.get("parameters"),"status":st["status"],"runtime_sec":st["runtime_sec"],"peak_cuda_bytes":st.get("peak_cuda_bytes"),"error":st.get("error")})
        atomic_csv(out/"runs.csv",rows,("run_id",))
    print(json.dumps(statuses,indent=2))
    if (c["protocol"]=="smoke" or c.get("strict_smoke",False)) and (len(statuses)!=len(jobs) or any(s["status"]!="ok" for s in statuses)):
        raise SystemExit("STRICT_SMOKE_FAIL: one or more strict preflight runs failed, OOMed, or remained pending")
if __name__=="__main__": main()

