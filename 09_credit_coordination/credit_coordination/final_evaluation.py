"""Explicit post-freeze held-out evaluator for every saved adapter family."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader,TensorDataset
from .cnn_v2 import RankingCNN
from .datasets_v2 import TinyImageNetDataset,torchvision_cifar
from .experiments import config_hash,initialize_cuda_device,scientific_config
from .models import TheoryResidualMLP


def _load_dataset(name,root,kind):
    if name in ("cifar10","cifar100"):
        from torchvision.transforms import Compose,ToTensor,Normalize
        mean,std=(.4914,.4822,.4465),(.2470,.2435,.2616)
        if kind=="deeperforward": std=(.2470,.2435,.2616)
        ds=torchvision_cifar(name,root,train=False)
        ds.transform=ToTensor() if kind=="cnn" else Compose([ToTensor(),Normalize(mean,std)])
        return ds,10 if name=="cifar10" else 100
    if name=="tiny_imagenet": return TinyImageNetDataset(root,split="heldout",expected_classes=200,image_size=64),200
    raise ValueError(f"official final evaluation is unsupported for {name}")


def _verify_complete(checkpoint,state,cfg,expected_hash):
    if state.get("config_hash")!=expected_hash: raise ValueError("checkpoint configuration identity/hash mismatch")
    status_path=Path(checkpoint).parent/"status.json"
    if status_path.exists(): status=json.loads(status_path.read_text(encoding="utf-8"))
    else:
        for candidate in ("native_result.json","deeperforward_result.json"):
            p=Path(checkpoint).parent/candidate
            if p.exists(): status=json.loads(p.read_text(encoding="utf-8")); break
        else: raise ValueError("checkpoint has no completion status")
    if status.get("status")!="ok": raise ValueError(f"refusing held-out access for incomplete run: {status.get('status')}")
    expected=int(cfg.get("epochs",status.get("completed_epochs",0)))
    completed=int(status.get("completed_epochs",status.get("epochs_completed",expected)))
    if completed<expected: raise ValueError(f"checkpoint is incomplete: {completed}/{expected} epochs")
    return status


def evaluate(checkpoint,data_root,out,device="cuda",confirm_final=False,batch_size=128,baseline_source_root=None,deeperforward_source_root=None):
    if not confirm_final: raise ValueError("held-out data access requires --confirm-final after settings are frozen")
    checkpoint=Path(checkpoint).resolve()
    premeta=json.loads((checkpoint.parent/"config_resolved.json").read_text(encoding="utf-8")) if (checkpoint.parent/"config_resolved.json").exists() else {}
    premethod=premeta.get("method","")
    if premethod in {"ce_bp","bp","vanilla_ffa_native","vanilla_ffa","symba","layer_collab","lpredsim"}:
        if not baseline_source_root: raise ValueError("native final evaluation requires --baseline-source-root before model deserialization")
        sys.path.insert(0,str(Path(baseline_source_root).resolve()/"03_cifar10_unified_benchmark"))
    if premethod=="deeperforward":
        if not deeperforward_source_root: raise ValueError("DeeperForward final evaluation requires --deeperforward-source-root before model deserialization")
        sys.path.insert(0,str(Path(deeperforward_source_root).resolve()))
    state=torch.load(checkpoint,map_location="cpu",weights_only=False)
    kind="cnn"
    if "heads" in state and "optimizers" in state: kind="sgr"
    elif "model_objects" in state: kind="native"
    elif "resolved_config" in state and "model" in state and "optimizer" in state: kind="mlp"
    elif "config" in state and "model" in state: kind="cnn"
    elif "config" in state and "optimizers" in state and "schedulers" in state: kind="deeperforward"
    else: raise ValueError("unrecognized checkpoint schema")
    cfg=state.get("config") or state.get("resolved_config")
    if not isinstance(cfg,dict): raise ValueError("checkpoint missing resolved model configuration")
    if kind=="native":
        from .external_baselines import UPSTREAM_COMMIT
        if state.get("source_commit")!=UPSTREAM_COMMIT: raise ValueError("native source commit does not match the audited adapter")
        exp_hash=config_hash({"baseline":state["baseline"],"source_commit":state["source_commit"],"cfg":state["config"],"split_seed":state["split"]["seed"],"validation_fraction":state["split"]["validation_fraction"]})
        _verify_complete(checkpoint,state,cfg,exp_hash)
    elif kind=="deeperforward":
        from .external_baselines import DEEPER_COMMIT
        expected={"source":DEEPER_COMMIT,"arch":cfg["arch"],"epochs":int(cfg["epochs"]),"batch_size":int(cfg["batch_size"]),"seed":int(cfg["seed"]),"devices":cfg["devices"]}
        if state.get("config")!=expected: raise ValueError("DeeperForward checkpoint configuration identity mismatch")
        exp_hash=config_hash(expected); _verify_complete(checkpoint,state,cfg,exp_hash)
    else:
        resolved_path=checkpoint.parent/"config_resolved.json"
        if not resolved_path.exists(): raise ValueError("checkpoint missing resolved configuration metadata")
        resolved=json.loads(resolved_path.read_text(encoding="utf-8"))
        if state.get("config_hash")!=config_hash(scientific_config(resolved)): raise ValueError("resolved metadata/checkpoint identity mismatch")
        _verify_complete(checkpoint,state,cfg,state["config_hash"])
    method=state.get("baseline",cfg.get("method","")); name=cfg.get("dataset","cifar10")
    data_kind="deeperforward" if kind=="deeperforward" else ("native" if kind=="native" else kind)
    ds,classes=_load_dataset(name,data_root,data_kind); dev=initialize_cuda_device(device); loader=DataLoader(ds,batch_size=batch_size,shuffle=False,num_workers=0)
    model=None
    if kind=="cnn":
        model=RankingCNN(cfg["architecture"],classes=classes,width_multiplier=float(cfg.get("width_multiplier",1.)),residual_blocks=int(cfg.get("residual_blocks",6))).to(dev); model.load_state_dict(state["model"]); model.eval()
    elif kind=="mlp":
        model=TheoryResidualMLP(int(cfg.get("depth",cfg.get("physical_block_count"))),int(cfg["width"]),classes=classes,norm_placement=cfg.get("norm_placement","post_linear"),label_embedding_norm=float(cfg.get("label_embedding_norm_target",cfg.get("label_embedding_norm",1.)))).to(dev); model.load_state_dict(state["model"]); model.eval()
    elif kind=="sgr":
        model=RankingCNN(cfg.get("architecture","cnn3"),classes=classes,width_multiplier=float(cfg.get("width_multiplier",1.)),residual_blocks=int(cfg.get("residual_blocks",6))).to(dev); model.load_state_dict(state["model"]); model.eval()
        from .sgr_runner import SGRLocalHead
        channels=[]
        from torch import nn
        for block in model.blocks:
            conv=next((m for m in reversed(list(block.modules())) if isinstance(m,nn.Conv2d)),None)
            if conv is None: raise ValueError("SGR block output has no convolutional channel count")
            channels.append(conv.out_channels)
        heads=torch.nn.ModuleList([SGRLocalHead(c,classes) for c in channels]).to(dev); heads.load_state_dict(state["heads"]); heads.eval()
    elif kind=="native":
        if not baseline_source_root: raise ValueError("native final evaluation requires --baseline-source-root")
        root=Path(baseline_source_root).resolve(); sys.path.insert(0,str(root/"03_cifar10_unified_benchmark"))
        names={"ce_bp":"bp","bp":"bp","vanilla_ffa_native":"strict_local_ffa","vanilla_ffa":"strict_local_ffa","symba":"symba","layer_collab":"layer_collab","lpredsim":"nokland_lpredsim"}
        module=__import__("algos."+names[method],fromlist=["*"]); objects=state["model_objects"]
    elif kind=="deeperforward":
        if not deeperforward_source_root: raise ValueError("DeeperForward final evaluation requires --deeperforward-source-root")
        from .external_baselines import checked_checkout,DEEPER_COMMIT
        root=checked_checkout(deeperforward_source_root,DEEPER_COMMIT); sys.path.insert(0,str(root))
        mod=__import__("model."+("resnet" if cfg["arch"]=="resnet" else "tinycnn"),fromlist=["*"])
        cls=mod.Resnet if cfg["arch"]=="resnet" else mod.TinyCNN
        model=cls(devices=[dev],epochs=int(cfg["epochs"])); model.load_state_dict(state["model"]); model.to(dev); model.eval()
    correct=seen=0
    with torch.inference_mode():
        for x,y in loader:
            x=x.to(dev); y=y.to(dev)
            if kind=="cnn": pred=model.candidate_scores(x,int(cfg.get("candidate_chunk",10))).argmax(1)
            elif kind=="mlp": pred=model.candidate_scores(x.flatten(1),int(cfg.get("candidate_chunk",128))).argmax(1)
            elif kind=="sgr":
                h=model.stem(x) if hasattr(model,"stem") else x
                for block in model.blocks: h=block(h)
                pred=heads[-1](h).argmax(1)
            elif kind=="native":
                from .external_baselines import evaluate_native_objects
                # single-batch adapter to keep the upstream evaluator's exact predictor semantics
                from torch.utils.data import DataLoader as DL
                metrics=evaluate_native_objects(objects,method,module,DataLoader(TensorDataset(x.detach().cpu(),y.detach().cpu()),batch_size=len(y),shuffle=False),dev)
                correct+=metrics["correct"]; seen+=metrics["examples"]; continue
            else: pred=model(x).argmax(1)
            correct+=int((pred==y).sum()); seen+=len(y)
    result={"status":"ok","checkpoint":str(checkpoint),"config_hash":state["config_hash"],"dataset":name,"method":method,"official_heldout_evaluated":True,"heldout_examples":seen,"accuracy":float(correct/seen) if seen else None,"accuracy_scale":"0-1","device":str(dev)}
    Path(out).parent.mkdir(parents=True,exist_ok=True); Path(out).write_text(json.dumps(result,indent=2)); return result


def main():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",required=True); p.add_argument("--data-root",required=True); p.add_argument("--out",required=True); p.add_argument("--device",default="cuda"); p.add_argument("--batch-size",type=int,default=128); p.add_argument("--confirm-final",action="store_true"); p.add_argument("--baseline-source-root"); p.add_argument("--deeperforward-source-root"); a=p.parse_args()
    print(json.dumps(evaluate(a.checkpoint,a.data_root,a.out,a.device,a.confirm_final,a.batch_size,a.baseline_source_root,a.deeperforward_source_root),indent=2))
if __name__=="__main__": main()
