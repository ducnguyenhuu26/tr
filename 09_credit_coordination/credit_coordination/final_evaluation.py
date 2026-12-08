"""Explicit post-freeze held-out evaluation for saved CNN checkpoints."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from .cnn_v2 import RankingCNN
from .datasets_v2 import TinyImageNetDataset,torchvision_cifar
from .experiments import config_hash,initialize_cuda_device

def evaluate(checkpoint,data_root,out,device="cuda",confirm_final=False,batch_size=128):
    if not confirm_final: raise ValueError("held-out data access requires --confirm-final after settings are frozen")
    state=torch.load(checkpoint,map_location="cpu",weights_only=False); cfg=state.get("config")
    if not isinstance(cfg,dict) or state.get("config_hash")!=config_hash(cfg): raise ValueError("checkpoint configuration hash mismatch")
    name=cfg["dataset"]
    if name in ("cifar10","cifar100"):
        from torchvision.transforms import ToTensor
        ds=torchvision_cifar(name,data_root,train=False); ds.transform=ToTensor(); classes=10 if name=="cifar10" else 100
    elif name=="tiny_imagenet": ds=TinyImageNetDataset(data_root,split="heldout",expected_classes=200,image_size=64); classes=200
    else: raise ValueError("final held-out evaluation is available only for registered real datasets")
    dev=initialize_cuda_device(device); model=RankingCNN(cfg["architecture"],classes=classes,width_multiplier=float(cfg.get("width_multiplier",1.)),residual_blocks=int(cfg.get("residual_blocks",6))).to(dev)
    model.load_state_dict(state["model"]); model.eval(); loader=DataLoader(ds,batch_size=batch_size,shuffle=False,num_workers=0)
    correct=seen=0
    with torch.inference_mode():
        for x,y in loader:
            x=x.to(dev); y=y.to(dev); correct+=int((model.candidate_scores(x,int(cfg.get("candidate_chunk",10))).argmax(1)==y).sum()); seen+=len(y)
    result={"status":"ok","checkpoint":str(Path(checkpoint).resolve()),"config_hash":state["config_hash"],"dataset":name,"official_heldout_evaluated":True,"heldout_examples":seen,"accuracy":correct/seen if seen else None,"device":str(dev)}
    Path(out).parent.mkdir(parents=True,exist_ok=True); Path(out).write_text(json.dumps(result,indent=2)); return result

def main():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",required=True); p.add_argument("--data-root",required=True); p.add_argument("--out",required=True); p.add_argument("--device",default="cuda"); p.add_argument("--batch-size",type=int,default=128); p.add_argument("--confirm-final",action="store_true"); a=p.parse_args()
    print(json.dumps(evaluate(a.checkpoint,a.data_root,a.out,a.device,a.confirm_final,a.batch_size),indent=2))
if __name__=="__main__": main()
