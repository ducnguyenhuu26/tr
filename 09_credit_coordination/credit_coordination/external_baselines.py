"""Adapters for externally obtained baseline source trees.

External code is executed in an isolated worker process, because these projects
use colliding top-level module names. No reference source is redistributed.
"""
from __future__ import annotations
import argparse, importlib, json, subprocess, sys
from pathlib import Path

DEEPER_COMMIT="f6f5e481a5fa97f89a73c9de3049f5239117ca35"
UPSTREAM_COMMIT="acb343c5b53149ca790b397b68433c18468f000e"

def checked_checkout(root, expected):
    root=Path(root).resolve()
    if not root.is_dir(): raise FileNotFoundError(f"baseline checkout not found: {root}")
    rev=subprocess.run(["git","rev-parse","HEAD"],cwd=root,check=True,capture_output=True,text=True).stdout.strip()
    if rev!=expected: raise ValueError(f"expected source commit {expected}, got {rev} in {root}")
    dirty=subprocess.run(["git","status","--porcelain","--untracked-files=no"],cwd=root,check=True,capture_output=True,text=True).stdout.strip()
    if dirty: raise ValueError(f"baseline checkout has modified tracked files: {root}")
    return root

def deeperforward_tinycnn(root, classes=10, device="cpu", epochs=150):
    root=checked_checkout(root,DEEPER_COMMIT)
    if "model" in sys.modules: raise RuntimeError("module name 'model' already imported; use an isolated worker")
    sys.path.insert(0,str(root))
    module=importlib.import_module("model.tinycnn")
    return module.TinyCNN(num_class=classes,devices=[device],epochs=epochs)

def run_deeper_smoke(root, device="cpu"):
    import torch
    torch.set_num_threads(1)
    model=deeperforward_tinycnn(root,device=device,epochs=1)
    x=torch.randn(2,3,8,8,device=device); y=torch.tensor([0,1],device=device)
    before=model.layers[0].conv.weight.detach().clone()
    model.update([(x,y)])
    model.eval()
    with torch.no_grad(): output=model(x)
    if output.shape!=(2,10) or not bool(torch.isfinite(output).all()): raise RuntimeError("invalid DeeperForward output")
    if torch.equal(before,model.layers[0].conv.weight): raise RuntimeError("DeeperForward optimizer did not update")
    return {"baseline":"DeeperForward TinyCNN","reference_commit":DEEPER_COMMIT,"status":"ok","device":device,"steps":1,"output_shape":list(output.shape)}

def run_upstream_smoke(root, baseline, device="cpu"):
    """Exercise upstream native train functions with synthetic train/validation loaders.

    The upstream training entry points call their second loader 'test'; here that
    loader is an explicitly synthetic validation fixture, never the official test set.
    Run each baseline in a fresh process to isolate upstream top-level modules.
    """
    import torch
    from torch.utils.data import TensorDataset,DataLoader
    names={"bp":"bp","vanilla_ffa":"strict_local_ffa","symba":"symba","layer_collab":"layer_collab","lpredsim":"nokland_lpredsim"}
    if baseline not in names: raise ValueError(f"unsupported upstream baseline {baseline}")
    root=checked_checkout(root,UPSTREAM_COMMIT); torch.set_num_threads(1)
    sys.path.insert(0,str(root/"03_cifar10_unified_benchmark"))
    module=importlib.import_module("algos."+names[baseline])
    rng=torch.Generator().manual_seed(103)
    images=torch.randn(2,3,16,16,generator=rng); labels=torch.tensor([0,1])
    loader=DataLoader(TensorDataset(images,labels),batch_size=2,shuffle=False)
    module.get_cifar10_loaders=lambda *args,**kwargs:(loader,loader)
    cfg={"arch":"cnn3","lr":.001,"batch_size":2,"epochs":1,"device":device,"seed":0}
    result=module.train(cfg)
    if result.status!="ok": raise RuntimeError(f"upstream baseline failed: {result.status}")
    return {"baseline":baseline,"reference_commit":UPSTREAM_COMMIT,"status":"ok","device":device,"fixture":"synthetic train and validation only","epochs":1}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--baseline",choices=["deeperforward","bp","vanilla_ffa","symba","layer_collab","lpredsim"],required=True); p.add_argument("--source-root",required=True); p.add_argument("--device",default="cpu"); a=p.parse_args()
    result=run_deeper_smoke(a.source_root,a.device) if a.baseline=="deeperforward" else run_upstream_smoke(a.source_root,a.baseline,a.device)
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
