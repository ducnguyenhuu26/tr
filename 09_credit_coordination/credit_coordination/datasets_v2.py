"""Dataset metadata and reproducible balanced validation probe selection."""
from dataclasses import dataclass
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset

@dataclass(frozen=True)
class DatasetSpec:
    name: str
    classes: int
    channels: int
    image_size: int
    per_class_probe: int

SPECS={
    "cifar10":DatasetSpec("cifar10",10,3,32,20),
    "cifar100":DatasetSpec("cifar100",100,3,32,2),
    "tiny_imagenet":DatasetSpec("tiny_imagenet",200,3,64,1),
    "mnist":DatasetSpec("mnist",10,1,28,20),
}

def make_probe_bank(targets, sample_ids, spec:DatasetSpec, seed:int, batches:int=4, per_class:int|None=None):
    """Pick disjoint balanced probes and fixed incorrect labels from validation IDs."""
    targets=np.asarray(targets,dtype=np.int64); sample_ids=np.asarray(sample_ids)
    if targets.ndim!=1 or len(targets)!=len(sample_ids): raise ValueError("targets and IDs must be matching vectors")
    if len(set(sample_ids.tolist()))!=len(sample_ids): raise ValueError("sample IDs must be unique")
    if np.any((targets<0)|(targets>=spec.classes)): raise ValueError("target out of range")
    n=spec.per_class_probe if per_class is None else int(per_class)
    if n<1 or batches<1: raise ValueError("positive probe size and batch count required")
    rng=np.random.default_rng(seed); selected=[]
    for cls in range(spec.classes):
        ix=np.flatnonzero(targets==cls)
        if len(ix)<n*batches: raise ValueError(f"class {cls} has {len(ix)} samples; need {n*batches}")
        selected.append(rng.choice(ix,size=n*batches,replace=False).reshape(batches,n))
    result=[]
    for batch in range(batches):
        ix=np.concatenate([v[batch] for v in selected]); rng.shuffle(ix)
        labels=targets[ix]; draw=rng.integers(0,spec.classes-1,size=len(ix)); wrong=draw+(draw>=labels)
        result.append({"sample_ids":sample_ids[ix].tolist(),"labels":labels.tolist(),"negative_labels":wrong.tolist()})
    return result

def stratified_split(targets,seed,validation_fraction=.1):
    targets=np.asarray(targets,dtype=np.int64)
    if not 0<validation_fraction<1: raise ValueError("validation fraction must be between 0 and 1")
    rng=np.random.default_rng(seed); train=[]; val=[]
    for cls in np.unique(targets):
        ix=np.flatnonzero(targets==cls); rng.shuffle(ix)
        if len(ix)<2: raise ValueError(f"class {cls} needs at least two training samples")
        n=min(len(ix)-1,max(1,int(len(ix)*validation_fraction)))
        val.extend(ix[:n].tolist()); train.extend(ix[n:].tolist())
    return train,val

def tiny_imagenet_index(root,split="train",expected_classes=200):
    root=Path(root); wnids=root/"wnids.txt"
    if not wnids.is_file(): raise FileNotFoundError(f"Tiny ImageNet wnids.txt missing: {wnids}")
    classes=wnids.read_text(encoding="utf-8").splitlines()
    if len(classes)!=expected_classes or len(set(classes))!=len(classes): raise ValueError("unexpected or duplicate Tiny ImageNet class mapping")
    mapping={name:i for i,name in enumerate(classes)}; records=[]
    if split=="train":
        for name in classes:
            directory=root/"train"/name/"images"
            if not directory.is_dir(): raise FileNotFoundError(f"missing class image directory: {directory}")
            records.extend((str(p),mapping[name]) for p in sorted(directory.glob("*.JPEG")))
    elif split=="heldout":
        annotation=root/"val"/"val_annotations.txt"
        if not annotation.is_file(): raise FileNotFoundError(f"missing validation annotations: {annotation}")
        for line in annotation.read_text(encoding="utf-8").splitlines():
            fields=line.split("\t")
            if len(fields)<2 or fields[1] not in mapping: raise ValueError("invalid Tiny ImageNet annotation")
            path=root/"val"/"images"/fields[0]
            if not path.is_file(): raise FileNotFoundError(path)
            records.append((str(path),mapping[fields[1]]))
    else: raise ValueError("split must be train or heldout")
    if not records: raise ValueError(f"no images found for Tiny ImageNet {split}")
    return records,mapping

class TinyImageNetDataset(Dataset):
    """Tiny ImageNet image reader with explicit train/held-out split selection."""
    def __init__(self, root, split="train", expected_classes=200, image_size=64):
        self.records,self.class_to_idx=tiny_imagenet_index(root,split,expected_classes)
        self.targets=[int(y) for _,y in self.records]
        self.sample_ids=[Path(p).relative_to(Path(root)).as_posix() for p,_ in self.records]
        self.image_size=int(image_size)
        if self.image_size<1: raise ValueError("image_size must be positive")
    def __len__(self): return len(self.records)
    def __getitem__(self,index):
        path,label=self.records[index]
        with Image.open(path) as image:
            image=image.convert("RGB").resize((self.image_size,self.image_size),Image.Resampling.BILINEAR)
            x=torch.from_numpy(np.asarray(image,dtype=np.uint8).copy()).permute(2,0,1).float().div_(255.)
        return x,int(label)

def torchvision_cifar(name,root,train=True):
    """Build CIFAR datasets without downloading; held-out access is explicit."""
    if name not in ("cifar10","cifar100"): raise ValueError(f"unsupported CIFAR dataset: {name}")
    if not root: raise ValueError("data root is required; real data are never replaced by synthetic samples")
    try:
        from torchvision.datasets import CIFAR10,CIFAR100
    except Exception as e: raise RuntimeError(f"torchvision CIFAR loader unavailable: {e}") from e
    base=(CIFAR10 if name=="cifar10" else CIFAR100)(root=root,train=bool(train),download=False,transform=None)
    base.sample_ids=list(range(len(base)))
    return base
