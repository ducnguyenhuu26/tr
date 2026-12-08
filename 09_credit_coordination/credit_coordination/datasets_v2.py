"""Dataset metadata and reproducible balanced validation probe selection."""
from dataclasses import dataclass
import numpy as np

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
