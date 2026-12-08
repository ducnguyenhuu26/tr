"""Validate attached datasets and write class/split provenance; never downloads."""

from __future__ import annotations
import argparse, json
from collections import Counter
from pathlib import Path
from credit_coordination.datasets_v2 import tiny_imagenet_index, torchvision_cifar


def prepare(name, root, out):
    root = Path(root)
    if name in ("cifar10", "cifar100"):
        train = torchvision_cifar(name, root, train=True)
        heldout = torchvision_cifar(name, root, train=False)
        classes = 10 if name == "cifar10" else 100
        train_counts = Counter(map(int, train.targets))
        heldout_counts = Counter(map(int, heldout.targets))
        if set(train_counts) != set(range(classes)) or set(heldout_counts) != set(
            range(classes)
        ):
            raise ValueError("CIFAR dataset has incomplete class labels")
        record = {
            "dataset": name,
            "root": str(root.resolve()),
            "train_examples": len(train),
            "heldout_examples": len(heldout),
            "classes": classes,
            "train_class_counts": dict(sorted(train_counts.items())),
            "heldout_class_counts": dict(sorted(heldout_counts.items())),
            "downloaded": False,
        }
    elif name == "tiny_imagenet":
        train, mapping = tiny_imagenet_index(root, "train", 200)
        heldout, _ = tiny_imagenet_index(root, "heldout", 200)
        counts = Counter(y for _, y in train)
        record = {
            "dataset": name,
            "root": str(root.resolve()),
            "train_examples": len(train),
            "heldout_examples": len(heldout),
            "classes": len(mapping),
            "class_to_idx": mapping,
            "train_class_counts": dict(sorted(counts.items())),
            "downloaded": False,
        }
    else:
        raise ValueError(f"unsupported dataset {name}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(record, indent=2))
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset", choices=("cifar10", "cifar100", "tiny_imagenet"), required=True
    )
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.dataset, a.data_root, a.out), indent=2))


if __name__ == "__main__":
    main()
