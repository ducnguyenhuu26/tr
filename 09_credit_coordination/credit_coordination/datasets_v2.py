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


SPECS = {
    "cifar10": DatasetSpec("cifar10", 10, 3, 32, 20),
    "cifar100": DatasetSpec("cifar100", 100, 3, 32, 2),
    "tiny_imagenet": DatasetSpec("tiny_imagenet", 200, 3, 64, 1),
    "mnist": DatasetSpec("mnist", 10, 1, 28, 20),
}


def make_probe_bank(
    targets,
    sample_ids,
    spec: DatasetSpec,
    seed: int,
    batches: int = 4,
    per_class: int | None = None,
):
    """Pick disjoint balanced probes and fixed incorrect labels from validation IDs."""
    targets = np.asarray(targets, dtype=np.int64)
    sample_ids = np.asarray(sample_ids)
    if targets.ndim != 1 or len(targets) != len(sample_ids):
        raise ValueError("targets and IDs must be matching vectors")
    if len(set(sample_ids.tolist())) != len(sample_ids):
        raise ValueError("sample IDs must be unique")
    if np.any((targets < 0) | (targets >= spec.classes)):
        raise ValueError("target out of range")
    n = spec.per_class_probe if per_class is None else int(per_class)
    if n < 1 or batches < 1:
        raise ValueError("positive probe size and batch count required")
    rng = np.random.default_rng(seed)
    selected = []
    for cls in range(spec.classes):
        ix = np.flatnonzero(targets == cls)
        if len(ix) < n * batches:
            raise ValueError(f"class {cls} has {len(ix)} samples; need {n*batches}")
        selected.append(
            rng.choice(ix, size=n * batches, replace=False).reshape(batches, n)
        )
    result = []
    for batch in range(batches):
        ix = np.concatenate([v[batch] for v in selected])
        rng.shuffle(ix)
        labels = targets[ix]
        draw = rng.integers(0, spec.classes - 1, size=len(ix))
        wrong = draw + (draw >= labels)
        result.append(
            {
                "sample_ids": sample_ids[ix].tolist(),
                "labels": labels.tolist(),
                "negative_labels": wrong.tolist(),
            }
        )
    return result


def stratified_split(targets, seed, validation_fraction=0.1):
    targets = np.asarray(targets, dtype=np.int64)
    if not 0 < validation_fraction < 1:
        raise ValueError("validation fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    train = []
    val = []
    for cls in np.unique(targets):
        ix = np.flatnonzero(targets == cls)
        rng.shuffle(ix)
        if len(ix) < 2:
            raise ValueError(f"class {cls} needs at least two training samples")
        n = min(len(ix) - 1, max(1, int(len(ix) * validation_fraction)))
        val.extend(ix[:n].tolist())
        train.extend(ix[n:].tolist())
    return train, val


def tiny_imagenet_index(root, split="train", expected_classes=200):
    root = Path(root)
    wnids = root / "wnids.txt"
    if not wnids.is_file():
        raise FileNotFoundError(f"Tiny ImageNet wnids.txt missing: {wnids}")
    classes = wnids.read_text(encoding="utf-8").splitlines()
    if len(classes) != expected_classes or len(set(classes)) != len(classes):
        raise ValueError("unexpected or duplicate Tiny ImageNet class mapping")
    mapping = {name: i for i, name in enumerate(classes)}
    records = []
    if split == "train":
        for name in classes:
            directory = root / "train" / name / "images"
            if not directory.is_dir():
                raise FileNotFoundError(f"missing class image directory: {directory}")
            records.extend(
                (str(p), mapping[name]) for p in sorted(directory.glob("*.JPEG"))
            )
    elif split == "heldout":
        annotation = root / "val" / "val_annotations.txt"
        if not annotation.is_file():
            raise FileNotFoundError(f"missing validation annotations: {annotation}")
        for line in annotation.read_text(encoding="utf-8").splitlines():
            fields = line.split("\t")
            if len(fields) < 2 or fields[1] not in mapping:
                raise ValueError("invalid Tiny ImageNet annotation")
            path = root / "val" / "images" / fields[0]
            if not path.is_file():
                raise FileNotFoundError(path)
            records.append((str(path), mapping[fields[1]]))
    else:
        raise ValueError("split must be train or heldout")
    if not records:
        raise ValueError(f"no images found for Tiny ImageNet {split}")
    return records, mapping


class TinyImageNetDataset(Dataset):
    """Tiny ImageNet image reader with explicit train/held-out split selection."""

    def __init__(self, root, split="train", expected_classes=200, image_size=64):
        self.records, self.class_to_idx = tiny_imagenet_index(
            root, split, expected_classes
        )
        self.targets = [int(y) for _, y in self.records]
        self.sample_ids = [
            Path(p).relative_to(Path(root)).as_posix() for p, _ in self.records
        ]
        self.image_size = int(image_size)
        if self.image_size < 1:
            raise ValueError("image_size must be positive")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, label = self.records[index]
        with Image.open(path) as image:
            image = image.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
            x = (
                torch.from_numpy(np.asarray(image, dtype=np.uint8).copy())
                .permute(2, 0, 1)
                .float()
                .div_(255.0)
            )
        return x, int(label)


class DecodedCIFARDataset(Dataset):
    """Keep CIFAR pixels in uint8 tensor form and decode batches without PIL."""

    def __init__(self, base, mean=None, std=None):
        pixels = torch.as_tensor(np.asarray(base.data)).to(torch.uint8)
        if pixels.ndim != 4 or pixels.shape[-1] != 3:
            raise ValueError("CIFAR pixel data must have shape [N,H,W,3]")
        self.pixels = pixels.permute(0, 3, 1, 2).contiguous()
        self.targets = [int(value) for value in base.targets]
        self.sample_ids = list(getattr(base, "sample_ids", range(len(self.targets))))
        if len(self.targets) != len(self.pixels):
            raise ValueError("CIFAR labels and image tensor lengths differ")
        self.mean = (
            None
            if mean is None
            else torch.as_tensor(mean, dtype=torch.float32).view(3, 1, 1)
        )
        self.std = (
            None
            if std is None
            else torch.as_tensor(std, dtype=torch.float32).view(3, 1, 1)
        )
        if (self.mean is None) != (self.std is None):
            raise ValueError(
                "mean and std must either both be supplied or both omitted"
            )
        if self.std is not None and bool((self.std <= 0).any()):
            raise ValueError("normalization standard deviations must be positive")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = self.pixels[index].to(torch.float32).div_(255.0)
        if self.mean is not None:
            image = (image - self.mean) / self.std
        return image, self.targets[index]

    def __getitems__(self, indices):
        """Batched fetch used by DataLoader; identical values to ``__getitem__``."""
        images = self.pixels[torch.as_tensor(indices)].to(torch.float32).div_(255.0)
        if self.mean is not None:
            images = (images - self.mean) / self.std
        return [(x, self.targets[i]) for x, i in zip(images.unbind(0), indices)]


def cifar_preprocessing(name, *, deeperforward=False):
    """Return the frozen per-channel CIFAR normalization for each adapter."""
    if name not in ("cifar10", "cifar100"):
        raise ValueError(f"unsupported CIFAR preprocessing dataset: {name}")
    if deeperforward:
        return (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    return (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


class _ArrayBase:
    """Minimal ``data``/``targets`` holder accepted by ``DecodedCIFARDataset``."""

    def __init__(self, data, targets):
        self.data = data
        self.targets = [int(v) for v in targets]
        self.sample_ids = list(range(len(self.targets)))


MLP_DATASETS = {"cifar10": 10, "cifar100": 100, "fashion_mnist": 10}


def mlp_dataset(name, root, train=True):
    """Normalized 3x32x32 dataset for the residual MLP (spec v1.2).

    Fashion-MNIST is zero-padded to 32x32 and repeated over three channels, so
    every testbed uses the same fixed input dimension.
    """
    if name not in MLP_DATASETS:
        raise ValueError(f"the residual MLP supports {sorted(MLP_DATASETS)}")
    if name != "fashion_mnist":
        mean, std = cifar_preprocessing(name)
        return DecodedCIFARDataset(torchvision_cifar(name, root, train), mean, std)
    if not root:
        raise ValueError(
            "data root is required; real data are never replaced by synthetic samples"
        )
    from torchvision.datasets import FashionMNIST

    base = FashionMNIST(root=root, train=bool(train), download=False)
    pixels = np.pad(np.asarray(base.data), ((0, 0), (2, 2), (2, 2)))
    pixels = np.repeat(pixels[..., None], 3, axis=-1)
    return DecodedCIFARDataset(
        _ArrayBase(pixels, base.targets), (0.2860,) * 3, (0.3530,) * 3
    )


def torchvision_cifar(name, root, train=True):
    """Build CIFAR datasets without downloading; held-out access is explicit."""
    if name not in ("cifar10", "cifar100"):
        raise ValueError(f"unsupported CIFAR dataset: {name}")
    if not root:
        raise ValueError(
            "data root is required; real data are never replaced by synthetic samples"
        )
    try:
        from torchvision.datasets import CIFAR10, CIFAR100
    except Exception as e:
        raise RuntimeError(f"torchvision CIFAR loader unavailable: {e}") from e
    base = (CIFAR10 if name == "cifar10" else CIFAR100)(
        root=root, train=bool(train), download=False, transform=None
    )
    base.sample_ids = list(range(len(base)))
    return base
