from __future__ import annotations
import argparse, csv, hashlib, json, os, platform, random, time, traceback, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from itertools import product
from torch.utils.data import DataLoader, TensorDataset, Subset, Dataset
from .models import TheoryResidualMLP
from .objectives import (
    ALIGNED_METHODS,
    PLACED_METHODS,
    align_updates,
    local_kind_for,
    pair_loss,
    training_losses,
)
from .diagnostics import (
    aggregate_diagnostics,
    cross_rule_diagnostics,
    preconditioned_cue,
    residual_transport,
)
from .interventions import (
    evaluate_matched_steps,
    metric_interventions,
    gradients_for_task_and_local,
)
from .datasets_v2 import MLP_DATASETS, DecodedCIFARDataset, mlp_dataset
from .cnn_v2 import physical_block_count


def upstream_commit():
    try:
        import subprocess

        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        for p in (
            Path(__file__).resolve().parents[1] / "package_manifest.json",
            Path(__file__).resolve().parents[2] / "package_manifest.json",
        ):
            if p.exists():
                try:
                    return json.loads(p.read_text()).get("upstream_commit", "unknown")
                except Exception:
                    pass
        return "unknown"


def load_config(p):
    c = json.loads(Path(p).read_text())
    required = {
        "protocol",
        "dataset",
        "methods",
        "depths",
        "seeds",
        "epochs",
        "width",
        "batch_size",
        "lr",
    }
    missing = required - c.keys()
    if missing:
        raise ValueError(f"config missing keys: {sorted(missing)}")
    if c["protocol"] not in ("theory_aligned", "smoke"):
        raise ValueError(
            "only theory_aligned and explicit smoke protocols are implemented"
        )
    valid_methods = {
        "ranking_ffa",
        "threshold_ffa",
        "direct_ffa",
        *PLACED_METHODS,
        *ALIGNED_METHODS,
        "aggregate_bp",
        "ce_bp",
        "vanilla_ffa_native",
        "symba",
        "layer_collab",
        "lpredsim",
        "deeperforward",
        "sgr",
    }
    if not set(c["methods"]).issubset(valid_methods):
        raise ValueError(f"unknown methods: {sorted(set(c['methods'])-valid_methods)}")
    architecture_set = {
        "cnn3",
        "cnn6",
        "cnn9",
        "cnn12",
        "residual_cnn",
        "resnet18",
        "resnet56",
    }
    if c.get("architecture") is not None and c["architecture"] not in architecture_set:
        raise ValueError("unknown architecture adapter")
    if c.get("architectures") is not None and (
        not c["architectures"] or not set(c["architectures"]).issubset(architecture_set)
    ):
        raise ValueError("architectures contains an unknown/empty adapter list")
    if c["dataset"] not in {
        "synthetic",
        "cifar10",
        "cifar100",
        "fashion_mnist",
        "tiny_imagenet",
    }:
        raise ValueError(f"unknown dataset {c['dataset']}")
    has_architecture = bool(c.get("architecture") or c.get("architectures"))
    if c["dataset"] == "tiny_imagenet" and not has_architecture:
        raise ValueError("Tiny ImageNet requires the CNN architecture adapter")
    if c["dataset"] == "fashion_mnist" and has_architecture:
        raise ValueError("Fashion-MNIST is registered for the residual MLP only")
    native = {
        "ce_bp",
        "vanilla_ffa_native",
        "symba",
        "layer_collab",
        "lpredsim",
        "deeperforward",
    }
    if set(c["methods"]) & native and c["dataset"] != "cifar10":
        raise ValueError(
            "audited pinned native baselines currently support CIFAR-10 only"
        )
    return c


def config_hash(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]


def checkpoint_config_hash(obj):
    """Canonical scientific identity for a first-party checkpoint."""
    return config_hash(scientific_config(obj))


_EXECUTION_CONFIG_KEYS = {
    "device",
    "devices",
    "data_root",
    "out",
    "output_dir",
    "workers",
    "worker_count",
    "baseline_source_root",
    "deeperforward_source_root",
    "deeperforward_devices",
    "max_hours",
    "run_id",
    "execution_id",
    "experiment_config_id",
}


def scientific_config(config):
    """Strip execution locations and scheduling from scientific identity."""
    if isinstance(config, dict):
        return {
            key: scientific_config(value)
            for key, value in config.items()
            if key not in _EXECUTION_CONFIG_KEYS
        }
    if isinstance(config, (list, tuple)):
        return [scientific_config(value) for value in config]
    return config


def behavior_config(config):
    return {
        k: v
        for k, v in scientific_config(config).items()
        if k not in {"methods", "depths", "seeds"}
    }


def run_id(c, upstream="unknown", config=None):
    job = scientific_config(c)
    return config_hash(
        {
            "upstream_commit": upstream,
            "job": job,
            "experiment_config": behavior_config(config or {}),
        }
    )


CHECKPOINT_SECONDS = 60
BLOCK_LR_SCHEDULES = ("uniform", "increasing", "decreasing")


def block_lr_multipliers(schedule: str, depth: int) -> list[float]:
    """Per-block scalar LR multipliers with unit root-mean-square (budget-matched)."""
    if schedule == "uniform":
        eta = np.ones(depth)
    elif schedule == "increasing":
        eta = np.linspace(0.5, 1.5, depth)
    elif schedule == "decreasing":
        eta = np.linspace(1.5, 0.5, depth)
    else:
        raise ValueError(f"unknown block LR schedule {schedule}")
    return (eta / np.sqrt(np.mean(eta**2))).tolist()


def lookup_lr_table(c, method, depth, optimizer=None):
    """Pre-declared LR selected by the G1 grid: method@depth@optimizer > method@depth > method."""
    table = c.get("lr_table")
    if not table:
        return None
    keys = ([f"{method}@{depth}@{optimizer}"] if optimizer else []) + [
        f"{method}@{depth}",
        method,
    ]
    for key in keys:
        if key in table:
            if isinstance(table[key], str):
                raise ValueError(
                    f"lr_table[{key}] is the placeholder {table[key]!r}; "
                    "run the LR grid and scripts/select_lr.py --write first"
                )
            value = float(table[key])
            if value <= 0:
                raise ValueError(f"lr_table[{key}] must be positive")
            return value
    raise ValueError(f"lr_table has no entry for {keys[0]}")


def make_jobs(c):
    scalings = c.get("lr_scalings", ["fixed"])
    if any(v not in BLOCK_LR_SCHEDULES for v in c.get("block_lr_schedules", [])):
        raise ValueError(f"block_lr_schedules accepts {sorted(BLOCK_LR_SCHEDULES)}")
    if any(v not in ("SGD", "Adam") for v in c.get("optimizers", [])):
        raise ValueError("optimizers accepts SGD and Adam")
    if any(v not in ("fixed", "depth_scaled") for v in scalings):
        raise ValueError("lr_scalings accepts fixed and depth_scaled")
    jobs = []
    architectures = c.get("architectures", [c.get("architecture")])
    width_multipliers = c.get("width_multipliers", [c.get("width_multiplier", 1.0)])
    horizons = c.get("horizons", [c.get("horizon", 1)])
    spectral_rhos = c.get("spectral_rhos", [c.get("spectral_rho", 0.0)])
    lr_grid = [float(v) for v in c.get("lr_grid", [c["lr"]])]
    if not lr_grid or any(v <= 0 for v in lr_grid):
        raise ValueError("lr_grid must contain positive learning rates")
    for scale, base_lr in product(scalings, lr_grid):
        for m in c["methods"]:
            for d in c["depths"]:
                for s in c["seeds"]:
                    for (
                        architecture,
                        width_multiplier,
                        horizon,
                        rho,
                        schedule,
                        optimizer_name,
                    ) in product(
                        architectures,
                        width_multipliers,
                        horizons,
                        spectral_rhos,
                        c.get("block_lr_schedules", ["uniform"]),
                        c.get("optimizers", ["SGD"]),
                    ):
                        job = dict(
                            protocol=c["protocol"],
                            dataset=c["dataset"],
                            method=m,
                            depth=int(d),
                            seed=int(s),
                            epochs=int(c["epochs"]),
                            width=int(c["width"]),
                            batch_size=int(c["batch_size"]),
                            base_lr=base_lr,
                            threshold=float(c.get("threshold", 2.0)),
                            optimizer="SGD",
                            goodness="sum squared activation",
                            objective="mean-layer aggregate ranking",
                            lr_scaling=scale,
                            data_split=c.get(
                                "data_split", "official-train stratified 90/10"
                            ),
                        )
                        table_lr = lookup_lr_table(
                            c, m, int(d), optimizer_name if "optimizers" in c else None
                        )
                        if table_lr is not None:
                            if len(lr_grid) > 1:
                                raise ValueError("use either lr_grid or lr_table")
                            job["base_lr"] = table_lr
                            job["lr_source"] = "lr_table"
                        if not architecture:
                            # Frozen spec v1 (docs/FORMULATION.md): optional
                            # optimizer and per-block scalar LR schedule axes.
                            # Keys are added only when declared so that earlier
                            # run identities are unchanged.
                            if "block_lr_schedules" in c:
                                job["block_lr_schedule"] = schedule
                            if "optimizers" in c:
                                job["optimizer"] = optimizer_name
                        if architecture:
                            physical_depth = physical_block_count(
                                architecture, int(c.get("residual_blocks", 6))
                            )
                            job.update(
                                depth=physical_depth,
                                architecture=architecture,
                                width_multiplier=float(width_multiplier),
                                horizon=int(horizon),
                                spectral_rho=float(rho),
                                optimizer=c.get("optimizer", "SGD"),
                                objective="CNN per-block objective-matched ranking adaptation",
                            )
                        jobs.append(job)
    return jobs


def plan_jobs(config_path, out, only_runs=None):
    c = load_config(config_path)
    jobs = make_jobs(c)
    commit = upstream_commit()
    for j in jobs:
        j["run_id"] = run_id(j, commit, c)
    if only_runs:
        jobs = [j for j in jobs if j["run_id"] in set(only_runs.split(","))]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(
        json.dumps(
            {
                "config": c,
                "runs": jobs,
                "unresolved_adapters": [
                    "native upstream FFA mid-epoch resume hooks",
                    "SGR/native CNN/ResNet statistical comparability outside its declared recipe",
                    "GPU/CIFAR/Tiny ImageNet execution and multi-GPU runtime verification",
                ],
                "note": "Run identities include architecture, width, horizon, spectral rho, optimizer, split, seeds and training budget; original MLP job identity remains unchanged when no architecture axis is configured.",
            },
            indent=2,
        )
    )
    print(f"Planned {len(jobs)} runs")
    for j in jobs:
        print(
            f"{j['run_id']} {j['dataset']} {j['method']} L={j['depth']} seed={j['seed']} epochs={j['epochs']}"
        )
    return jobs


def environment():
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": None,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_commit": None,
    }
    try:
        import torchvision

        info["torchvision"] = torchvision.__version__
    except Exception as e:
        info["torchvision_error"] = repr(e)
    try:
        import subprocess

        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        pass
    return info


def rng_state(loader_gen, diagnostic_gen=None):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader": loader_gen.get_state(),
        "diagnostic": (
            diagnostic_gen.get_state() if diagnostic_gen is not None else None
        ),
    }


def restore_rng(s, loader_gen, diagnostic_gen=None):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    loader_gen.set_state(s["loader"])
    if s["cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "checkpoint contains CUDA RNG state but CUDA is unavailable"
            )
        if len(s["cuda"]) != torch.cuda.device_count():
            raise RuntimeError(
                "checkpoint CUDA device count differs from current runtime"
            )
        torch.cuda.set_rng_state_all(s["cuda"])
    elif torch.cuda.is_available():
        raise RuntimeError(
            "checkpoint has no CUDA RNG state; refusing a non-reproducible CUDA resume"
        )
    if diagnostic_gen is not None and s.get("diagnostic") is not None:
        diagnostic_gen.set_state(s["diagnostic"])


def initialize_cuda_device(device):
    device = torch.device(device)
    if device.type != "cuda":
        return device
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.cuda.init()
    index = torch.cuda.current_device() if device.index is None else int(device.index)
    torch.cuda.set_device(index)
    torch.cuda.reset_peak_memory_stats(index)
    # Ampere GPUs run convolutions in TF32 by default; diagnostics need float32.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda", index)


def atomic_save(payload, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def atomic_csv(path, rows, key_fields):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    unique = {}
    for row in rows:
        unique[tuple(row.get(k) for k in key_fields)] = row
    ordered = sorted(
        unique.values(), key=lambda r: tuple(str(r.get(k, "")) for k in key_fields)
    )
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ordered[0]))
        writer.writeheader()
        writer.writerows(ordered)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def uniform_wrong_labels(
    labels: torch.Tensor, num_classes: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Sample uniformly from the num_classes-1 incorrect labels for each target."""
    if num_classes < 2 or torch.any((labels < 0) | (labels >= num_classes)):
        raise ValueError("labels outside declared class range")
    draw = torch.randint(
        num_classes - 1, labels.shape, device=labels.device, generator=generator
    )
    return draw + (draw >= labels).to(draw.dtype)


class IndexedTensorDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.targets = y.tolist()
        self.sample_ids = list(range(len(y)))

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.x[i], self.targets[i]


def stratified_diagnostic_indices(
    dataset, per_class: int, seed: int, num_classes: int = 10
):
    targets = np.asarray(dataset.targets)
    ids = []
    indices = []
    rng = np.random.default_rng(seed)
    for cls in range(num_classes):
        candidates = np.flatnonzero(targets == cls)
        if len(candidates) < per_class:
            raise ValueError(
                f"validation split has {len(candidates)} examples for class {cls}; need {per_class}"
            )
        chosen = rng.choice(candidates, size=per_class, replace=False).tolist()
        indices.extend(chosen)
    rng.shuffle(indices)
    ids = [int(dataset.sample_ids[i]) for i in indices]
    return indices, ids


def stratified_diagnostic_bank(
    dataset, per_class: int, batches: int, seed: int, num_classes: int = 10
):
    """Select disjoint, fixed, balanced diagnostic batches from validation data."""
    if per_class < 1 or batches < 1:
        raise ValueError("diagnostic probe size and batch count must be positive")
    targets = np.asarray(dataset.targets)
    rng = np.random.default_rng(seed)
    by_class = []
    for class_id in range(num_classes):
        candidates = np.flatnonzero(targets == class_id)
        needed = per_class * batches
        if len(candidates) < needed:
            raise ValueError(
                f"validation class {class_id} has {len(candidates)} examples; "
                f"{needed} required for {batches} fixed probes"
            )
        chosen = rng.choice(candidates, size=needed, replace=False).reshape(
            batches, per_class
        )
        by_class.append(chosen)
    bank = []
    for probe_id in range(batches):
        indices = np.concatenate([values[probe_id] for values in by_class]).tolist()
        rng.shuffle(indices)
        sample_ids = [int(dataset.sample_ids[index]) for index in indices]
        labels = [int(targets[index]) for index in indices]
        bank.append({"indices": indices, "sample_ids": sample_ids, "labels": labels})
    return bank


@torch.no_grad()
def calibrate_initial_goodness(model, x, labels, target_mean: float, scope="blocks"):
    """Scale the fixed stem to a declared mean goodness target before epoch zero.

    ``scope="blocks"`` targets the mean over all blocks. ``scope="input"`` targets the
    state entering block 1. Networks without inverse-depth scaling need the latter:
    their branches alone can exceed any fixed target over all blocks.
    """
    if scope not in ("blocks", "input"):
        raise ValueError(f"unknown goodness calibration scope: {scope}")

    def states():
        if scope == "input":
            return [model.stem(x.flatten(1)) + model.label(labels)]
        return model.forward_chain(x, labels)

    if target_mean <= 0:
        raise ValueError("initial goodness target must be positive")
    factors = []
    before = None
    for _ in range(32):
        acts = states()
        mean = float(torch.stack([model.goodness(h).mean() for h in acts]).mean())
        if before is None:
            before = mean
        if not np.isfinite(mean) or mean <= 0:
            raise RuntimeError(f"initial goodness is not calibratable: {mean}")
        if abs(mean - target_mean) <= max(1e-8, 1e-6 * target_mean):
            break
        factor = float(np.sqrt(target_mean / mean))
        factors.append(factor)
        # Keep normalized label embeddings fixed; calibrate only the data stem.
        model.stem.weight.mul_(factor)
        model.stem.bias.mul_(factor)
    acts = states()
    after = float(torch.stack([model.goodness(h).mean() for h in acts]).mean())
    norms = torch.linalg.vector_norm(model.label.weight.detach(), dim=1).cpu().tolist()
    if abs(after - target_mean) > max(1e-5, 1e-4 * target_mean):
        raise RuntimeError(
            f"initial goodness calibration failed: target={target_mean}, observed={after}"
        )
    return {
        "target_mean_goodness": float(target_mean),
        "mean_goodness_before": before,
        "mean_goodness_after": after,
        "input_scale_factors": factors,
        "label_embedding_norms": norms,
    }


def dataset(config, seed):
    if config["dataset"] == "synthetic":
        if config["protocol"] != "smoke":
            raise ValueError(
                "synthetic data is allowed only for explicit smoke protocol"
            )
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(config.get("smoke_examples", 128), 3, 32, 32, generator=g)
        y = torch.arange(len(x)) % 10
        ds = IndexedTensorDataset(x, y)
        ids = np.arange(len(y))
        rng = np.random.default_rng(seed)
        tr = []
        va = []
        for cls in range(10):
            ix = ids[y.numpy() == cls]
            rng.shuffle(ix)
            n = max(1, min(len(ix) - 1, int(0.2 * len(ix)))) if len(ix) > 1 else len(ix)
            va.extend(ix[:n])
            tr.extend(ix[n:])
        return SubsetWithMetadata(ds, tr), SubsetWithMetadata(ds, va)
    if config["dataset"] not in MLP_DATASETS:
        raise ValueError(f"the residual MLP supports {sorted(MLP_DATASETS)}")
    root = config.get("data_root")
    if not root:
        raise ValueError(
            "set --data-root to a local dataset directory; downloads are disabled"
        )
    decoded = mlp_dataset(config["dataset"], root, train=True)
    # Deterministic class-stratified validation split, without touching official test data.
    rng = np.random.default_rng(seed)
    labels = np.asarray(decoded.targets)
    tr = []
    va = []
    for cls in range(MLP_DATASETS[config["dataset"]]):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        n = max(1, int(0.1 * len(idx)))
        va.extend(idx[:n])
        tr.extend(idx[n:])
    return SubsetWithMetadata(decoded, tr), SubsetWithMetadata(decoded, va)


class SubsetWithMetadata(Subset):
    def __init__(self, dataset, indices):
        super().__init__(dataset, indices)
        self.targets = [dataset.targets[i] for i in indices]
        self.sample_ids = [dataset.sample_ids[i] for i in indices]


class _IndexDataset(Dataset):
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return index

    def __getitems__(self, indices):
        return torch.as_tensor(indices)


def _identity(batch):
    return batch


class DeviceLoader:
    """Batches of a fixed dataset kept on the training device.

    A DataLoader over indices supplies the order, so shuffling consumes the same
    generator states as a DataLoader over the images themselves.
    """

    def __init__(self, subset, batch_size, device, shuffle=False, generator=None):
        base, rows = subset.dataset, torch.as_tensor(subset.indices)
        self.scale = isinstance(base, DecodedCIFARDataset)
        images = base.pixels if self.scale else base.x
        self.images = images[rows].to(device)
        self.labels = torch.as_tensor(subset.targets, dtype=torch.long).to(device)
        self.mean = self.std = None
        if self.scale and base.mean is not None:
            self.mean, self.std = base.mean.to(device), base.std.to(device)
        self.index = DataLoader(
            _IndexDataset(len(rows)),
            batch_size=batch_size,
            shuffle=shuffle,
            generator=generator,
            collate_fn=_identity,
        )

    def __iter__(self):
        for rows in self.index:
            rows = rows.to(self.images.device)
            x = self.images[rows]
            if self.scale:
                x = x.to(torch.float32).div_(255.0)
                if self.mean is not None:
                    x = (x - self.mean) / self.std
            yield x, self.labels[rows]


def evaluate_validation(model, loader, negative_labels, device):
    """Full validation accuracy and paired task loss using fixed uniform wrong labels."""
    model.eval()
    n = 0
    offset = 0
    correct = torch.zeros((), device=device, dtype=torch.int64)
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            neg = negative_labels[offset : offset + len(y)].to(device)
            offset += len(y)
            pred = model.candidate_scores(x).argmax(1)
            correct.add_((pred == y).sum())
            margins, _, _ = model.margins(x, y, neg)
            task = pair_loss(torch.stack(margins).mean(0))
            loss_sum.add_(task.detach().to(torch.float64) * len(y))
            n += len(y)
    accuracy_value = float(correct.cpu()) if n else float("nan")
    loss_value = float(loss_sum.cpu()) if n else float("nan")
    return (
        accuracy_value / n if n else float("nan"),
        loss_value / n if n else float("nan"),
        n,
    )


def execute_job(job, base_config, data_root, out, device, max_hours=None, resume=False):
    if job["method"] == "sgr":
        from .sgr_runner import run as run_sgr

        rid = job["run_id"]
        rd = Path(out) / "runs" / rid
        sgr_cfg = {
            **base_config,
            "run_id": rid,
            "data_root": data_root,
            "seed": job["seed"],
            "architecture": job.get("architecture", "cnn3"),
            "epochs": job["epochs"],
            "batch_size": job["batch_size"],
            "lr": job["base_lr"],
            "width_multiplier": job.get(
                "width_multiplier", base_config.get("width_multiplier", 1.0)
            ),
        }
        began = time.monotonic()
        result = run_sgr(sgr_cfg, rd, device, resume, max_hours=max_hours)
        return {
            "run_id": rid,
            "status": result["status"],
            "error": None,
            "runtime_sec": time.monotonic() - began,
            "step": result["completed_epochs"],
            "completed_epochs": result["completed_epochs"],
            "checkpoint": str(rd / "checkpoint.pt"),
            "config_hash": result.get("config_hash"),
            "peak_cuda_bytes": result.get("peak_cuda_bytes"),
            "parameters": result.get("parameter_count"),
            "architecture": result.get("architecture"),
            "official_test_evaluated": False,
        }
    native_methods = {
        "ce_bp",
        "vanilla_ffa_native",
        "symba",
        "layer_collab",
        "lpredsim",
        "deeperforward",
    }
    if job["method"] in native_methods:
        deeper = job["method"] == "deeperforward"
        source = base_config.get(
            "deeperforward_source_root" if deeper else "baseline_source_root"
        )
        if not source:
            raise ValueError(
                "set baseline_source_root to the verified pinned upstream checkout"
            )
        rid = job["run_id"]
        rd = Path(out) / "runs" / rid
        rd.mkdir(parents=True, exist_ok=True)
        deeper_checkpoint_exists = (rd / "deeperforward_checkpoint.pt").is_file()
        native_checkpoint_exists = (rd / "native_checkpoint.pt").is_file()
        if resume and not deeper and native_checkpoint_exists:
            raise ValueError(
                "pinned native FFA baseline entry points lack epoch-resume hooks; create a new run identity or explicitly restart this incomplete run"
            )
        cmd = [
            sys.executable,
            "-m",
            "credit_coordination.external_baselines",
            "--baseline",
            job["method"],
            "--source-root",
            str(source),
            "--data-root",
            str(data_root or base_config.get("data_root", "")),
            "--out",
            str(rd),
            "--device",
            str(device),
            "--epochs",
            str(job["epochs"]),
            "--batch-size",
            str(job["batch_size"]),
            "--seed",
            str(job["seed"]),
            "--arch",
            (
                base_config.get("deeperforward_arch", "resnet")
                if deeper
                else job.get("architecture", base_config.get("native_arch", "cnn3"))
            ),
        ]
        if deeper and max_hours is not None:
            cmd += ["--max-hours", str(max_hours)]
        if deeper and resume and deeper_checkpoint_exists:
            cmd += ["--resume"]
        if deeper and base_config.get("deeperforward_devices"):
            cmd += ["--devices", ",".join(base_config["deeperforward_devices"])]
        began = time.monotonic()
        with (rd / "worker.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                cmd,
                cwd=Path(__file__).resolve().parents[1],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        filename = "deeperforward_result.json" if deeper else "native_result.json"
        result = json.loads((rd / filename).read_text())
        checkpoint_file = result["checkpoint"]
        return {
            "run_id": rid,
            "status": result["status"],
            "error": None,
            "runtime_sec": time.monotonic() - began,
            "step": result.get("epochs", result.get("epochs_completed")),
            "completed_epochs": result.get("epochs", result.get("epochs_completed")),
            "checkpoint": str(rd / checkpoint_file),
            "config_hash": result.get("config_hash"),
            "source_commit": result.get("reference_commit"),
            "peak_cuda_bytes": result.get("peak_cuda_bytes"),
            "parameters": result.get("parameters", result.get("parameter_count")),
            "architecture": result.get("arch", result.get("architecture")),
            "official_test_evaluated": False,
            "validation_accuracy": result.get("validation_accuracy_final"),
        }
    if job.get("architecture"):
        from .cnn_runner import run as run_cnn

        rid = job["run_id"]
        rd = Path(out) / "runs" / rid
        cnn_cfg = {
            **base_config,
            "run_id": rid,
            "data_root": data_root,
            "seed": job["seed"],
            "architecture": job["architecture"],
            "method": job["method"],
            "epochs": job["epochs"],
            "batch_size": job["batch_size"],
            "lr": job["base_lr"]
            * (job["depth"] if job["lr_scaling"] == "depth_scaled" else 1.0),
            "width_multiplier": float(
                job.get("width_multiplier", base_config.get("width_multiplier", 1.0))
            ),
            "horizon": int(job.get("horizon", base_config.get("horizon", 1))),
            "spectral_rho": float(
                job.get("spectral_rho", base_config.get("spectral_rho", 0.0))
            ),
        }
        began = time.monotonic()
        result = run_cnn(cnn_cfg, rd, device=device, resume=resume, max_hours=max_hours)
        return {
            "run_id": rid,
            "status": result["status"],
            "error": result.get("error"),
            "runtime_sec": time.monotonic() - began,
            "step": result.get("completed_epochs"),
            "completed_epochs": result.get("completed_epochs"),
            "checkpoint": str(rd / "checkpoint.pt"),
            "config_hash": result.get("config_hash"),
            "peak_cuda_bytes": result.get("peak_cuda_bytes"),
            "parameters": result.get("parameters"),
            "architecture": result.get("architecture"),
            "official_test_evaluated": False,
        }
    cfg = {**base_config, "data_root": data_root}
    rid = job["run_id"]
    rd = Path(out) / "runs" / rid
    rd.mkdir(parents=True, exist_ok=True)
    ds = dataset(cfg, job["seed"])
    train_ds, val_ds = ds
    num_classes = MLP_DATASETS.get(cfg["dataset"], 10)
    diag_per_class = int(cfg.get("diagnostic_per_class", 2))
    diagnostic_probe_batches = int(
        cfg.get(
            "diagnostic_probe_batches",
            1 if cfg.get("protocol") == "smoke" else 4,
        )
    )
    diagnostic_bank = stratified_diagnostic_bank(
        val_ds,
        diag_per_class,
        diagnostic_probe_batches,
        job["seed"] + 101,
        num_classes,
    )
    diag_indices = diagnostic_bank[0]["indices"]
    diag_ids = diagnostic_bank[0]["sample_ids"]
    diag_ds = Subset(val_ds, diag_indices)
    diag_dl = DataLoader(
        diag_ds, batch_size=len(diag_indices), shuffle=False, num_workers=0
    )
    gen = torch.Generator().manual_seed(job["seed"] + 313)
    device = initialize_cuda_device(device)
    train_dl = DeviceLoader(
        train_ds, job["batch_size"], device, shuffle=True, generator=gen
    )
    val_dl = DeviceLoader(val_ds, 512, device)
    torch.manual_seed(job["seed"])
    model = TheoryResidualMLP(
        job["depth"],
        job["width"],
        classes=num_classes,
        norm_placement=cfg.get("norm_placement", "post_linear"),
        label_embedding_norm=float(cfg.get("label_embedding_norm", 1.0)),
        residual_exponent=float(cfg.get("residual_exponent", 1.0)),
    ).to(device)
    dx, dy = next(iter(diag_dl))
    dx = dx.to(device)
    dy = dy.to(device)
    calibration_per_class = int(cfg.get("calibration_per_class", 1))
    calibration_indices, calibration_ids = stratified_diagnostic_indices(
        train_ds, calibration_per_class, job["seed"] + 211, num_classes
    )
    calibration_dl = DataLoader(
        Subset(train_ds, calibration_indices),
        batch_size=len(calibration_indices),
        shuffle=False,
        num_workers=0,
    )
    cx, cy = next(iter(calibration_dl))
    cx = cx.to(device)
    cy = cy.to(device)
    calibration = calibrate_initial_goodness(
        model,
        cx,
        cy,
        float(cfg.get("initial_goodness_target", job["width"])),
        cfg.get("goodness_calibration_scope", "blocks"),
    )
    diagnostic_generator = torch.Generator().manual_seed(job["seed"] + 919)
    dneg = uniform_wrong_labels(
        dy.detach().cpu(), num_classes, diagnostic_generator
    ).to(device)
    diagnostic_probe_bank = [
        {
            "probe_id": probe_id,
            "sample_ids": probe["sample_ids"],
            "labels": probe["labels"],
            "negative_labels": (
                probe_negative.tolist()
                if probe_id == 0
                else uniform_wrong_labels(
                    torch.tensor(probe["labels"], dtype=torch.long),
                    num_classes,
                    diagnostic_generator,
                ).tolist()
            ),
        }
        for probe_id, probe in enumerate(diagnostic_bank)
        for probe_negative in ([dneg.detach().cpu()] if probe_id == 0 else [None])
    ]
    validation_generator = torch.Generator().manual_seed(job["seed"] + 1217)
    validation_negatives = uniform_wrong_labels(
        torch.as_tensor(val_ds.targets, dtype=torch.long),
        num_classes,
        validation_generator,
    )
    with torch.no_grad():
        calibration_negatives = uniform_wrong_labels(
            cy.detach().cpu(),
            num_classes,
            torch.Generator().manual_seed(job["seed"] + 221),
        ).to(device)
        _, dhp, dhn = model.margins(cx, cy, calibration_negatives)
        threshold = float(
            torch.stack(
                [
                    torch.cat([model.goodness(a), model.goodness(b)])
                    for a, b in zip(dhp, dhn)
                ]
            ).mean()
        )
    cross_rule_threshold = threshold  # calibrated for every method, before override
    if job["method"] != "threshold_ffa":
        threshold = float(cfg.get("threshold", threshold))
    lr = float(job["base_lr"]) * (
        job["depth"] if job["lr_scaling"] == "depth_scaled" else 1.0
    )
    exp_cfg = behavior_config(cfg)
    exp_id = config_hash(
        {
            "experiment_config": exp_cfg,
            "job": {k: v for k, v in job.items() if k not in {"run_id", "seed"}},
        }
    )
    resolved = {
        **job,
        "lr": lr,
        "base_lr": float(job["base_lr"]),
        "calibrated_threshold": threshold,
        "cross_rule_threshold": cross_rule_threshold,
        "classes": num_classes,
        "threshold_calibration_policy": (
            "validation_fit_mean_goodness"
            if job["method"] == "threshold_ffa"
            else "fixed_requested"
        ),
        "goodness_calibration": calibration,
        "norm_placement": model.norm_placement,
        "label_embedding_norm_target": model.label_embedding_norm,
        "initial_goodness_target": float(
            cfg.get("initial_goodness_target", job["width"])
        ),
        "experiment_config": cfg,
        "experiment_config_id": exp_id,
        "calibration_sample_ids": calibration_ids,
        "calibration_labels": cy.detach().cpu().tolist(),
        "data_root": str(data_root) if data_root else None,
        "device": str(device),
        "schema_version": 3,
        "block_definition": "each residual Linear weight; fixed stem and label embedding excluded",
        "diagnostic_mode": "eval",
        "diagnostic_split": "fixed class-stratified validation batch",
        "diagnostic_sample_ids": diag_ids,
        "diagnostic_negative_labels": dneg.detach().cpu().tolist(),
        "diagnostic_probe_bank": diagnostic_probe_bank,
        "train_split_sha256": hashlib.sha256(
            json.dumps(train_ds.sample_ids, sort_keys=True).encode()
        ).hexdigest(),
        "validation_split_sha256": hashlib.sha256(
            json.dumps(val_ds.sample_ids, sort_keys=True).encode()
        ).hexdigest(),
        "official_test_evaluation": "disabled for smoke, pilot and tuning",
        "transport_assumptions": "fixed-width residual chain; primary GELU(LayerNorm(Wx)); positive stabilizer",
    }
    (rd / "config_resolved.json").write_text(json.dumps(resolved, indent=2))
    (rd / "diagnostic_samples.json").write_text(
        json.dumps(
            {
                "sample_ids": diag_ids,
                "positive_labels": dy.detach().cpu().tolist(),
                "negative_labels": dneg.detach().cpu().tolist(),
                "classes_covered": sorted(set(dy.detach().cpu().tolist())),
                "probe_bank": diagnostic_probe_bank,
            },
            indent=2,
        )
    )
    (rd / "calibration_samples.json").write_text(
        json.dumps(
            {
                "sample_ids": calibration_ids,
                "labels": cy.detach().cpu().tolist(),
                "split": "training",
            },
            indent=2,
        )
    )
    (rd / "environment.json").write_text(json.dumps(environment(), indent=2))
    eta = block_lr_multipliers(job.get("block_lr_schedule", "uniform"), job["depth"])
    groups = [
        {"params": list(block.parameters()), "lr": lr * multiplier}
        for block, multiplier in zip(model.blocks, eta)
    ]
    if len(set(eta)) == 1:  # one group lets the optimizer update all blocks at once
        groups = [{"params": [p for g in groups for p in g["params"]], "lr": lr}]
    if job.get("optimizer", "SGD") == "Adam":
        optim = torch.optim.Adam(groups, lr=lr)
    else:
        optim = torch.optim.SGD(groups, lr=lr)
    start = 1
    step = 0
    ckpt = rd / "checkpoint.pt"
    cfg_hash = checkpoint_config_hash(resolved)
    train_rows = []
    credit_rows = []
    layer_rows = []
    step_rows = []
    intervention_rows = []
    rule_rows = []
    transport_rows = []
    for name, target in (
        ("training.csv", "training"),
        ("credit.csv", "credit"),
        ("layer.csv", "layer"),
        ("steps.csv", "steps"),
        ("interventions.csv", "interventions"),
        ("rules.csv", "rules"),
        ("transport.csv", "transport"),
    ):
        existing = rd / name
        if resume and existing.exists():
            with existing.open(newline="", encoding="utf-8") as f:
                old = list(csv.DictReader(f))
            if target == "training":
                train_rows = old
            elif target == "credit":
                credit_rows = old
            elif target == "layer":
                layer_rows = old
            elif target == "steps":
                step_rows = old
            elif target == "rules":
                rule_rows = old
            elif target == "transport":
                transport_rows = old
            else:
                intervention_rows = old
    if resume and ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state["config_hash"] != cfg_hash:
            raise ValueError("checkpoint resolved-config hash mismatch")
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        start = max(1, int(state["epoch"]) + 1)
        step = int(state["step"])
        restore_rng(state["rng"], gen, diagnostic_generator)
    start_time = time.monotonic()
    status = "ok"
    err = None
    try:
        validation_every = int(cfg.get("validation_every", 5))
        diagnostic_every = int(cfg.get("diagnostic_every", 20))
        if validation_every < 1 or diagnostic_every < 1:
            raise ValueError("validation_every and diagnostic_every must be positive")
        validation_epochs = set(
            int(epoch)
            for epoch in cfg.get(
                "validation_epochs",
                {0, 1, 5, 10, *range(0, job["epochs"] + 1, validation_every)},
            )
        )
        validation_epochs.add(job["epochs"])
        diagnostic_epochs = set(
            int(epoch)
            for epoch in cfg.get(
                "diagnostic_epochs",
                {0, 1, 5, 10, 20, *range(0, job["epochs"] + 1, diagnostic_every)},
            )
        )
        diagnostic_epochs.add(job["epochs"])

        last_saved = time.monotonic()
        budget_spent = False

        def out_of_time():
            return (
                max_hours is not None
                and (max_hours * 3600 - (time.monotonic() - start_time)) < 120
            )

        def record_epoch(epoch, train_loss):
            nonlocal train_rows, credit_rows, layer_rows, step_rows, intervention_rows
            nonlocal rule_rows, transport_rows, last_saved
            if epoch in validation_epochs:
                val_acc, val_loss, val_n = evaluate_validation(
                    model, val_dl, validation_negatives, device
                )
            else:
                val_acc, val_loss, val_n = None, None, 0
            row = {
                "run_id": rid,
                "epoch": epoch,
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "validation_pair_loss": val_loss,
                "candidate_cross_entropy": None,
                "val_acc": val_acc,
                "test_acc_if_final": None,
                "lr": lr,
                "elapsed_sec": time.monotonic() - start_time,
                "validation_examples": val_n,
                "official_test_evaluated": False,
            }
            train_rows = [
                r
                for r in train_rows
                if not (r.get("run_id") == rid and int(r["epoch"]) == epoch)
            ] + [row]
            if epoch in diagnostic_epochs:
                kind = local_kind_for(job["method"])
                gkind = (
                    "actual_bp" if job["method"] == "aggregate_bp" else "actual_local"
                )
                diag = aggregate_diagnostics(
                    model,
                    dx,
                    dy,
                    dneg,
                    local_kind=kind,
                    threshold=threshold,
                    gradient_kind=gkind,
                    goodness_pairs=int(cfg.get("goodness_gram_pairs", 2)),
                )
                tolerance = float(cfg.get("diagnostic_balance_tolerance", 1e-7))
                if (
                    not np.isfinite(diag.balance_error_scaled)
                    or diag.balance_error_scaled > tolerance
                ):
                    raise RuntimeError(
                        f"diagnostic balance tolerance failed: observed={diag.balance_error_scaled}, tolerance={tolerance}"
                    )
                precond = {}
                if job.get("optimizer", "SGD") == "Adam" and gkind == "actual_local":
                    _, precond_params, precond_g, precond_b, _ = (
                        gradients_for_task_and_local(
                            model, dx, dy, dneg, local_kind=kind, threshold=threshold
                        )
                    )
                    precond = preconditioned_cue(
                        precond_params, precond_g, precond_b, optim
                    )
                strict_counterfactual = None
                if gkind == "actual_bp":
                    strict_counterfactual = aggregate_diagnostics(
                        model,
                        dx,
                        dy,
                        dneg,
                        local_kind=kind,
                        threshold=threshold,
                        gradient_kind="actual_local",
                        goodness_pairs=0,
                    )
                meta = {
                    "run_id": rid,
                    "epoch": epoch,
                    "probe_id": 0,
                    "step": step,
                    "diag_batch_id": "fixed_stratified_val",
                    "objective": "mean-layer paired ranking",
                    "gradient_kind": (
                        "actual_bp" if gkind == "actual_bp" else "raw local"
                    ),
                    "D": diag.D,
                    "O": diag.O,
                    "CUE": diag.CUE,
                    **diag.coordination_fields(),
                    **precond,
                    "actual_bp_CUE": diag.CUE if gkind == "actual_bp" else None,
                    "strict_counterfactual_CUE": (
                        strict_counterfactual.CUE if strict_counterfactual else None
                    ),
                    "strict_counterfactual_ELC": (
                        strict_counterfactual.ELC if strict_counterfactual else None
                    ),
                    "D_per_layer": diag.D / job["depth"],
                    "O_per_layer": diag.O / job["depth"],
                    "B": diag.B,
                    "Q": diag.Q,
                    "V": diag.V,
                    "X": diag.X,
                    "B_over_O": (
                        diag.B / diag.O if diag.O is not None and diag.O > 0 else None
                    ),
                    "Q_over_O": (
                        diag.Q / diag.O if diag.O is not None and diag.O > 0 else None
                    ),
                    "V_over_O": (
                        diag.V / diag.O if diag.O is not None and diag.O > 0 else None
                    ),
                    "X_over_O": (
                        diag.X / diag.O if diag.O is not None and diag.O > 0 else None
                    ),
                    "ELC": diag.ELC,
                    "ELC_per_layer": diag.ELC_per_layer,
                    "ELC_valid": diag.ELC_valid,
                    "ELC_invalid_reason": diag.ELC_invalid_reason,
                    "zero_error_layers": diag.zero_error_layers,
                    "balance_error_abs": diag.balance_error_abs,
                    "balance_error_scaled": diag.balance_error_scaled,
                    "terminal_residual": diag.terminal_residual,
                    "valid": diag.valid,
                    "invalid_reason": diag.invalid_reason,
                    "diagnostic_sample_ids": json.dumps(diag_ids),
                    "negative_labels": json.dumps(dneg.detach().cpu().tolist()),
                    "norm_placement": model.norm_placement,
                    "local_objective": kind,
                }
                credit_rows = [
                    r
                    for r in credit_rows
                    if not (r.get("run_id") == rid and int(r["epoch"]) == epoch)
                ] + [meta]
                layer_rows = [
                    r
                    for r in layer_rows
                    if not (r.get("run_id") == rid and int(r["epoch"]) == epoch)
                ] + [
                    {
                        "run_id": rid,
                        "epoch": epoch,
                        "probe_id": 0,
                        "diag_batch_id": "fixed_stratified_val",
                        **v,
                    }
                    for v in diag.layers
                ]
                extra = {"run_id": rid, "epoch": epoch, "method": job["method"]}
                if cfg.get("cross_rule_diagnostics", False):
                    measured = cross_rule_diagnostics(
                        model, dx, dy, dneg, cross_rule_threshold
                    )
                    worst = max(r["balance_error_scaled"] for r in measured)
                    if not np.isfinite(worst) or worst > tolerance:
                        raise RuntimeError(
                            f"cross-rule balance tolerance failed: {worst} > {tolerance}"
                        )
                    rule_rows = [r for r in rule_rows if int(r["epoch"]) != epoch] + [
                        {**extra, **r} for r in measured
                    ]
                probe_count = int(cfg.get("transport_examples", 0))
                transport_epochs = cfg.get("transport_epochs")
                if probe_count > 0 and (
                    transport_epochs is None
                    or epoch in transport_epochs
                    or epoch == job["epochs"]
                ):
                    # Positive and negative states of the first probe pairs.
                    tx = torch.cat([dx[:probe_count], dx[:probe_count]])
                    ty = torch.cat([dy[:probe_count], dneg[:probe_count]])
                    transport_rows = [
                        r for r in transport_rows if int(r["epoch"]) != epoch
                    ] + [{**extra, **r} for r in residual_transport(model, tx, ty)]
                intervention_epochs = set(
                    int(v)
                    for v in cfg.get("intervention_epochs", [1, 5, job["epochs"]])
                )
                if cfg.get("run_matched_norm", False) and epoch in intervention_epochs:
                    task, blocks, local_g, task_b, direct_d = (
                        gradients_for_task_and_local(
                            model,
                            dx,
                            dy,
                            dneg,
                            kind,
                            threshold,
                            actual_bp=(gkind == "actual_bp"),
                        )
                    )

                    def task_fn():
                        mm, _, _ = model.margins(dx, dy, dneg)
                        return pair_loss(torch.stack(mm).mean(0))

                    matched = evaluate_matched_steps(
                        model,
                        task_fn,
                        blocks,
                        local_g,
                        task_b,
                        lr,
                        compute_curvature=bool(cfg.get("directional_curvature", True)),
                        seed=job["seed"] + epoch,
                    )
                    step_rows = [
                        r
                        for r in step_rows
                        if not (r.get("run_id") == rid and int(r["epoch"]) == epoch)
                    ] + [
                        {
                            "run_id": rid,
                            "epoch": epoch,
                            "diag_batch_id": "fixed_stratified_val",
                            "seed": job["seed"],
                            "method": job["method"],
                            **v,
                        }
                        for v in matched
                    ]
                    weighted = metric_interventions(
                        [[job["depth"] * q for q in block] for block in task_b],
                        local_g,
                        direct_d,
                        job["depth"],
                    )
                    intervention_rows = [
                        r
                        for r in intervention_rows
                        if not (r.get("run_id") == rid and int(r["epoch"]) == epoch)
                    ] + [
                        {
                            "run_id": rid,
                            "epoch": epoch,
                            "seed": job["seed"],
                            "method": job["method"],
                            "paired_state_id": f"{rid}:{epoch}",
                            **v,
                        }
                        for v in weighted
                    ]
                for probe_id, probe in enumerate(diagnostic_probe_bank[1:], start=1):
                    extra_indices = diagnostic_bank[probe_id]["indices"]
                    extra_loader = DataLoader(
                        Subset(val_ds, extra_indices),
                        batch_size=len(extra_indices),
                        shuffle=False,
                        num_workers=0,
                    )
                    extra_x, extra_y = next(iter(extra_loader))
                    extra_x = extra_x.to(device)
                    extra_y = extra_y.to(device)
                    extra_negative = torch.tensor(
                        probe["negative_labels"], device=device
                    )
                    extra_diag = aggregate_diagnostics(
                        model,
                        extra_x,
                        extra_y,
                        extra_negative,
                        local_kind=kind,
                        threshold=threshold,
                        gradient_kind=gkind,
                        goodness_pairs=int(cfg.get("goodness_gram_pairs", 2)),
                    )
                    if (
                        not np.isfinite(extra_diag.balance_error_scaled)
                        or extra_diag.balance_error_scaled > tolerance
                    ):
                        raise RuntimeError(
                            "diagnostic balance tolerance failed for "
                            f"probe {probe_id}: {extra_diag.balance_error_scaled} > {tolerance}"
                        )
                    extra_strict = None
                    if gkind == "actual_bp":
                        extra_strict = aggregate_diagnostics(
                            model,
                            extra_x,
                            extra_y,
                            extra_negative,
                            local_kind=kind,
                            threshold=threshold,
                            gradient_kind="actual_local",
                            goodness_pairs=0,
                        )
                    extra_meta = {
                        **meta,
                        "probe_id": probe_id,
                        "D": extra_diag.D,
                        "O": extra_diag.O,
                        "CUE": extra_diag.CUE,
                        **extra_diag.coordination_fields(),
                        "actual_bp_CUE": (
                            extra_diag.CUE if gkind == "actual_bp" else None
                        ),
                        "strict_counterfactual_CUE": (
                            extra_strict.CUE if extra_strict else None
                        ),
                        "strict_counterfactual_ELC": (
                            extra_strict.ELC if extra_strict else None
                        ),
                        "D_per_layer": extra_diag.D / job["depth"],
                        "O_per_layer": extra_diag.O / job["depth"],
                        "B": extra_diag.B,
                        "Q": extra_diag.Q,
                        "V": extra_diag.V,
                        "X": extra_diag.X,
                        "B_over_O": (
                            extra_diag.B / extra_diag.O if extra_diag.O else None
                        ),
                        "Q_over_O": (
                            extra_diag.Q / extra_diag.O if extra_diag.O else None
                        ),
                        "V_over_O": (
                            extra_diag.V / extra_diag.O if extra_diag.O else None
                        ),
                        "X_over_O": (
                            extra_diag.X / extra_diag.O if extra_diag.O else None
                        ),
                        "ELC": extra_diag.ELC,
                        "ELC_per_layer": extra_diag.ELC_per_layer,
                        "ELC_valid": extra_diag.ELC_valid,
                        "ELC_invalid_reason": extra_diag.ELC_invalid_reason,
                        "zero_error_layers": extra_diag.zero_error_layers,
                        "balance_error_abs": extra_diag.balance_error_abs,
                        "balance_error_scaled": extra_diag.balance_error_scaled,
                        "terminal_residual": extra_diag.terminal_residual,
                        "valid": extra_diag.valid,
                        "invalid_reason": extra_diag.invalid_reason,
                        "diagnostic_sample_ids": json.dumps(probe["sample_ids"]),
                        "negative_labels": json.dumps(probe["negative_labels"]),
                    }
                    credit_rows.append(extra_meta)
                    layer_rows.extend(
                        {
                            "run_id": rid,
                            "epoch": epoch,
                            "probe_id": probe_id,
                            "diag_batch_id": "fixed_stratified_val",
                            **layer,
                        }
                        for layer in extra_diag.layers
                    )
            # Diagnostics and the final epoch are always saved; other epochs at most
            # once a minute, because storage is slower than a shallow epoch.
            if not (
                epoch in diagnostic_epochs
                or budget_spent
                or time.monotonic() - last_saved >= CHECKPOINT_SECONDS
            ):
                return
            last_saved = time.monotonic()
            # Metrics reach disk atomically before the checkpoint advances its epoch.
            atomic_csv(rd / "training.csv", train_rows, ("run_id", "epoch"))
            atomic_csv(rd / "credit.csv", credit_rows, ("run_id", "epoch", "probe_id"))
            atomic_csv(
                rd / "layer.csv",
                layer_rows,
                ("run_id", "epoch", "probe_id", "layer_id"),
            )
            atomic_csv(
                rd / "steps.csv", step_rows, ("run_id", "epoch", "direction", "alpha")
            )
            atomic_csv(
                rd / "interventions.csv",
                intervention_rows,
                ("run_id", "epoch", "treatment"),
            )
            if rule_rows:
                atomic_csv(rd / "rules.csv", rule_rows, ("run_id", "epoch", "rule"))
            if transport_rows:
                atomic_csv(
                    rd / "transport.csv",
                    transport_rows,
                    ("run_id", "epoch", "layer_id"),
                )
            atomic_save(
                {
                    "model": model.state_dict(),
                    "optimizer": optim.state_dict(),
                    "epoch": epoch,
                    "step": step,
                    "rows": train_rows,
                    "rng": rng_state(gen, diagnostic_generator),
                    "config_hash": cfg_hash,
                    "checkpoint_hash_version": 2,
                    "resolved_config": resolved,
                },
                ckpt,
            )

        if not (resume and ckpt.exists()):
            record_epoch(0, None)
        for epoch in range(start, job["epochs"] + 1):
            model.train()
            losses = []
            for x, y in train_dl:
                neg = uniform_wrong_labels(y, num_classes)
                good_pos, good_neg = model.stacked_goodness(
                    x, y, neg, local=job["method"] != "aggregate_bp"
                )
                objective, loss = training_losses(
                    good_pos, good_neg, job["method"], threshold
                )
                optim.zero_grad(set_to_none=True)
                objective.backward()
                if job["method"] in ALIGNED_METHODS:
                    weights = [block.weight for block in model.blocks]
                    task, _ = training_losses(
                        *model.stacked_goodness(x, y, neg, local=False),
                        "aggregate_bp",
                        threshold,
                    )
                    turned = align_updates(
                        [w.grad for w in weights],
                        torch.autograd.grad(task, weights),
                        job["method"],
                    )
                    for w, g in zip(weights, turned):
                        w.grad = g
                optim.step()
                losses.append(loss)
                step += 1
            mean_loss = (
                float(torch.stack(losses).mean().cpu()) if losses else float("nan")
            )
            # Decide once: the same answer must save the epoch and end the run.
            budget_spent = out_of_time()
            record_epoch(epoch, mean_loss)
            if budget_spent:
                status = "pending_budget"
                break
    except torch.cuda.OutOfMemoryError as e:
        status = "oom"
        err = f"{type(e).__name__}: {e}"
        torch.cuda.empty_cache()
    except Exception as e:
        status = "failed"
        err = f"{type(e).__name__}: {e}"
        (rd / "traceback.txt").write_text(traceback.format_exc())
    st = {
        "run_id": rid,
        "status": status,
        "error": err,
        "runtime_sec": time.monotonic() - start_time,
        "step": step,
        "completed_epochs": max((int(r["epoch"]) for r in train_rows), default=-1),
        "checkpoint": str(ckpt) if ckpt.exists() else None,
        "config_hash": cfg_hash,
        "peak_cuda_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "official_test_evaluated": False,
    }
    (rd / "status.json").write_text(json.dumps(st, indent=2))
    return st


def schedule_jobs(
    jobs, base_config, data_root, out, devices, max_hours=None, resume=False
):
    """Dynamic device workers with atomic per-run ownership and status files."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    next_job = 0
    lock = threading.Lock()
    archive_lock = threading.Lock()
    began = time.monotonic()

    def completed_run_status(job, run_directory):
        status_path = run_directory / "status.json"
        metadata_path = run_directory / "config_resolved.json"
        if not status_path.is_file() or not metadata_path.is_file():
            return None
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if status.get("status") != "ok" or status.get("run_id") != job.get("run_id"):
            return None
        if int(status.get("completed_epochs", -1)) < int(job.get("epochs", 0)):
            return None
        for field in (
            "seed",
            "method",
            "dataset",
            "architecture",
            "depth",
            "width",
            "epochs",
            "batch_size",
            "horizon",
            "spectral_rho",
            "lr_scaling",
        ):
            if field in job and field in metadata and metadata[field] != job[field]:
                return None
        candidates = [
            status.get("checkpoint"),
            "checkpoint.pt",
            "deeperforward_checkpoint.pt",
            "native_checkpoint.pt",
        ]
        checkpoint = next(
            (
                Path(item) if Path(item).is_absolute() else run_directory / Path(item)
                for item in candidates
                if item
                and (
                    Path(item)
                    if Path(item).is_absolute()
                    else run_directory / Path(item)
                ).is_file()
            ),
            None,
        )
        if checkpoint is None:
            return None
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            checkpoint_hash = state.get("config_hash")
            if checkpoint_hash is None:
                return None
            if checkpoint.name == "native_checkpoint.pt":
                split = state.get("split", {})
                identity = {
                    "baseline": state.get("baseline"),
                    "source_commit": state.get("source_commit"),
                    "cfg": state.get("config"),
                    "split_seed": split.get("seed"),
                    "validation_fraction": split.get("validation_fraction"),
                }
                expected_hash = config_hash(identity)
            elif isinstance(state.get("config"), dict):
                expected_hash = checkpoint_config_hash(state["config"])
            elif isinstance(state.get("resolved_config"), dict):
                expected_hash = checkpoint_config_hash(state["resolved_config"])
            else:
                return None
            legacy_hash = None
            if int(state.get("checkpoint_hash_version", 1)) < 2:
                source_config = state.get("config", state.get("resolved_config"))
                if isinstance(source_config, dict):
                    legacy_hash = config_hash(source_config)
            if checkpoint_hash != expected_hash and checkpoint_hash != legacy_hash:
                return None
            if status.get("config_hash") != checkpoint_hash and not (
                int(state.get("checkpoint_hash_version", 1)) < 2
                and status.get("config_hash") is None
            ):
                return None
            if status.get("run_id") not in (None, job.get("run_id")):
                return None
            saved_epoch = int(state.get("epoch", -1))
            expected_epoch = (
                int(status["completed_epochs"]) - 1
                if checkpoint.name == "deeperforward_checkpoint.pt"
                else int(status["completed_epochs"])
            )
            if saved_epoch != expected_epoch:
                return None
        except (OSError, ValueError, KeyError, RuntimeError):
            return None
        return status

    def worker(device):
        nonlocal next_job
        completed = []
        while True:
            with lock:
                if next_job >= len(jobs):
                    return completed
                index = next_job
                next_job += 1
                job = jobs[index]
            remaining = (
                None
                if max_hours is None
                else max_hours - (time.monotonic() - began) / 3600
            )
            rd = out / "runs" / job["run_id"]
            rd.mkdir(parents=True, exist_ok=True)
            lease = rd / "worker.lock"
            existing = completed_run_status(job, rd)
            if existing is not None:
                completed.append({**existing, "skipped": "validated_completed_run"})
                continue
            if remaining is not None and remaining < 2 / 60:
                completed.append(
                    {
                        "run_id": job["run_id"],
                        "status": "pending_budget",
                        "error": "less than two minutes remain for safe checkpoint cleanup",
                        "runtime_sec": 0.0,
                        "peak_cuda_bytes": None,
                    }
                )
                continue
            lease_info = {
                "pid": os.getpid(),
                "device": str(device),
                "started": time.time(),
                "run_id": job["run_id"],
            }
            try:
                with lease.open("x", encoding="utf-8") as f:
                    f.write(json.dumps(lease_info))
            except FileExistsError:
                live = False
                try:
                    existing_lease = json.loads(lease.read_text(encoding="utf-8"))
                    os.kill(int(existing_lease["pid"]), 0)
                    live = True
                except (OSError, ValueError, KeyError, json.JSONDecodeError):
                    pass
                if live:
                    completed.append(
                        {
                            "run_id": job["run_id"],
                            "status": "already_owned",
                            "error": "run is held by a live worker",
                            "runtime_sec": 0.0,
                            "peak_cuda_bytes": None,
                        }
                    )
                    continue
                stale = lease.with_suffix(f".stale.{int(time.time() * 1000)}")
                try:
                    os.replace(lease, stale)
                    stale.unlink()
                    with lease.open("x", encoding="utf-8") as f:
                        f.write(json.dumps(lease_info))
                except (OSError, FileExistsError):
                    completed.append(
                        {
                            "run_id": job["run_id"],
                            "status": "already_owned",
                            "error": "stale lease recovery raced another worker",
                            "runtime_sec": 0.0,
                            "peak_cuda_bytes": None,
                        }
                    )
                    continue
            temp = rd / "status.json.tmp"
            temp.write_text(
                json.dumps(
                    {
                        "run_id": job["run_id"],
                        "status": "running",
                        "device": str(device),
                    },
                    indent=2,
                )
            )
            os.replace(temp, rd / "status.json")
            request = rd / "worker_request.json"
            request_temp = request.with_suffix(".json.tmp")
            request_temp.write_text(
                json.dumps(
                    {
                        "job": job,
                        "config": base_config,
                        "data_root": data_root,
                        "out": str(out),
                        "device": str(device),
                        "max_hours": remaining,
                        "resume": bool(resume),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            os.replace(request_temp, request)
            try:
                with (rd / "worker.log").open("w", encoding="utf-8") as log:
                    child = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "credit_coordination.worker",
                            str(request),
                        ],
                        cwd=Path(__file__).resolve().parents[1],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                    lease_temp = lease.with_suffix(".lock.tmp")
                    lease_temp.write_text(
                        json.dumps({**lease_info, "pid": child.pid}),
                        encoding="utf-8",
                    )
                    os.replace(lease_temp, lease)
                    return_code = child.wait()
                status_path = rd / "status.json"
                status = (
                    json.loads(status_path.read_text(encoding="utf-8"))
                    if status_path.is_file()
                    else {}
                )
                if return_code != 0 or status.get("status") not in {
                    "ok",
                    "pending_budget",
                }:
                    raise RuntimeError(
                        status.get("error") or f"worker exited with code {return_code}"
                    )
            except Exception as exc:
                status = {
                    "run_id": job["run_id"],
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "runtime_sec": 0.0,
                    "peak_cuda_bytes": None,
                }
                (rd / "traceback.txt").write_text(
                    traceback.format_exc(), encoding="utf-8"
                )
            temp = rd / "status.json.tmp"
            temp.write_text(json.dumps(status, indent=2))
            os.replace(temp, rd / "status.json")
            try:
                lease.unlink()
            except OSError:
                pass
            export_root = os.environ.get("CREDIT_COORDINATION_EXPORT_DIR")
            if export_root and status.get("status") in {"ok", "pending_budget"}:
                try:
                    from .archive import export_results

                    with archive_lock:
                        archive_path = export_results(
                            rd,
                            export_root,
                            f"{out.name}-{job['run_id']}",
                        )
                    status["archive_export"] = str(archive_path)
                    status["archive_persistence"] = "user_configured_destination"
                except Exception as exc:
                    status["archive_export_error"] = f"{type(exc).__name__}: {exc}"
                temp = rd / "status.json.tmp"
                temp.write_text(json.dumps(status, indent=2))
                os.replace(temp, rd / "status.json")
            completed.append(status)

    statuses = []
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(worker, device) for device in devices]
        for future in futures:
            statuses.extend(future.result())
    by_id = {s["run_id"]: s for s in statuses}
    return [
        by_id.get(
            j["run_id"],
            {
                "run_id": j["run_id"],
                "status": "pending",
                "error": None,
                "runtime_sec": 0.0,
            },
        )
        for j in jobs
    ]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--device", default="cpu")
        p.add_argument("--devices")
        p.add_argument("--workers", type=int, default=1)
        p.add_argument("--data-root")
        p.add_argument("--baseline-source-root")
        p.add_argument("--deeperforward-source-root")
        p.add_argument("--deeperforward-devices")
        p.add_argument("--only-runs")
        p.add_argument("--seed", type=int)
        p.add_argument("--seeds")
        p.add_argument("--depths")
        p.add_argument("--max-hours", type=float)
        p.add_argument("--resume", action="store_true")
        p.add_argument(
            "--share-device",
            action="store_true",
            help="run --workers processes on one GPU, deepest networks first",
        )
        p.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    c = load_config(a.config)
    if a.baseline_source_root:
        c["baseline_source_root"] = a.baseline_source_root
    if a.deeperforward_source_root:
        c["deeperforward_source_root"] = a.deeperforward_source_root
    if a.deeperforward_devices:
        c["deeperforward_devices"] = [
            v.strip() for v in a.deeperforward_devices.split(",") if v.strip()
        ]
    if a.seed is not None:
        c["seeds"] = [a.seed]
    if a.seeds:
        c["seeds"] = [int(v) for v in a.seeds.split(",") if v.strip()]
    if a.depths:
        c["depths"] = [int(v) for v in a.depths.split(",") if v.strip()]
    filtered = bool(a.seed is not None or a.seeds or a.depths)
    if not filtered:
        jobs = plan_jobs(a.config, a.out, a.only_runs)
    else:
        jobs = make_jobs(c)
        commit = upstream_commit()
        for j in jobs:
            j["run_id"] = run_id(j, commit, c)
        if a.only_runs:
            jobs = [j for j in jobs if j["run_id"] in set(a.only_runs.split(","))]
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "plan.json").write_text(
            json.dumps(
                {
                    "config": c,
                    "runs": jobs,
                    "unresolved_adapters": [
                        "native CNN3/6/9 E7",
                        "spectral intervention E5",
                        "grouped locality E6",
                    ],
                    "note": "Theory-aligned residual MLP adaptation.",
                },
                indent=2,
            )
        )
        print(f"Planned {len(jobs)} filtered runs")
        for j in jobs:
            print(
                f"{j['run_id']} {j['dataset']} {j['method']} L={j['depth']} seed={j['seed']} epochs={j['epochs']}"
            )
    if a.cmd == "plan" or a.dry_run:
        return
    devices = (
        [d.strip() for d in a.devices.split(",") if d.strip()]
        if a.devices
        else [a.device] * max(1, a.workers)
    )
    if a.workers < 1 or (a.devices and len(devices) != a.workers):
        raise SystemExit("--workers must equal the count of --devices")
    cuda_devices = [str(torch.device(d)) for d in devices if str(d).startswith("cuda")]
    if cuda_devices and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable; refusing silent CPU fallback")
    if a.share_device:
        jobs = sorted(jobs, key=lambda j: -int(j["depth"]))
    elif len(cuda_devices) != len(set(cuda_devices)):
        raise SystemExit("parallel CUDA workers must use distinct devices")
    statuses = schedule_jobs(
        jobs, c, a.data_root, a.out, devices, a.max_hours, a.resume
    )
    out = Path(a.out)
    manifest = out / "status_manifest.json"
    temp = manifest.with_suffix(".json.tmp")
    temp.write_text(
        json.dumps(
            {
                "completed": statuses,
                "pending_run_ids": [
                    s["run_id"]
                    for s in statuses
                    if s["status"].startswith("pending")
                    or s["status"] == "already_owned"
                ],
            },
            indent=2,
        )
    )
    os.replace(temp, manifest)
    if statuses:
        metadata = {j["run_id"]: j for j in jobs}
        rows = []
        for st in statuses:
            j = metadata[st["run_id"]]
            rows.append(
                {
                    **{
                        k: j.get(k)
                        for k in (
                            "run_id",
                            "protocol",
                            "dataset",
                            "method",
                            "architecture",
                            "depth",
                            "width",
                            "width_multiplier",
                            "horizon",
                            "spectral_rho",
                            "seed",
                            "epochs",
                            "batch_size",
                            "base_lr",
                            "lr_scaling",
                            "threshold",
                            "optimizer",
                            "data_split",
                        )
                    },
                    "n_params": st.get("parameters"),
                    "status": st["status"],
                    "runtime_sec": st["runtime_sec"],
                    "peak_cuda_bytes": st.get("peak_cuda_bytes"),
                    "error": st.get("error"),
                }
            )
        atomic_csv(out / "runs.csv", rows, ("run_id",))
    print(json.dumps(statuses, indent=2))
    if (c["protocol"] == "smoke" or c.get("strict_smoke", False)) and (
        len(statuses) != len(jobs) or any(s["status"] != "ok" for s in statuses)
    ):
        raise SystemExit(
            "STRICT_SMOKE_FAIL: one or more strict preflight runs failed, OOMed, or remained pending"
        )


if __name__ == "__main__":
    main()
