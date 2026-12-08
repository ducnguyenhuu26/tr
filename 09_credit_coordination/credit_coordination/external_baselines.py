"""Adapters for externally obtained baseline source trees.

External code is executed in an isolated worker process, because these projects
use colliding top-level module names. No reference source is redistributed.
"""

from __future__ import annotations
import argparse, importlib, json, subprocess, sys, time, tempfile
from pathlib import Path

DEEPER_COMMIT = "f6f5e481a5fa97f89a73c9de3049f5239117ca35"
UPSTREAM_COMMIT = "acb343c5b53149ca790b397b68433c18468f000e"


def checked_checkout(root, expected):
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"baseline checkout not found: {root}")
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if rev != expected:
        raise ValueError(f"expected source commit {expected}, got {rev} in {root}")
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise ValueError(f"baseline checkout has modified tracked files: {root}")
    return root


def deeperforward_tinycnn(root, classes=10, device="cpu", epochs=150):
    root = checked_checkout(root, DEEPER_COMMIT)
    if "model" in sys.modules:
        raise RuntimeError(
            "module name 'model' already imported; use an isolated worker"
        )
    sys.path.insert(0, str(root))
    module = importlib.import_module("model.tinycnn")
    return module.TinyCNN(num_class=classes, devices=[device], epochs=epochs)


def run_deeper_smoke(root, device="cpu"):
    import torch

    torch.set_num_threads(1)
    model = deeperforward_tinycnn(root, device=device, epochs=1)
    x = torch.randn(2, 3, 8, 8, device=device)
    y = torch.tensor([0, 1], device=device)
    before = model.layers[0].conv.weight.detach().clone()
    model.update([(x, y)])
    model.eval()
    with torch.no_grad():
        output = model(x)
    if output.shape != (2, 10) or not bool(torch.isfinite(output).all()):
        raise RuntimeError("invalid DeeperForward output")
    if torch.equal(before, model.layers[0].conv.weight):
        raise RuntimeError("DeeperForward optimizer did not update")
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "state.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "optimizers": [o.state_dict() for o in model.optimizers],
                "schedulers": [s.state_dict() for s in model.schedulers],
            },
            path,
        )
        saved = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        for optimizer, state in zip(model.optimizers, saved["optimizers"]):
            optimizer.load_state_dict(state)
        for scheduler, state in zip(model.schedulers, saved["schedulers"]):
            scheduler.load_state_dict(state)
    with torch.no_grad():
        output = model(x)
    if output.shape != (2, 10):
        raise RuntimeError("DeeperForward checkpoint reload changed output shape")
    return {
        "baseline": "DeeperForward TinyCNN",
        "reference_commit": DEEPER_COMMIT,
        "status": "ok",
        "device": device,
        "steps": 1,
        "output_shape": list(output.shape),
        "checkpoint_roundtrip": "ok",
    }


def run_deeper_training(
    root,
    data_root,
    out,
    devices=("cuda:0",),
    epochs=150,
    batch_size=128,
    seed=2222,
    arch="resnet",
    resume=False,
    max_hours=None,
):
    """Run the authors' DeeperForward model.update/pruning on train/validation only."""
    import random, time, os, csv, numpy as np, torch
    from torch.utils.data import DataLoader, Subset
    from torchvision.datasets import CIFAR10
    from .datasets_v2 import stratified_split, DecodedCIFARDataset, cifar_preprocessing
    from .experiments import atomic_csv

    root = checked_checkout(root, DEEPER_COMMIT)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if "model" in sys.modules:
        raise RuntimeError("DeeperForward modules require their own worker process")
    if arch not in ("resnet", "tinycnn"):
        raise ValueError(
            "DeeperForward adapter currently exposes published resnet and tinycnn"
        )
    if not data_root:
        raise ValueError("CIFAR-10 train data root required")
    devs = [torch.device(d) for d in devices]
    for d in devs:
        if d.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
    if len({d.index for d in devs if d.type == "cuda"}) != sum(
        d.type == "cuda" for d in devs
    ):
        raise ValueError("each DeeperForward worker needs a distinct GPU")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    sys.path.insert(0, str(root))
    from model.resnet import Resnet
    from model.tinycnn import TinyCNN

    mean, std = cifar_preprocessing("cifar10", deeperforward=True)
    full = DecodedCIFARDataset(
        CIFAR10(root=data_root, train=True, download=False, transform=None), mean, std
    )
    tr, va = stratified_split(full.targets, seed, 0.1)
    gen = torch.Generator().manual_seed(seed + 5)
    train = DataLoader(
        Subset(full, tr),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        num_workers=0,
        pin_memory=any(d.type == "cuda" for d in devs),
    )
    val = DataLoader(
        Subset(full, va),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=any(d.type == "cuda" for d in devs),
    )
    model = (
        Resnet(devices=devs, epochs=epochs)
        if arch == "resnet"
        else TinyCNN(devices=devs, epochs=epochs)
    )
    checkpoint = out / "deeperforward_checkpoint.pt"
    metrics = out / "deeperforward_epochs.csv"
    rows = []
    start = 0
    cfg = {
        "source": DEEPER_COMMIT,
        "arch": arch,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "devices": list(map(str, devs)),
    }
    from .experiments import config_hash

    checkpoint_config_hash = config_hash(cfg)
    if resume and checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved.get("config") != cfg:
            raise ValueError("DeeperForward resume configuration mismatch")
        if saved.get("config_hash") not in (None, checkpoint_config_hash):
            raise ValueError("DeeperForward checkpoint configuration hash mismatch")
        saved_epoch = int(saved.get("epoch", -1))
        if not -1 <= saved_epoch < int(epochs):
            raise ValueError(
                "DeeperForward checkpoint epoch is outside its configured range"
            )
        if saved.get("config_hash") is None:
            # Legacy migration is permitted only for the exact pinned source,
            # architecture, budget, seed, batch size, and device list above.
            saved["config_hash"] = checkpoint_config_hash
            migration_path = checkpoint.with_suffix(".migration.tmp")
            torch.save(saved, migration_path)
            os.replace(migration_path, checkpoint)
        model.load_state_dict(saved["model"])
        for opt, state in zip(model.optimizers, saved["optimizers"]):
            opt.load_state_dict(state)
        for sched, state in zip(model.schedulers, saved["schedulers"]):
            sched.load_state_dict(state)
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        gen.set_state(saved["loader_rng"])
        if saved["cuda_rng"] is not None:
            if len(saved["cuda_rng"]) != torch.cuda.device_count():
                raise RuntimeError("DeeperForward CUDA RNG state device count mismatch")
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        start = int(saved["epoch"]) + 1
        if metrics.exists():
            with metrics.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
    cfg = {
        "source": DEEPER_COMMIT,
        "arch": arch,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "devices": list(map(str, devs)),
    }
    begun = time.monotonic()
    run_status = "ok"
    for epoch in range(start, int(epochs)):
        model.train()
        model.update(train)
        acc, before_acc = model.pruning(val)
        rows = [r for r in rows if int(r["epoch"]) != epoch] + [
            {
                "run_id": out.name,
                "epoch": epoch,
                "val_acc": float(acc) / 100.0,
                "validation_accuracy": float(acc) / 100.0,
                "pre_pruning_validation_accuracy": float(before_acc) / 100.0,
                "official_test_evaluated": False,
                "elapsed_sec": time.monotonic() - begun,
            }
        ]
        atomic_csv(metrics, rows, ("epoch",))
        atomic_csv(
            out / "training.csv",
            [{**r, "train_loss": None, "val_loss": None} for r in rows],
            ("run_id", "epoch"),
        )
        snap = {
            "config": cfg,
            "config_hash": checkpoint_config_hash,
            "epoch": epoch,
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizers": [o.state_dict() for o in model.optimizers],
            "schedulers": [s.state_dict() for s in model.schedulers],
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
            "loader_rng": gen.get_state(),
            "train_indices": tr,
            "validation_indices": va,
        }
        tmp = checkpoint.with_suffix(".pt.tmp")
        torch.save(snap, tmp)
        os.replace(tmp, checkpoint)
        if (
            epoch + 1 < int(epochs)
            and max_hours is not None
            and max_hours * 3600 - (time.monotonic() - begun) < 120
        ):
            run_status = "pending_budget"
            break
    completed_epochs = int(rows[-1]["epoch"]) + 1 if rows else 0
    result = {
        "baseline": "DeeperForward",
        "reference_commit": DEEPER_COMMIT,
        "status": run_status,
        "arch": arch,
        "epochs_completed": completed_epochs,
        "validation_accuracy_final": rows[-1]["validation_accuracy"] if rows else None,
        "train_examples": len(tr),
        "validation_examples": len(va),
        "runtime_sec": time.monotonic() - begun,
        "official_test_evaluated": False,
        "checkpoint": checkpoint.name,
        "config_hash": checkpoint_config_hash,
        "devices": list(map(str, devs)),
    }
    resolved = {
        "run_id": out.name,
        "experiment_config_id": config_hash(cfg),
        "protocol": "native_baseline",
        "dataset": "cifar10",
        "method": "deeperforward",
        "architecture": arch,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizer": "published per-layer AdamW with cosine scheduler",
        "source_commit": DEEPER_COMMIT,
        "train_examples": len(tr),
        "validation_examples": len(va),
        "official_test_evaluated": False,
        "training_config": cfg,
    }
    (out / "config_resolved.json").write_text(json.dumps(resolved, indent=2))
    (out / "deeperforward_result.json").write_text(json.dumps(result, indent=2))
    (out / "status.json").write_text(
        json.dumps(
            {
                "run_id": out.name,
                "status": run_status,
                "completed_epochs": completed_epochs,
                "config_hash": checkpoint_config_hash,
                "source_commit": DEEPER_COMMIT,
            },
            indent=2,
        )
    )
    return result


def run_upstream_smoke(root, baseline, device="cpu"):
    """Exercise upstream native train functions with synthetic train/validation loaders.

    The upstream training entry points call their second loader 'test'; here that
    loader is an explicitly synthetic validation fixture, never the official test set.
    Run each baseline in a fresh process to isolate upstream top-level modules.
    """
    import torch
    from torch.utils.data import TensorDataset, DataLoader

    names = {
        "bp": "bp",
        "vanilla_ffa": "strict_local_ffa",
        "symba": "symba",
        "layer_collab": "layer_collab",
        "lpredsim": "nokland_lpredsim",
    }
    if baseline not in names:
        raise ValueError(f"unsupported upstream baseline {baseline}")
    root = checked_checkout(root, UPSTREAM_COMMIT)
    torch.set_num_threads(1)
    sys.path.insert(0, str(root / "03_cifar10_unified_benchmark"))
    module = importlib.import_module("algos." + names[baseline])
    rng = torch.Generator().manual_seed(103)
    images = torch.randn(2, 3, 16, 16, generator=rng)
    labels = torch.tensor([0, 1])
    loader = DataLoader(TensorDataset(images, labels), batch_size=2, shuffle=False)
    module.get_cifar10_loaders = lambda *args, **kwargs: (loader, loader)
    cfg = {
        "arch": "cnn3",
        "lr": 0.001,
        "batch_size": 2,
        "epochs": 1,
        "device": device,
        "seed": 0,
    }
    from torch import nn

    captured = {}

    def capture(frame, event, arg):
        if (
            event != "return"
            or frame.f_code.co_name != "train"
            or frame.f_globals.get("__name__") != module.__name__
        ):
            return
        for name, value in frame.f_locals.items():
            if isinstance(value, nn.Module):
                captured[name] = value
                for attr in ("optimizers", "schedulers"):
                    child = getattr(value, attr, None)
                    if isinstance(child, (list, tuple)) and child:
                        captured[f"{name}.{attr}"] = child
            elif (
                isinstance(value, (list, tuple))
                and value
                and all(isinstance(v, nn.Module) for v in value)
            ):
                captured[name] = value
            elif isinstance(value, torch.optim.Optimizer):
                captured[name] = value
            elif (
                isinstance(value, (list, tuple))
                and value
                and all(isinstance(v, torch.optim.Optimizer) for v in value)
            ):
                captured[name] = value

    previous = sys.getprofile()
    sys.setprofile(capture)
    try:
        result = module.train(cfg)
    finally:
        sys.setprofile(previous)
    if result.status != "ok":
        raise RuntimeError(f"upstream baseline failed: {result.status}")
    states = {
        name: (
            [obj.state_dict() for obj in value]
            if isinstance(value, (list, tuple))
            else value.state_dict()
        )
        for name, value in captured.items()
    }
    if not states:
        raise RuntimeError(
            "failed to capture upstream model/optimizer state for smoke checkpoint"
        )
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "checkpoint.pt"
        torch.save(states, path)
        reloaded = torch.load(path, map_location="cpu", weights_only=False)
        if sorted(states) != sorted(reloaded):
            raise RuntimeError("upstream smoke checkpoint reload lost state entries")
    return {
        "baseline": baseline,
        "reference_commit": UPSTREAM_COMMIT,
        "status": "ok",
        "device": device,
        "fixture": "synthetic train and validation only",
        "epochs": 1,
        "checkpoint_roundtrip": "ok",
        "captured_state_keys": sorted(captured),
    }


def run_upstream_training(
    root,
    baseline,
    data_root,
    out,
    device="cuda",
    epochs=200,
    batch_size=128,
    seed=0,
    arch="cnn3",
    validation_fraction=0.1,
):
    """Run the pinned native trainer on CIFAR-10 train/validation only.

    The upstream trainer calls its second loader ``test``. This adapter replaces
    that loader with a deterministic stratified validation subset and never
    constructs the official held-out dataset. A final model/optimizer snapshot
    is captured from the upstream trainer's return frame for audit/reuse.
    """
    import random, numpy as np, torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset
    from torchvision.datasets import CIFAR10
    from .datasets_v2 import stratified_split, DecodedCIFARDataset, cifar_preprocessing

    names = {
        "ce_bp": "bp",
        "vanilla_ffa_native": "strict_local_ffa",
        "symba": "symba",
        "layer_collab": "layer_collab",
        "lpredsim": "nokland_lpredsim",
    }
    if baseline not in names:
        raise ValueError(f"unsupported native baseline {baseline}")
    if not data_root:
        raise ValueError("real CIFAR-10 data root is required")
    root = checked_checkout(root, UPSTREAM_COMMIT)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if "algos" in sys.modules:
        raise RuntimeError("native baseline must run in an isolated worker process")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    sys.path.insert(0, str(root / "03_cifar10_unified_benchmark"))
    module = importlib.import_module("algos." + names[baseline])
    mean, std = cifar_preprocessing("cifar10")
    full = DecodedCIFARDataset(
        CIFAR10(root=data_root, train=True, download=False, transform=None), mean, std
    )
    labels = full.targets
    train_ids, val_ids = stratified_split(labels, seed, validation_fraction)
    train_loader = DataLoader(
        Subset(full, train_ids),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + 71),
        num_workers=0,
        pin_memory=str(device).startswith("cuda"),
    )
    val_loader = DataLoader(
        Subset(full, val_ids),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=str(device).startswith("cuda"),
    )
    module.get_cifar10_loaders = lambda *args, **kwargs: (train_loader, val_loader)
    cfg = {
        "arch": arch,
        "lr": 0.001,
        "batch_size": batch_size,
        "epochs": int(epochs),
        "device": device,
        "seed": int(seed),
    }
    captured = {}

    def capture(frame, event, arg):
        if (
            event != "return"
            or frame.f_code.co_name != "train"
            or frame.f_globals.get("__name__") != module.__name__
        ):
            return
        for name, value in frame.f_locals.items():
            if isinstance(value, nn.Module):
                captured[name] = value.state_dict()
                for attr in ("optimizers", "schedulers"):
                    child = getattr(value, attr, None)
                    if isinstance(child, (list, tuple)) and child:
                        captured[f"{name}.{attr}"] = [obj.state_dict() for obj in child]
            elif (
                isinstance(value, (list, tuple))
                and value
                and all(isinstance(v, nn.Module) for v in value)
            ):
                captured[name] = [v.state_dict() for v in value]
            elif isinstance(value, torch.optim.Optimizer):
                captured[name] = value.state_dict()
            elif (
                isinstance(value, (list, tuple))
                and value
                and all(isinstance(v, torch.optim.Optimizer) for v in value)
            ):
                captured[name] = [v.state_dict() for v in value]

    started = time.monotonic()
    old_prof = sys.getprofile()
    sys.setprofile(capture)
    try:
        result = module.train(cfg)
    finally:
        sys.setprofile(old_prof)
    if getattr(result, "status", None) != "ok":
        raise RuntimeError(
            f"native baseline returned status={getattr(result,'status',None)}"
        )
    if not captured:
        raise RuntimeError(
            "could not capture native model/optimizer state from pinned trainer"
        )
    run_id = out.name
    from .experiments import atomic_csv, config_hash

    identity = {
        "baseline": baseline,
        "source_commit": UPSTREAM_COMMIT,
        "cfg": cfg,
        "split_seed": seed,
        "validation_fraction": validation_fraction,
    }
    run_hash = config_hash(identity)
    artifact = {
        "baseline": baseline,
        "source_commit": UPSTREAM_COMMIT,
        "config": cfg,
        "config_hash": run_hash,
        "epoch": int(epochs),
        "split": {
            "train_examples": len(train_ids),
            "validation_examples": len(val_ids),
            "validation_fraction": validation_fraction,
            "seed": seed,
        },
        "module_state": captured,
    }
    tmp = out / "native_checkpoint.pt.tmp"
    torch.save(artifact, tmp)
    __import__("os").replace(tmp, out / "native_checkpoint.pt")
    resolved = {
        "run_id": run_id,
        "experiment_config_id": run_hash,
        "config_hash": run_hash,
        "protocol": "native_baseline",
        "dataset": "cifar10",
        "method": baseline,
        "architecture": arch,
        "arch": arch,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": cfg["lr"],
        "optimizer": result.hyperparams.get("optimizer"),
        "source_commit": UPSTREAM_COMMIT,
        "train_examples": len(train_ids),
        "validation_examples": len(val_ids),
        "official_test_evaluated": False,
        "n_params": result.n_params,
        "hyperparameters": result.hyperparams,
    }
    (out / "config_resolved.json").write_text(json.dumps(resolved, indent=2))
    metric_rows = [
        {
            "run_id": run_id,
            "epoch": i + 1,
            "train_loss": (
                result.train_loss_curve[i] if i < len(result.train_loss_curve) else None
            ),
            "val_acc": (
                result.test_acc_curve[i] if i < len(result.test_acc_curve) else None
            ),
            "val_accuracy": (
                result.test_acc_curve[i] if i < len(result.test_acc_curve) else None
            ),
            "val_loss": None,
            "official_test_evaluated": False,
        }
        for i in range(int(epochs))
    ]
    atomic_csv(out / "training.csv", metric_rows, ("run_id", "epoch"))
    payload = {
        "baseline": baseline,
        "source_commit": UPSTREAM_COMMIT,
        "status": "ok",
        "config_hash": run_hash,
        "device": str(device),
        "arch": arch,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "runtime_sec": time.monotonic() - started,
        "train_examples": len(train_ids),
        "validation_examples": len(val_ids),
        "official_test_evaluated": False,
        "validation_accuracy_final": result.test_acc_final,
        "validation_accuracy_best": result.test_acc_best,
        "validation_accuracy_curve": result.test_acc_curve,
        "train_loss_curve": result.train_loss_curve,
        "parameters": result.n_params,
        "hyperparams": result.hyperparams,
        "checkpoint": "native_checkpoint.pt",
        "captured_state_keys": sorted(captured),
    }
    (out / "native_result.json").write_text(json.dumps(payload, indent=2))
    return payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--baseline",
        choices=[
            "deeperforward",
            "bp",
            "vanilla_ffa",
            "symba",
            "layer_collab",
            "lpredsim",
            "ce_bp",
            "vanilla_ffa_native",
        ],
        required=True,
    )
    p.add_argument("--source-root", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--devices")
    p.add_argument("--data-root")
    p.add_argument("--out")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arch", default="cnn3")
    p.add_argument("--max-hours", type=float)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.baseline == "deeperforward" and a.data_root and a.out:
        result = run_deeper_training(
            a.source_root,
            a.data_root,
            a.out,
            (a.devices.split(",") if a.devices else (a.device,)),
            a.epochs,
            a.batch_size,
            a.seed,
            a.arch,
            a.resume,
            a.max_hours,
        )
    elif a.baseline == "deeperforward":
        result = run_deeper_smoke(a.source_root, a.device)
    elif a.data_root and a.out:
        result = run_upstream_training(
            a.source_root,
            a.baseline,
            a.data_root,
            a.out,
            a.device,
            a.epochs,
            a.batch_size,
            a.seed,
            a.arch,
        )
    else:
        result = run_upstream_smoke(a.source_root, a.baseline, a.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
