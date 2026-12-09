"""SGR local-classifier adapter following Yang et al. (ICML 2024), Alg. 1."""

from __future__ import annotations
import json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from .cnn_v2 import RankingCNN
from .datasets_v2 import stratified_split, TinyImageNetDataset, torchvision_cifar
from .experiments import (
    atomic_csv,
    atomic_save,
    config_hash,
    checkpoint_config_hash,
    initialize_cuda_device,
)


class SGRLocalHead(nn.Module):
    """Paper local classifier: one convolution, global pooling, linear logits."""

    def __init__(self, channels, classes):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.fc = nn.Linear(channels, classes)

    def forward(self, x):
        return self.fc(F.adaptive_avg_pool2d(F.relu(self.conv(x)), 1).flatten(1))


def normalized_per_sample(x, eps=1e-12):
    flat = x.flatten(1)
    return flat / flat.norm(dim=1, keepdim=True).clamp_min(eps)


def run(config, out, device="cpu", resume=False, max_hours=None):
    cfg = dict(config)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    run_id = str(cfg.get("run_id", out.name))
    if cfg.get("protocol") != "smoke" and cfg["dataset"] == "synthetic":
        raise ValueError("synthetic SGR data is smoke-only")
    if cfg["dataset"] == "synthetic":
        n = int(cfg.get("examples", 24))
        classes = int(cfg.get("classes", 3))
        g = torch.Generator().manual_seed(int(cfg["seed"]))
        x = torch.randn(n, 3, 16, 16, generator=g)
        y = torch.arange(n) % classes
        full = TensorDataset(x, y)
        labels = y.tolist()
    elif cfg["dataset"] in ("cifar10", "cifar100"):
        from torchvision.transforms import (
            Compose,
            ToTensor,
            Normalize,
            RandomCrop,
            RandomHorizontalFlip,
        )

        name = cfg["dataset"]
        classes = 10 if name == "cifar10" else 100
        full = torchvision_cifar(name, cfg.get("data_root"), train=True)
        labels = full.targets
        mean = (
            (0.4914, 0.4822, 0.4465) if name == "cifar10" else (0.5071, 0.4867, 0.4408)
        )
        std = (
            (0.2470, 0.2435, 0.2616) if name == "cifar10" else (0.2675, 0.2565, 0.2761)
        )
        train_tf = Compose(
            [
                RandomCrop(32, padding=4),
                RandomHorizontalFlip(),
                ToTensor(),
                Normalize(mean, std),
            ]
        )
        val_tf = Compose([ToTensor(), Normalize(mean, std)])
        full.transform = train_tf
        val_full = torchvision_cifar(name, cfg.get("data_root"), train=True)
        val_full.transform = val_tf
    elif cfg["dataset"] == "tiny_imagenet":
        classes = 200
        full = TinyImageNetDataset(
            cfg.get("data_root"), split="train", expected_classes=classes
        )
        labels = full.targets
    else:
        raise ValueError(f"unsupported SGR dataset {cfg['dataset']}")
    tr, va = stratified_split(
        labels, int(cfg["seed"]), float(cfg.get("validation_fraction", 0.1))
    )
    train_gen = torch.Generator().manual_seed(int(cfg["seed"]) + 13)
    train = DataLoader(
        Subset(full, tr),
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        generator=train_gen,
        num_workers=0,
    )
    val = DataLoader(
        Subset(val_full if "val_full" in locals() else full, va),
        batch_size=int(cfg["batch_size"]),
        shuffle=False,
        num_workers=0,
    )
    dev = initialize_cuda_device(device)
    torch.manual_seed(int(cfg["seed"]))
    random.seed(int(cfg["seed"]))
    np.random.seed(int(cfg["seed"]))
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(int(cfg["seed"]))
    model = RankingCNN(
        cfg.get("architecture", "cnn3"),
        classes=classes,
        width_multiplier=float(cfg.get("width_multiplier", 1.0)),
        residual_blocks=int(cfg.get("residual_blocks", 6)),
    ).to(dev)
    channels = []
    for block in model.blocks:
        conv = next(
            (m for m in reversed(list(block.modules())) if isinstance(m, nn.Conv2d)),
            None,
        )
        if conv is None:
            raise ValueError("SGR local block has no convolutional output")
        channels.append(conv.out_channels)
    heads = nn.ModuleList([SGRLocalHead(c, classes) for c in channels]).to(dev)
    lr = float(cfg.get("lr", 0.1))
    momentum = float(cfg.get("momentum", 0.9))
    weight_decay = float(cfg.get("weight_decay", 5e-4))
    lam = float(cfg.get("sgr_lambda", 1.0))
    params = [
        [
            *(model.stem.parameters() if i == 0 and hasattr(model, "stem") else []),
            *block.parameters(),
            *head.parameters(),
        ]
        for i, (block, head) in enumerate(zip(model.blocks, heads))
    ]
    opts = [
        torch.optim.SGD(p, lr=lr, momentum=momentum, weight_decay=weight_decay)
        for p in params
    ]
    sched = [
        torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=int(cfg["epochs"]))
        for o in opts
    ]
    resolved = {
        **cfg,
        "run_id": run_id,
        "method": "sgr",
        "experiment_config_id": config_hash(cfg),
        "method_provenance": "Yang et al., ICML 2024, Algorithm 1 / Eq. (5)-(6)",
        "objective": "per-block CE + lambda * MSE(normalized neighboring input gradients)",
        "sgr_lambda": lam,
        "optimizer": "per-block SGD(momentum=0.9, weight_decay=5e-4), cosine schedule",
        "classes": classes,
        "train_examples": len(tr),
        "validation_examples": len(va),
        "official_test_evaluated": False,
        "parameter_count": sum(p.numel() for p in model.parameters())
        + sum(p.numel() for p in heads.parameters()),
        "decomposition": "not applicable: native local CE heads and reconciliation objective do not share paired-goodness direct-credit partition",
    }
    (out / "config_resolved.json").write_text(json.dumps(resolved, indent=2))
    key = checkpoint_config_hash(resolved)
    cp = out / "checkpoint.pt"
    rows = []
    start = 0
    if resume and cp.exists():
        state = torch.load(cp, map_location="cpu", weights_only=False)
        if state["config_hash"] != key:
            raise ValueError("SGR checkpoint configuration mismatch")
        model.load_state_dict(state["model"])
        heads.load_state_dict(state["heads"])
        for o, s in zip(opts, state["optimizers"]):
            o.load_state_dict(s)
        for sch, s in zip(sched, state["schedulers"]):
            sch.load_state_dict(s)
        start = int(state["epoch"]) + 1
        rows = state["rows"]
        train_gen.set_state(state["loader_rng"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        if dev.type == "cuda":
            if (
                state["cuda_rng"] is None
                or len(state["cuda_rng"]) != torch.cuda.device_count()
            ):
                raise RuntimeError("SGR CUDA RNG state mismatch")
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    if not rows:
        with torch.inference_mode():
            correct = seen = 0
            for vx, vy in val:
                vx = vx.to(dev)
                vy = vy.to(dev)
                h = model.stem(vx) if hasattr(model, "stem") else vx
                for block in model.blocks:
                    h = block(h)
                correct += int((heads[-1](h).argmax(1) == vy).sum())
                seen += len(vy)
        rows.append(
            {
                "run_id": run_id,
                "epoch": 0,
                "train_loss": None,
                "val_acc": correct / max(seen, 1),
                "validation_accuracy": correct / max(seen, 1),
                "validation_examples": seen,
                "sgr_loss": None,
                "official_test_evaluated": False,
            }
        )
    began = time.monotonic()
    run_status = "ok"
    for epoch in range(start, int(cfg["epochs"])):
        model.train()
        heads.train()
        loss_total = sgr_total = batches = 0.0
        for x, y in train:
            x = x.to(dev)
            y = y.to(dev)
            h = model.stem(x) if hasattr(model, "stem") else x
            delta_pre = None
            batch_losses = []
            batch_sgr = []
            for i, (block, head, opt) in enumerate(zip(model.blocks, heads, opts)):
                inp = h.detach().requires_grad_(True)
                out_i = block(inp)
                cls = F.cross_entropy(head(out_i), y)
                if i == 0:
                    delta_pre = torch.autograd.grad(cls, out_i, retain_graph=True)[
                        0
                    ].detach()
                    objective = cls
                    sgr_value = cls.detach() * 0
                else:
                    delta_now = torch.autograd.grad(
                        cls, inp, retain_graph=True, create_graph=True
                    )[0]
                    reconc = F.mse_loss(
                        normalized_per_sample(delta_now),
                        normalized_per_sample(delta_pre),
                    )
                    objective = cls + lam * reconc
                    sgr_value = reconc.detach()
                    delta_pre = torch.autograd.grad(cls, out_i, retain_graph=True)[
                        0
                    ].detach()
                opt.zero_grad(set_to_none=True)
                objective.backward()
                opt.step()
                batch_losses.append(cls.detach())
                batch_sgr.append(sgr_value)
                h = out_i.detach()
            loss_total += float(torch.stack(batch_losses).mean())
            sgr_total += float(torch.stack(batch_sgr).mean())
            batches += 1
        for sch in sched:
            sch.step()
        model.eval()
        heads.eval()
        correct = seen = 0
        with torch.inference_mode():
            for vx, vy in val:
                vx = vx.to(dev)
                vy = vy.to(dev)
                h = model.stem(vx) if hasattr(model, "stem") else vx
                for block in model.blocks:
                    h = block(h)
                correct += int((heads[-1](h).argmax(1) == vy).sum())
                seen += len(vy)
        rows[:] = [r for r in rows if int(r["epoch"]) != epoch + 1]
        rows.append(
            {
                "run_id": run_id,
                "epoch": epoch + 1,
                "train_loss": loss_total / max(batches, 1),
                "val_acc": correct / max(seen, 1),
                "validation_accuracy": correct / max(seen, 1),
                "validation_examples": seen,
                "sgr_loss": sgr_total / max(batches, 1),
                "official_test_evaluated": False,
            }
        )
        atomic_csv(out / "training.csv", rows, ("run_id", "epoch"))
        atomic_save(
            {
                "model": model.state_dict(),
                "heads": heads.state_dict(),
                "optimizers": [o.state_dict() for o in opts],
                "schedulers": [s.state_dict() for s in sched],
                "epoch": epoch + 1,
                "config_hash": key,
                "checkpoint_hash_version": 2,
                "resolved_config": resolved,
                "rows": rows,
                "loader_rng": train_gen.get_state(),
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "cuda_rng": (
                    torch.cuda.get_rng_state_all() if dev.type == "cuda" else None
                ),
            },
            cp,
        )
        if (
            epoch + 1 < int(cfg["epochs"])
            and max_hours is not None
            and max_hours * 3600 - (time.monotonic() - began) < 120
        ):
            run_status = "pending_budget"
            break
    result = {
        "run_id": run_id,
        "status": run_status,
        "completed_epochs": max((int(r["epoch"]) for r in rows), default=0),
        "architecture": cfg.get("architecture", "cnn3"),
        "parameter_count": resolved["parameter_count"],
        "config_hash": key,
        "official_test_evaluated": False,
        "peak_cuda_bytes": (
            torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None
        ),
    }
    (out / "status.json").write_text(json.dumps(result, indent=2))
    return result
