"""Runnable objective-matched CNN path; independent of the legacy MLP runner."""

from __future__ import annotations
import argparse, json, random, time
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, Subset
from .cnn_v2 import RankingCNN
from .datasets_v2 import (
    stratified_split,
    make_probe_bank,
    DatasetSpec,
    TinyImageNetDataset,
    torchvision_cifar,
    DecodedCIFARDataset,
)
from .experiments import (
    uniform_wrong_labels,
    atomic_save,
    atomic_csv,
    config_hash,
    checkpoint_config_hash,
    initialize_cuda_device,
)
from .diagnostics import aggregate_diagnostics, grouped_cnn_diagnostics
from .spectral_v2 import spectral_optimizer_step
from .interventions import (
    gradients_for_task_and_local,
    evaluate_matched_steps,
    metric_interventions,
)
from .objectives import local_kind_for, pair_loss

_COORDINATION_KEYS = (
    "O_direct",
    "CUE_direct",
    "mismatch_norm_ratio",
    "layer_cos_min",
    "frac_layers_negative_cos",
    "negative_budget_share",
)


def _coordination_fields(diag):
    """Grouped-horizon diagnostics have no balance decomposition: keep the keys, null values."""
    if hasattr(diag, "coordination_fields"):
        return diag.coordination_fields()
    return {key: getattr(diag, key, None) for key in _COORDINATION_KEYS}


def run(config, out, device="cpu", resume=False, max_hours=None):
    cfg = dict(config)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    run_id = str(cfg.get("run_id", out.name))
    if cfg["method"] not in (
        "ranking_ffa",
        "threshold_ffa",
        "aggregate_bp",
        "direct_ffa",
    ):
        raise ValueError("unknown method")
    if cfg["dataset"] == "synthetic":
        if cfg.get("protocol") != "smoke":
            raise ValueError("synthetic is restricted to smoke")
        gen = torch.Generator().manual_seed(cfg["seed"])
        classes = int(cfg.get("classes", 10))
        count = int(cfg.get("examples", 40))
        x = torch.randn(count, 3, 16, 16, generator=gen)
        y = torch.arange(count) % classes
        full = TensorDataset(x, y)
        labels = y.tolist()
    elif cfg["dataset"] in ("cifar10", "cifar100"):
        classes = 10 if cfg["dataset"] == "cifar10" else 100
        full = DecodedCIFARDataset(
            torchvision_cifar(cfg["dataset"], cfg.get("data_root"), train=True)
        )
        labels = full.targets
    elif cfg["dataset"] == "tiny_imagenet":
        classes = 200
        full = TinyImageNetDataset(
            cfg.get("data_root"), split="train", expected_classes=classes, image_size=64
        )
        labels = full.targets
    else:
        raise ValueError("unsupported dataset")
    train_ids, val_ids = stratified_split(
        labels, cfg["seed"], float(cfg.get("validation_fraction", 0.1))
    )
    sample_ids = getattr(full, "sample_ids", list(range(len(labels))))
    probe_count = int(
        cfg.get(
            "diagnostic_per_class",
            1 if cfg.get("protocol") == "smoke" else 20,
        )
    )
    probe_batches = int(
        cfg.get(
            "diagnostic_probe_batches",
            1 if cfg.get("protocol") == "smoke" else 4,
        )
    )
    image_size = (
        64
        if cfg["dataset"] == "tiny_imagenet"
        else (32 if cfg["dataset"].startswith("cifar") else 16)
    )
    probes = make_probe_bank(
        [labels[i] for i in val_ids],
        [sample_ids[i] for i in val_ids],
        DatasetSpec(cfg["dataset"], classes, 3, image_size, probe_count),
        cfg["seed"] + 101,
        batches=probe_batches,
        per_class=probe_count,
    )
    (out / "diagnostic_samples.json").write_text(json.dumps(probes, indent=2))
    train = DataLoader(
        Subset(full, train_ids),
        batch_size=cfg["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(cfg["seed"] + 1),
    )
    val = DataLoader(Subset(full, val_ids), batch_size=cfg["batch_size"], shuffle=False)
    validation_labels = torch.tensor([int(labels[index]) for index in val_ids])
    validation_negatives = uniform_wrong_labels(
        validation_labels,
        classes,
        torch.Generator().manual_seed(int(cfg["seed"]) + 271),
    )
    device = initialize_cuda_device(device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(cfg["seed"]))
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model = RankingCNN(
        cfg["architecture"],
        classes=classes,
        width_multiplier=float(cfg.get("width_multiplier", 1.0)),
        residual_blocks=int(cfg.get("residual_blocks", 6)),
    ).to(device)
    parameter_count = sum(p.numel() for p in model.parameters())
    key = checkpoint_config_hash(cfg)
    resolved = {
        **cfg,
        "run_id": run_id,
        "experiment_config_id": key,
        "resolved_architecture": cfg["architecture"],
        "parameter_count": parameter_count,
        "class_count": classes,
        "objective": "CNN mean-layer ranking / threshold adaptation",
        "optimizer": "SGD",
        "train_examples": len(train_ids),
        "validation_examples": len(val_ids),
        "train_index_sha256": __import__("hashlib")
        .sha256(json.dumps(train_ids).encode())
        .hexdigest(),
        "validation_index_sha256": __import__("hashlib")
        .sha256(json.dumps(val_ids).encode())
        .hexdigest(),
        "diagnostic_probe_bank": probes,
        "validation_negative_labels": validation_negatives.tolist(),
        "threshold_calibration_policy": "fixed_requested",
        "threshold_policy": "fixed_requested",
        "threshold_value": float(cfg.get("threshold", 2.0)),
        "checkpoint_hash_version": 2,
        "heldout_evaluation": "separate explicit final_evaluation command",
    }
    (out / "config_resolved.json").write_text(json.dumps(resolved, indent=2))
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"])
    checkpoint = out / "checkpoint.pt"
    start = 0
    rows = []
    credit = []
    steps = []
    intervention_rows = []
    spectral_rows = []
    layer_rows = []
    if resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["config_hash"] != key:
            raise ValueError("resume configuration mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["epoch"]
        torch.set_rng_state(state["torch_rng"])
        train.generator.set_state(state["loader_rng"])
        if device.type == "cuda":
            if (
                state.get("cuda_rng") is None
                or len(state["cuda_rng"]) != torch.cuda.device_count()
            ):
                raise RuntimeError(
                    "checkpoint CUDA RNG state is incompatible with this runtime"
                )
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        elif state.get("cuda_rng") is not None:
            raise RuntimeError(
                "checkpoint contains CUDA RNG state but CPU was selected"
            )
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        rows = state["rows"]
        credit = state.get("credit", [])
        steps = state.get("steps", [])
        intervention_rows = state.get("interventions", [])
        spectral_rows = state.get("spectral", [])
        layer_rows = state.get("layers", [])
    validation_epochs = set(int(value) for value in cfg.get("validation_epochs", []))
    validation_every = int(cfg.get("validation_every", 5))
    if validation_every < 1:
        raise ValueError("validation_every must be positive")
    if not cfg.get("validation_epochs"):
        validation_epochs = {
            0,
            1,
            5,
            10,
            *range(0, int(cfg["epochs"]) + 1, validation_every),
        }
    validation_epochs.add(int(cfg["epochs"]))
    diagnostic_epochs = set(int(value) for value in cfg.get("diagnostic_epochs", []))
    diagnostic_every = int(cfg.get("diagnostic_every", 20))
    if diagnostic_every < 1:
        raise ValueError("diagnostic_every must be positive")
    if not cfg.get("diagnostic_epochs"):
        diagnostic_epochs = {
            0,
            1,
            5,
            10,
            20,
            *range(0, int(cfg["epochs"]) + 1, diagnostic_every),
        }
    diagnostic_epochs.add(int(cfg["epochs"]))
    retained_epochs = {
        int(value) for value in cfg.get("retained_checkpoint_epochs", [])
    }
    if not cfg.get("retained_checkpoint_epochs"):
        retained_epochs = {0, 1, 5, 10, 20, *range(20, int(cfg["epochs"]) + 1, 20)}
    retained_epochs.add(int(cfg["epochs"]))
    retained_epochs &= set(range(0, int(cfg["epochs"]) + 1))

    local_kind = local_kind_for(cfg["method"])
    is_bp = cfg["method"] == "aggregate_bp"
    horizon = int(cfg.get("horizon", 1))

    def diagnose(px, py, pn, goodness_pairs):
        if is_bp or horizon == 1:
            result = aggregate_diagnostics(
                model,
                px,
                py,
                pn,
                local_kind=local_kind,
                threshold=float(cfg.get("threshold", 2.0)),
                gradient_kind="actual_bp" if is_bp else "actual_local",
                goodness_pairs=goodness_pairs,
            )
            strict = None
            if is_bp:
                strict = aggregate_diagnostics(
                    model,
                    px,
                    py,
                    pn,
                    local_kind=local_kind,
                    threshold=float(cfg.get("threshold", 2.0)),
                    gradient_kind="actual_local",
                    goodness_pairs=0,
                )
            return result, strict
        values = grouped_cnn_diagnostics(
            model,
            px,
            py,
            pn,
            method=cfg["method"],
            threshold=float(cfg.get("threshold", 2.0)),
            horizon=horizon,
            goodness_pairs=goodness_pairs,
        )
        return SimpleNamespace(**values), None

    def persist(epoch, train_loss):
        model.eval()
        validation = {
            "val_acc": None,
            "val_accuracy": None,
            "val_loss": None,
            "validation_examples": 0,
            "validation_pair_loss": None,
            "candidate_cross_entropy": None,
        }
        if epoch in validation_epochs:
            correct = torch.zeros((), dtype=torch.int64, device=device)
            candidate_loss_sum = torch.zeros((), dtype=torch.float64, device=device)
            pair_loss_sum = torch.zeros((), dtype=torch.float64, device=device)
            seen = offset = 0
            with torch.no_grad():
                for vx, vy in val:
                    vx = vx.to(device)
                    vy = vy.to(device)
                    scores = model.candidate_scores(
                        vx, int(cfg.get("candidate_chunk", 10))
                    )
                    correct.add_((scores.argmax(1) == vy).sum())
                    candidate_loss_sum.add_(
                        F.cross_entropy(scores, vy).to(torch.float64) * len(vy)
                    )
                    negative = validation_negatives[offset : offset + len(vy)].to(
                        device
                    )
                    offset += len(vy)
                    margins, _, _ = model.margins(vx, vy, negative)
                    pair_task = pair_loss(torch.stack(margins).mean(0))
                    pair_loss_sum.add_(pair_task.to(torch.float64) * len(vy))
                    seen += len(vy)
            correct_count = int(correct.cpu())
            candidate_loss = float(candidate_loss_sum.cpu()) / seen if seen else None
            pair_validation_loss = float(pair_loss_sum.cpu()) / seen if seen else None
            validation = {
                "val_acc": correct_count / seen if seen else None,
                "val_accuracy": correct_count / seen if seen else None,
                "val_loss": candidate_loss,
                "validation_examples": seen,
                "validation_pair_loss": pair_validation_loss,
                "candidate_cross_entropy": candidate_loss,
            }
        rows[:] = [r for r in rows if int(r["epoch"]) != epoch]
        rows.append(
            {
                "run_id": run_id,
                "epoch": epoch,
                "train_loss": train_loss,
                **validation,
                "official_test_evaluated": False,
            }
        )
        if epoch in diagnostic_epochs:
            probe = probes[0]
            index_by_id = {sample_ids[i]: i for i in range(len(sample_ids))}
            indices = [index_by_id[sid] for sid in probe["sample_ids"]]
            batch = next(
                iter(DataLoader(Subset(full, indices), batch_size=len(indices)))
            )
            px, py = batch[0].to(device), batch[1].to(device)
            pn = torch.tensor(probe["negative_labels"], device=device)
            diag, strict_diag = diagnose(
                px, py, pn, int(cfg.get("goodness_gram_pairs", 0))
            )
            tolerance = float(cfg.get("diagnostic_balance_tolerance", 1e-7))
            if diag.balance_error_scaled is not None and (
                not np.isfinite(diag.balance_error_scaled)
                or diag.balance_error_scaled > tolerance
            ):
                raise RuntimeError(
                    f"diagnostic balance tolerance failed: {diag.balance_error_scaled} > {tolerance}"
                )
            credit[:] = [r for r in credit if int(r["epoch"]) != epoch]
            layer_rows[:] = [r for r in layer_rows if int(r["epoch"]) != epoch]
            for layer in diag.layers:
                layer_rows.append(
                    {"run_id": run_id, "epoch": epoch, "probe_id": 0, **layer}
                )
            if strict_diag is not None:
                for layer in strict_diag.layers:
                    layer_rows.append(
                        {
                            "run_id": run_id,
                            "epoch": epoch,
                            "probe_id": 0,
                            "gradient_kind": "strict_local_counterfactual",
                            **layer,
                        }
                    )
            credit.append(
                {
                    "run_id": run_id,
                    "epoch": epoch,
                    "probe_id": 0,
                    "D": diag.D,
                    "O": diag.O,
                    "CUE": diag.CUE,
                    **_coordination_fields(diag),
                    "B": diag.B,
                    "Q": diag.Q,
                    "V": diag.V,
                    "X": diag.X,
                    "B_over_O": (
                        diag.B / diag.O if diag.B is not None and diag.O else None
                    ),
                    "Q_over_O": (
                        diag.Q / diag.O if diag.Q is not None and diag.O else None
                    ),
                    "V_over_O": (
                        diag.V / diag.O if diag.V is not None and diag.O else None
                    ),
                    "X_over_O": (
                        diag.X / diag.O if diag.X is not None and diag.O else None
                    ),
                    "D_per_layer": diag.D / len(model.blocks),
                    "O_per_layer": diag.O / len(model.blocks),
                    "ELC": diag.ELC,
                    "ELC_per_layer": diag.ELC_per_layer,
                    "balance_error_scaled": diag.balance_error_scaled,
                    "terminal_residual": diag.terminal_residual,
                    "balance_reason": getattr(diag, "balance_reason", None),
                    "valid": diag.valid,
                    "invalid_reason": diag.invalid_reason,
                    "negative_labels": json.dumps(probe["negative_labels"]),
                    "diagnostic_sample_ids": json.dumps(probe["sample_ids"]),
                    "actual_bp_CUE": diag.CUE if is_bp else None,
                    "strict_counterfactual_CUE": (
                        strict_diag.CUE if strict_diag else None
                    ),
                    "strict_counterfactual_ELC": (
                        strict_diag.ELC if strict_diag else None
                    ),
                    "diagnostic_status": "ok",
                    "gradient_kind": getattr(
                        diag, "gradient_kind", "actual_bp" if is_bp else "actual_local"
                    ),
                    "objective": getattr(
                        diag, "objective", "mean-layer ranking/threshold"
                    ),
                }
            )
            intervention_epochs = set(
                int(v)
                for v in cfg.get("intervention_epochs", [1, 5, int(cfg["epochs"])])
            )
            if cfg.get("run_matched_norm", False) and epoch in intervention_epochs:
                task, blocks, local_g, task_b, direct_d = gradients_for_task_and_local(
                    model,
                    px,
                    py,
                    pn,
                    local_kind,
                    float(cfg.get("threshold", 2.0)),
                    actual_bp=is_bp,
                )

                def task_fn():
                    margins, _, _ = model.margins(px, py, pn)
                    return pair_loss(torch.stack(margins).mean(0))

                evaluated = evaluate_matched_steps(
                    model,
                    task_fn,
                    blocks,
                    local_g,
                    task_b,
                    float(cfg["lr"]),
                    compute_curvature=bool(cfg.get("directional_curvature", True)),
                    seed=int(cfg["seed"]) + epoch,
                )
                steps[:] = [r for r in steps if int(r["epoch"]) != epoch]
                steps.extend(
                    {
                        "run_id": run_id,
                        "epoch": epoch,
                        "seed": cfg["seed"],
                        "method": cfg["method"],
                        **v,
                    }
                    for v in evaluated
                )
                weighted = metric_interventions(
                    [[len(model.blocks) * q for q in block] for block in task_b],
                    local_g,
                    direct_d,
                    len(model.blocks),
                )
                intervention_rows[:] = [
                    r for r in intervention_rows if int(r["epoch"]) != epoch
                ]
                intervention_rows.extend(
                    {
                        "run_id": run_id,
                        "epoch": epoch,
                        "seed": cfg["seed"],
                        "method": cfg["method"],
                        **v,
                    }
                    for v in weighted
                )
            for probe_id, extra_probe in enumerate(probes[1:], start=1):
                extra_indices = [index_by_id[sid] for sid in extra_probe["sample_ids"]]
                extra_batch = next(
                    iter(
                        DataLoader(
                            Subset(full, extra_indices),
                            batch_size=len(extra_indices),
                        )
                    )
                )
                extra_x = extra_batch[0].to(device)
                extra_y = extra_batch[1].to(device)
                extra_negative = torch.tensor(
                    extra_probe["negative_labels"], device=device
                )
                extra_diag, extra_strict = diagnose(
                    extra_x,
                    extra_y,
                    extra_negative,
                    int(cfg.get("goodness_gram_pairs", 0)),
                )
                if extra_diag.balance_error_scaled is not None and (
                    not np.isfinite(extra_diag.balance_error_scaled)
                    or extra_diag.balance_error_scaled > tolerance
                ):
                    raise RuntimeError(
                        "diagnostic balance tolerance failed for "
                        f"probe {probe_id}: {extra_diag.balance_error_scaled} > {tolerance}"
                    )
                for layer in extra_diag.layers:
                    layer_rows.append(
                        {
                            "run_id": run_id,
                            "epoch": epoch,
                            "probe_id": probe_id,
                            **layer,
                        }
                    )
                if extra_strict is not None:
                    for layer in extra_strict.layers:
                        layer_rows.append(
                            {
                                "run_id": run_id,
                                "epoch": epoch,
                                "probe_id": probe_id,
                                "gradient_kind": "strict_local_counterfactual",
                                **layer,
                            }
                        )
                extra_row = {
                    **credit[0],
                    "epoch": epoch,
                    "probe_id": probe_id,
                    "D": extra_diag.D,
                    "O": extra_diag.O,
                    "CUE": extra_diag.CUE,
                    **_coordination_fields(extra_diag),
                    "B": extra_diag.B,
                    "Q": extra_diag.Q,
                    "V": extra_diag.V,
                    "X": extra_diag.X,
                    "B_over_O": (
                        extra_diag.B / extra_diag.O
                        if extra_diag.B is not None and extra_diag.O
                        else None
                    ),
                    "Q_over_O": (
                        extra_diag.Q / extra_diag.O
                        if extra_diag.Q is not None and extra_diag.O
                        else None
                    ),
                    "V_over_O": (
                        extra_diag.V / extra_diag.O
                        if extra_diag.V is not None and extra_diag.O
                        else None
                    ),
                    "X_over_O": (
                        extra_diag.X / extra_diag.O
                        if extra_diag.X is not None and extra_diag.O
                        else None
                    ),
                    "D_per_layer": extra_diag.D / len(model.blocks),
                    "O_per_layer": extra_diag.O / len(model.blocks),
                    "ELC": extra_diag.ELC,
                    "ELC_per_layer": extra_diag.ELC_per_layer,
                    "balance_error_scaled": extra_diag.balance_error_scaled,
                    "terminal_residual": extra_diag.terminal_residual,
                    "balance_reason": getattr(extra_diag, "balance_reason", None),
                    "gradient_kind": getattr(
                        extra_diag,
                        "gradient_kind",
                        "actual_bp" if is_bp else "actual_local",
                    ),
                    "objective": getattr(
                        extra_diag, "objective", "mean-layer ranking/threshold"
                    ),
                    "valid": extra_diag.valid,
                    "invalid_reason": extra_diag.invalid_reason,
                    "negative_labels": json.dumps(extra_probe["negative_labels"]),
                    "diagnostic_sample_ids": json.dumps(extra_probe["sample_ids"]),
                    "actual_bp_CUE": extra_diag.CUE if is_bp else None,
                    "strict_counterfactual_CUE": (
                        extra_strict.CUE if extra_strict else None
                    ),
                    "strict_counterfactual_ELC": (
                        extra_strict.ELC if extra_strict else None
                    ),
                }
                credit.append(extra_row)
        atomic_csv(out / "training.csv", rows, ("run_id", "epoch"))
        atomic_csv(out / "credit.csv", credit, ("run_id", "epoch", "probe_id"))
        atomic_csv(
            out / "layer.csv", layer_rows, ("run_id", "epoch", "probe_id", "layer_id")
        )
        atomic_csv(out / "steps.csv", steps, ("run_id", "epoch", "direction", "alpha"))
        atomic_csv(
            out / "interventions.csv",
            intervention_rows,
            ("run_id", "epoch", "treatment"),
        )
        atomic_csv(
            out / "spectral.csv",
            spectral_rows,
            ("run_id", "epoch", "step", "parameter_index"),
        )
        checkpoint_state = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "epoch": epoch,
            "config": cfg,
            "resolved_config": resolved,
            "config_hash": key,
            "checkpoint_hash_version": 2,
            "rows": rows,
            "credit": credit,
            "steps": steps,
            "interventions": intervention_rows,
            "spectral": spectral_rows,
            "layers": layer_rows,
            "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "loader_rng": train.generator.get_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state_all() if device.type == "cuda" else None
            ),
            "class_count": classes,
            "diagnostic_probe_bank": probes,
            "split_fingerprint": {
                "train_index_sha256": resolved["train_index_sha256"],
                "validation_index_sha256": resolved["validation_index_sha256"],
            },
            "threshold_policy": resolved["threshold_policy"],
            "threshold_value": resolved["threshold_value"],
        }
        atomic_save(checkpoint_state, checkpoint)
        if epoch in retained_epochs:
            retained_dir = out / "checkpoints"
            retained_dir.mkdir(exist_ok=True)
            atomic_save(
                checkpoint_state,
                retained_dir / f"epoch-{epoch:04d}.pt",
            )

    began = time.monotonic()
    run_status = "ok"
    if not (resume and checkpoint.exists()):
        persist(0, None)
    for epoch in range(start + 1, int(cfg["epochs"]) + 1):
        model.train()
        batch_losses = []
        for batch_index, (x, y) in enumerate(train):
            x = x.to(device)
            y = y.to(device)
            neg = uniform_wrong_labels(y, classes)
            opt.zero_grad(set_to_none=True)
            collect_spectral = (
                bool(cfg.get("spectral_diagnostics", False))
                and batch_index == 0
                and epoch in diagnostic_epochs
            )
            task_gradients = None
            physical_blocks = [
                model.block_parameters(index) for index in range(len(model.blocks))
            ]
            if collect_spectral:
                owned_parameters = list(model.parameters())
                buffers = [
                    (buffer, buffer.detach().clone()) for buffer in model.buffers()
                ]
                cpu_rng = torch.get_rng_state()
                cuda_rng = (
                    torch.cuda.get_rng_state_all() if x.device.type == "cuda" else None
                )
                python_rng = random.getstate()
                numpy_rng = np.random.get_state()
                try:
                    task_margins, _, _ = model.margins(x, y, neg)
                    task_objective = pair_loss(torch.stack(task_margins).mean(0))
                    task_gradients = torch.autograd.grad(
                        task_objective, owned_parameters, allow_unused=True
                    )
                finally:
                    with torch.no_grad():
                        for buffer, old_value in buffers:
                            buffer.copy_(old_value)
                    torch.set_rng_state(cpu_rng)
                    if cuda_rng is not None:
                        torch.cuda.set_rng_state_all(cuda_rng)
                    random.setstate(python_rng)
                    np.random.set_state(numpy_rng)
            loss = model.losses(
                x,
                y,
                neg,
                cfg["method"],
                int(cfg.get("horizon", 1)),
                float(cfg.get("threshold", 2.0)),
            )
            loss.backward()
            spectral = spectral_optimizer_step(
                opt,
                model.parameters(),
                float(cfg.get("spectral_rho", 0.0)),
                collect=collect_spectral,
                depth=len(model.blocks),
                task_gradients=(
                    {
                        id(parameter): gradient
                        for parameter, gradient in zip(owned_parameters, task_gradients)
                    }
                    if collect_spectral
                    else None
                ),
                blocks=physical_blocks,
            )
            if spectral is not None:
                spectral_rows[:] = [
                    row
                    for row in spectral_rows
                    if not (
                        int(row["epoch"]) == epoch and int(row["step"]) == batch_index
                    )
                ]
                spectral_rows.append(
                    {
                        "run_id": run_id,
                        "epoch": epoch,
                        "step": batch_index,
                        "raw_D": spectral["raw_D"],
                        "raw_O": spectral["raw_O"],
                        "raw_CUE": spectral["raw_CUE"],
                        "raw_valid": spectral["raw_O"] > 0,
                        "raw_invalid_reason": (
                            None if spectral["raw_O"] > 0 else "zero raw update norm"
                        ),
                        "applied_D": spectral["applied_D"],
                        "applied_O": spectral["applied_O"],
                        "applied_CUE": spectral["applied_CUE"],
                        "applied_valid": spectral["applied_O"] > 0,
                        "applied_invalid_reason": (
                            None
                            if spectral["applied_O"] > 0
                            else "zero applied update norm"
                        ),
                        "spectral_weights": json.dumps(spectral["spectral_weights"]),
                        "spectral_blocks": json.dumps(spectral["block_metrics"]),
                        "raw_cue_reason": spectral["raw_cue_reason"],
                        "applied_cue_reason": spectral["applied_cue_reason"],
                        "precision": spectral["precision"],
                    }
                )
            batch_losses.append(loss.detach())
        train_loss = (
            float(torch.stack(batch_losses).mean().cpu()) if batch_losses else None
        )
        persist(epoch, train_loss)
        if (
            epoch < int(cfg["epochs"])
            and max_hours is not None
            and max_hours * 3600 - (time.monotonic() - began) < 120
        ):
            run_status = "pending_budget"
            break
    completed = max((int(r["epoch"]) for r in rows), default=-1)
    status = {
        "run_id": run_id,
        "status": run_status,
        "completed_epochs": completed,
        "architecture": cfg["architecture"],
        "classes": classes,
        "parameters": parameter_count,
        "config_hash": key,
        "retained_checkpoint_epochs": (
            sorted(
                int(path.stem.removeprefix("epoch-"))
                for path in (out / "checkpoints").glob("epoch-*.pt")
            )
            if (out / "checkpoints").is_dir()
            else []
        ),
        "official_test_evaluated": False,
        "peak_cuda_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
    }
    (out / "status.json").write_text(json.dumps(status, indent=2))
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    print(
        json.dumps(
            run(json.loads(Path(a.config).read_text()), a.out, a.device, a.resume),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
