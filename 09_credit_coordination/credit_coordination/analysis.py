"""Recompute theory diagnostics from completed checkpoints without training."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .cnn_v2 import RankingCNN
from .datasets_v2 import (
    DatasetSpec,
    DecodedCIFARDataset,
    TinyImageNetDataset,
    torchvision_cifar,
    make_probe_bank,
    stratified_split,
)
from .diagnostics import aggregate_diagnostics, grouped_cnn_diagnostics
from .experiments import (
    checkpoint_config_hash,
    config_hash,
    dataset as load_mlp_datasets,
)
from .interventions import (
    evaluate_matched_steps,
    gradients_for_task_and_local,
    metric_interventions,
)
from .models import TheoryResidualMLP
from .objectives import pair_loss


def _load_cnn_fixture(config):
    name = config["dataset"]
    if name == "synthetic":
        if config.get("protocol") != "smoke":
            raise ValueError("synthetic checkpoint analysis is smoke-only")
        generator = torch.Generator().manual_seed(int(config["seed"]))
        count = int(config.get("examples", 40))
        classes = int(config.get("classes", 10))
        images = torch.randn(count, 3, 16, 16, generator=generator)
        labels = (torch.arange(count) % classes).tolist()
        sample_ids = list(range(count))
        full = torch.utils.data.TensorDataset(images, torch.tensor(labels))
    elif name in ("cifar10", "cifar100"):
        full = DecodedCIFARDataset(
            torchvision_cifar(name, config.get("data_root"), train=True)
        )
        labels = full.targets
        sample_ids = full.sample_ids
    elif name == "tiny_imagenet":
        full = TinyImageNetDataset(
            config.get("data_root"), split="train", expected_classes=200, image_size=64
        )
        labels = full.targets
        sample_ids = full.sample_ids
    else:
        raise ValueError(f"unsupported checkpoint dataset: {name}")
    train_ids, validation_ids = stratified_split(
        labels, int(config["seed"]), float(config.get("validation_fraction", 0.1))
    )
    probe = config.get("diagnostic_probe_bank")
    if not probe:
        classes = int(
            config.get(
                "class_count",
                config.get(
                    "classes",
                    (
                        200
                        if name == "tiny_imagenet"
                        else (10 if name == "cifar10" else 100)
                    ),
                ),
            )
        )
        image_size = (
            64 if name == "tiny_imagenet" else (16 if name == "synthetic" else 32)
        )
        per_class = int(config.get("diagnostic_per_class", 1))
        probe = make_probe_bank(
            [labels[index] for index in validation_ids],
            [sample_ids[index] for index in validation_ids],
            DatasetSpec(name, classes, 3, image_size, per_class),
            int(config["seed"]) + 101,
            batches=1,
            per_class=per_class,
        )
    sample_to_index = {sample_id: index for index, sample_id in enumerate(sample_ids)}
    record = probe[0]
    indices = [sample_to_index[sample_id] for sample_id in record["sample_ids"]]
    batch = [full[index] for index in indices]
    images = torch.stack([item[0] for item in batch])
    labels_batch = torch.tensor([int(item[1]) for item in batch])
    negatives = torch.tensor(record["negative_labels"], dtype=torch.long)
    import hashlib

    return (
        images,
        labels_batch,
        negatives,
        {
            **record,
            "split_fingerprint": {
                "train_index_sha256": hashlib.sha256(
                    json.dumps(train_ids).encode()
                ).hexdigest(),
                "validation_index_sha256": hashlib.sha256(
                    json.dumps(validation_ids).encode()
                ).hexdigest(),
            },
        },
    )


def _load_mlp_fixture(config):
    dataset_config = {**config.get("experiment_config", {}), **config}
    _train, validation = load_mlp_datasets(dataset_config, int(config["seed"]))
    sample_ids = config.get("diagnostic_sample_ids")
    negatives = config.get("diagnostic_negative_labels")
    if not sample_ids or not negatives or len(sample_ids) != len(negatives):
        raise ValueError(
            "checkpoint is missing its fixed MLP diagnostic probe metadata"
        )
    index_by_id = {
        sample_id: index for index, sample_id in enumerate(validation.sample_ids)
    }
    indices = [index_by_id[sample_id] for sample_id in sample_ids]
    batch = [validation[index] for index in indices]
    images = torch.stack([item[0] for item in batch])
    labels = torch.tensor([int(item[1]) for item in batch])
    return (
        images,
        labels,
        torch.tensor(negatives, dtype=torch.long),
        {
            "sample_ids": sample_ids,
            "negative_labels": negatives,
        },
    )


def analyze_checkpoint(
    checkpoint,
    out,
    *,
    data_root=None,
    device="cpu",
    e3=True,
    e6=False,
    e7=False,
):
    checkpoint_path = Path(checkpoint)
    run_directory = (
        checkpoint_path.parent.parent
        if checkpoint_path.parent.name == "checkpoints"
        else checkpoint_path.parent
    )
    status_path = run_directory / "status.json"
    if not status_path.is_file():
        raise ValueError("checkpoint analysis requires its run status file")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    resolved_config = state.get("resolved_config", state.get("config"))
    raw_config = state.get("config")
    config = {**(raw_config or {}), **(resolved_config or {})}
    if not isinstance(config, dict):
        raise ValueError("checkpoint has no resolved configuration")
    saved_hash = state.get("config_hash")
    hash_config = raw_config if isinstance(raw_config, dict) else resolved_config
    expected_hash = checkpoint_config_hash(hash_config)
    legacy_hash = config_hash(hash_config)
    hash_version = int(state.get("checkpoint_hash_version", 1))
    if (
        saved_hash != expected_hash
        and not (hash_version < 2 and saved_hash == legacy_hash)
    ) or (
        status.get("config_hash") != saved_hash
        and not (hash_version < 2 and status.get("config_hash") is None)
    ):
        raise ValueError("checkpoint/config/status identity validation failed")
    if state.get("class_count") is not None and int(state["class_count"]) != int(
        config.get("class_count", config.get("classes", 10))
    ):
        raise ValueError("checkpoint class-count metadata mismatch")
    if (
        config.get("architecture")
        and hash_version >= 2
        and not state.get("diagnostic_probe_bank")
    ):
        raise ValueError("CNN checkpoint is missing its exact diagnostic probes")
    if status.get("status") != "ok":
        raise ValueError("checkpoint analysis requires a completed successful run")
    completed = int(status.get("completed_epochs", -1))
    saved_epoch = int(state.get("epoch", -1))
    retained = {int(value) for value in status.get("retained_checkpoint_epochs", [])}
    is_latest = saved_epoch == completed and checkpoint_path.name == "checkpoint.pt"
    is_retained = (
        saved_epoch in retained
        and saved_epoch <= completed
        and checkpoint_path.parent.name == "checkpoints"
    )
    if completed < int(config.get("epochs", 0)) or not (is_latest or is_retained):
        raise ValueError("checkpoint epoch does not match completed run status")
    if data_root is not None:
        config["data_root"] = str(data_root)
    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA analysis requested but unavailable")
    selected_device = torch.device(device)

    if config.get("architecture"):
        images, labels, negatives, probe = _load_cnn_fixture(config)
        saved_split = state.get("split_fingerprint")
        if saved_split is not None and saved_split != probe.get("split_fingerprint"):
            raise ValueError(
                "checkpoint training/validation split fingerprint mismatch"
            )
        classes = int(
            config.get(
                "class_count",
                config.get(
                    "classes",
                    (
                        200
                        if config["dataset"] == "tiny_imagenet"
                        else (10 if config["dataset"] == "cifar10" else 100)
                    ),
                ),
            )
        )
        model = RankingCNN(
            config["architecture"],
            classes=classes,
            width_multiplier=float(config.get("width_multiplier", 1.0)),
            residual_blocks=int(config.get("residual_blocks", 6)),
        )
        method = config["method"]
        depth = len(model.blocks)
        local_kind = "threshold" if method == "threshold_ffa" else "ranking"
        if int(config.get("horizon", 1)) != 1 and (e6 or e7):
            raise ValueError(
                "matched-step interventions are defined only for horizon-one CNN checkpoints"
            )
    else:
        images, labels, negatives, probe = _load_mlp_fixture(config)
        model = TheoryResidualMLP(
            depth=int(config["depth"]),
            width=int(config["width"]),
            norm_placement=config.get("norm_placement", "post_linear"),
            label_embedding_norm=float(config.get("label_embedding_norm", 1.0)),
        )
        method = config["method"]
        depth = int(config["depth"])
        local_kind = "threshold" if method == "threshold_ffa" else "ranking"
    model.load_state_dict(state["model"])
    model.to(selected_device)
    images = images.to(selected_device)
    labels = labels.to(selected_device)
    negatives = negatives.to(selected_device)
    was_training = model.training
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    try:
        model.eval()
        gradient_kind = "actual_bp" if method == "aggregate_bp" else "actual_local"
        if e3 and config.get("architecture") and int(config.get("horizon", 1)) > 1:
            diagnostic = SimpleNamespace(
                **grouped_cnn_diagnostics(
                    model,
                    images,
                    labels,
                    negatives,
                    method=method,
                    threshold=float(config.get("threshold", 2.0)),
                    horizon=int(config["horizon"]),
                    goodness_pairs=int(config.get("goodness_gram_pairs", 0)),
                )
            )
        else:
            diagnostic = (
                aggregate_diagnostics(
                    model,
                    images,
                    labels,
                    negatives,
                    local_kind=local_kind,
                    threshold=float(config.get("threshold", 2.0)),
                    gradient_kind=gradient_kind,
                    goodness_pairs=int(config.get("goodness_gram_pairs", 0)),
                )
                if e3
                else None
            )
        result = {
            "status": "ok",
            "checkpoint": str(checkpoint_path.resolve()),
            "config_hash": saved_hash,
            "epoch": saved_epoch,
            "method": method,
            "diagnostic_sample_ids": probe.get("sample_ids"),
            "negative_labels": probe.get("negative_labels"),
            "e3": None,
            "e6": None,
            "e7": None,
        }
        if diagnostic is not None:
            result["e3"] = {
                "D": diagnostic.D,
                "O": diagnostic.O,
                "CUE": diagnostic.CUE,
                "ELC": diagnostic.ELC,
                "ELC_per_layer": diagnostic.ELC_per_layer,
                "balance_error_scaled": diagnostic.balance_error_scaled,
                "terminal_residual": diagnostic.terminal_residual,
                "gradient_kind": getattr(diagnostic, "gradient_kind", gradient_kind),
                "objective": getattr(
                    diagnostic, "objective", "mean-layer task objective"
                ),
                "balance_reason": getattr(diagnostic, "balance_reason", None),
                "layers": diagnostic.layers,
            }
        if e6 or e7:
            task, blocks, local_gradients, task_gradients, direct_gradients = (
                gradients_for_task_and_local(
                    model,
                    images,
                    labels,
                    negatives,
                    local_kind,
                    float(config.get("threshold", 2.0)),
                    actual_bp=(method == "aggregate_bp"),
                )
            )
            if e6:
                result["e6"] = metric_interventions(
                    [[depth * value for value in block] for block in task_gradients],
                    local_gradients,
                    direct_gradients,
                    depth,
                )
            if e7:

                def task_fn():
                    margins, _, _ = model.margins(images, labels, negatives)
                    return pair_loss(torch.stack(margins).mean(0))

                result["e7"] = evaluate_matched_steps(
                    model,
                    task_fn,
                    blocks,
                    local_gradients,
                    task_gradients,
                    float(config.get("lr", 1e-3)),
                    compute_curvature=bool(config.get("directional_curvature", True)),
                    seed=int(config["seed"]) + completed,
                )
    finally:
        model.train(was_training)
        torch.set_rng_state(cpu_rng)
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        if cuda_rng is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_rng)
    output_path = Path(out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--e3", action="store_true")
    parser.add_argument("--e6", action="store_true")
    parser.add_argument("--e7", action="store_true")
    args = parser.parse_args()
    selected = args.e3 or args.e6 or args.e7
    print(
        json.dumps(
            analyze_checkpoint(
                args.checkpoint,
                args.out,
                data_root=args.data_root,
                device=args.device,
                e3=args.e3 or not selected,
                e6=args.e6,
                e7=args.e7,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
