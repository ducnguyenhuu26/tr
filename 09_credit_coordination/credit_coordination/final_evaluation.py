"""Explicit post-freeze held-out evaluation for registered checkpoints."""

from __future__ import annotations
import argparse
import json
import pickle
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

from .cnn_v2 import RankingCNN
from .datasets_v2 import (
    TinyImageNetDataset,
    torchvision_cifar,
    DecodedCIFARDataset,
    cifar_preprocessing,
    mlp_dataset,
    MLP_DATASETS,
)
from .experiments import (
    config_hash,
    checkpoint_config_hash,
    initialize_cuda_device,
)

DEEPER_COMMIT = "f6f5e481a5fa97f89a73c9de3049f5239117ca35"
NATIVE_COMMIT = "acb343c5b53149ca790b397b68433c18468f000e"


def _native_model(checkpoint, source_root, device):
    """Load a native adapter only after verifying its pinned source tree."""
    from .external_baselines import checked_checkout

    metadata_path = Path(checkpoint).parent / "config_resolved.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("protocol") != "native_baseline":
        raise ValueError("native checkpoint is missing native protocol metadata")
    if metadata.get("source_commit") != NATIVE_COMMIT:
        raise ValueError("native checkpoint metadata has an unexpected source commit")
    if not source_root:
        raise ValueError("native evaluation requires --baseline-source-root")
    root = checked_checkout(source_root, NATIVE_COMMIT)
    source = root / "03_cifar10_unified_benchmark"
    if "algos" in sys.modules or "common" in sys.modules:
        raise RuntimeError(
            "native source has colliding module names; use a fresh worker"
        )

    # Import source definitions before deserializing any checkpoint state.
    sys.path.insert(0, str(source))
    baseline = metadata.get("method")
    arch = metadata.get("arch")
    if baseline == "ce_bp":
        module = __import__("algos.bp", fromlist=["BPModel"])
        model = module.BPModel(arch=arch).to(device)
        output = "logits"
    elif baseline in ("vanilla_ffa_native", "symba"):
        module_name = (
            "strict_local_ffa" if baseline == "vanilla_ffa_native" else "symba"
        )
        module = __import__(f"algos.{module_name}", fromlist=["StrictLocalFFAModel"])
        strict = __import__("algos.strict_local_ffa", fromlist=["StrictLocalFFAModel"])
        model = strict.StrictLocalFFAModel(
            arch=arch,
            lr=float(metadata.get("lr", 0.001)),
            hidden_dim=256,
            trunk_norm="none",
        ).to(device)
        output = "goodness"
    elif baseline == "layer_collab":
        module = __import__("algos.layer_collab", fromlist=["LayerCollabModel"])
        model = module.LayerCollabModel(
            arch=arch, lr=float(metadata.get("lr", 0.001))
        ).to(device)
        output = "goodness"
    elif baseline == "lpredsim":
        import torch.nn as nn

        common = __import__("common", fromlist=["make_conv_blocks", "ConvBlock"])
        module = __import__("algos.nokland_lpredsim", fromlist=["LPredHead"])
        specs = common.make_conv_blocks(arch)
        model = nn.Module()
        model.blocks = nn.ModuleList(
            [common.ConvBlock(spec, use_bn=True) for spec in specs]
        )
        model.heads = nn.ModuleList(
            [module.LPredHead(spec["out_ch"], 10) for spec in specs]
        )
        model = model.to(device)
        output = "lpredsim"
    else:
        raise ValueError(f"unsupported native baseline: {baseline}")

    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        # Older native snapshots include Python/NumPy RNG tuples. The source
        # checkout has already been verified above; allow this legacy format.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    identity = {
        "baseline": state.get("baseline"),
        "source_commit": state.get("source_commit"),
        "cfg": state.get("config"),
        "split_seed": state.get("split", {}).get("seed"),
        "validation_fraction": state.get("split", {}).get("validation_fraction"),
    }
    if state.get("config_hash") != config_hash(identity):
        raise ValueError("native checkpoint configuration hash mismatch")
    if state.get("source_commit") != NATIVE_COMMIT:
        raise ValueError("native checkpoint source commit mismatch")
    if state.get("config_hash") != metadata.get("config_hash"):
        raise ValueError("native checkpoint hash does not match resolved metadata")
    if state.get("baseline") != baseline:
        raise ValueError("native checkpoint method does not match its metadata")
    if state.get("config", {}).get("arch") != arch:
        raise ValueError("native checkpoint architecture does not match its metadata")
    if int(state.get("epoch", -1)) != int(metadata.get("epochs", 0)):
        raise ValueError("native checkpoint epoch does not match its configured budget")

    modules = state["module_state"]
    if baseline == "lpredsim":
        for block, weights in zip(model.blocks, modules["blocks"]):
            block.load_state_dict(weights)
        for head, weights in zip(model.heads, modules["heads"]):
            head.load_state_dict(weights)
    else:
        model.load_state_dict(modules["model"])
    model.eval()
    return model, output, module, metadata, state


def evaluate(
    checkpoint,
    data_root,
    out,
    device="cuda",
    confirm_final=False,
    batch_size=128,
    deeperforward_source_root=None,
    baseline_source_root=None,
):
    if not confirm_final:
        raise ValueError(
            "held-out data access requires --confirm-final after settings are frozen"
        )
    is_native = Path(checkpoint).name == "native_checkpoint.pt"
    is_sgr = False
    is_mlp = False
    if is_native:
        model, native_output, native_module, native_metadata, state = _native_model(
            checkpoint, baseline_source_root, torch.device("cpu")
        )
        cfg = state.get("config")
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = state.get("config") or state.get("resolved_config")
        is_sgr = isinstance(cfg, dict) and cfg.get("method") == "sgr"
        is_mlp = isinstance(cfg, dict) and not cfg.get("architecture") and not is_sgr
    hash_config = (
        (state.get("resolved_config") if (is_mlp or is_sgr) else state.get("config"))
        if not is_native
        else state.get("config")
    )
    saved_hash = state.get("config_hash")
    hash_version = int(state.get("checkpoint_hash_version", 1))
    expected_hash = (
        checkpoint_config_hash(hash_config) if isinstance(hash_config, dict) else None
    )
    legacy_hash = config_hash(hash_config) if isinstance(hash_config, dict) else None
    if not isinstance(cfg, dict) or (
        not is_native
        and saved_hash != expected_hash
        and not (hash_version < 2 and saved_hash == legacy_hash)
    ):
        raise ValueError("checkpoint configuration hash mismatch")
    status_path = Path(checkpoint).parent / "status.json"
    if not status_path.is_file():
        raise ValueError("checkpoint has no completed-run status record")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    completed = int(status.get("completed_epochs", -1))
    saved_epoch = int(state.get("epoch", -1))
    if (
        status.get("status") != "ok"
        or (
            status.get("config_hash") != saved_hash
            and not (hash_version < 2 and status.get("config_hash") is None)
        )
        or (
            cfg.get("run_id") is not None
            and status.get("run_id") not in (None, cfg.get("run_id"))
        )
        or (is_native and status.get("source_commit") != NATIVE_COMMIT)
    ):
        raise ValueError(
            "held-out evaluation requires a successful matching run status"
        )
    is_deeper = cfg.get("source") == DEEPER_COMMIT
    expected_checkpoint_epoch = completed - 1 if is_deeper else completed
    if (
        completed < int(cfg.get("epochs", 0))
        or saved_epoch != expected_checkpoint_epoch
    ):
        raise ValueError("checkpoint epoch does not match the completed run")
    if is_native:
        name = "cifar10_native_" + str(native_metadata["method"])
        from torchvision.datasets import CIFAR10

        mean, std = cifar_preprocessing("cifar10")
        ds = DecodedCIFARDataset(
            CIFAR10(root=data_root, train=False, download=False, transform=None),
            mean,
            std,
        )
        dev = initialize_cuda_device(device)
        model = model.to(dev)
    elif is_deeper:
        from .external_baselines import checked_checkout

        if not deeperforward_source_root:
            raise ValueError(
                "DeeperForward held-out evaluation requires its pinned --deeperforward-source-root"
            )
        root = checked_checkout(deeperforward_source_root, DEEPER_COMMIT)
        if (
            cfg.get("source") != DEEPER_COMMIT
            or status.get("source_commit") != DEEPER_COMMIT
        ):
            raise ValueError(
                "DeeperForward checkpoint/status does not match the pinned source"
            )
        if cfg.get("arch") not in ("resnet", "tinycnn"):
            raise ValueError("unsupported DeeperForward architecture")
        from torchvision.datasets import CIFAR10

        mean, std = cifar_preprocessing("cifar10", deeperforward=True)
        ds = DecodedCIFARDataset(
            CIFAR10(root=data_root, train=False, download=False, transform=None),
            mean,
            std,
        )
        dev = initialize_cuda_device(device)
        if "model" in sys.modules:
            raise RuntimeError(
                "DeeperForward uses colliding top-level module names; evaluate in a fresh worker"
            )
        sys.path.insert(0, str(root))
        from model.resnet import Resnet
        from model.tinycnn import TinyCNN

        model = (
            Resnet(devices=[dev], epochs=int(cfg["epochs"]))
            if cfg["arch"] == "resnet"
            else TinyCNN(devices=[dev], epochs=int(cfg["epochs"]))
        )
        model.load_state_dict(state["model"])
        name = "cifar10_deeperforward"
    elif is_sgr or is_mlp:
        name = cfg["dataset"]
        if is_mlp and name == "fashion_mnist":
            ds = mlp_dataset(name, data_root, train=False)
        elif name in ("cifar10", "cifar100"):
            base = torchvision_cifar(name, data_root, train=False)
            if is_sgr:
                mean = (
                    (0.4914, 0.4822, 0.4465)
                    if name == "cifar10"
                    else (0.5071, 0.4867, 0.4408)
                )
                std = (
                    (0.2470, 0.2435, 0.2616)
                    if name == "cifar10"
                    else (0.2675, 0.2565, 0.2761)
                )
                ds = DecodedCIFARDataset(base, mean, std)
            else:
                ds = DecodedCIFARDataset(base, *cifar_preprocessing(name))
        elif name == "tiny_imagenet" and is_sgr:
            ds = TinyImageNetDataset(data_root, split="heldout", expected_classes=200)
        else:
            raise ValueError(
                "final held-out evaluation is unavailable for this adapter dataset"
            )
        dev = initialize_cuda_device(device)
        if is_sgr:
            from .sgr_runner import SGRLocalHead

            classes = int(cfg.get("classes", 10 if name == "cifar10" else 100))
            model = RankingCNN(
                cfg.get("architecture", "cnn3"),
                classes=classes,
                width_multiplier=float(cfg.get("width_multiplier", 1.0)),
                residual_blocks=int(cfg.get("residual_blocks", 6)),
            )
            channels = []
            for block in model.blocks:
                conv = next(
                    (
                        module
                        for module in reversed(list(block.modules()))
                        if isinstance(module, torch.nn.Conv2d)
                    ),
                    None,
                )
                if conv is None:
                    raise ValueError(
                        "SGR checkpoint architecture has no convolutional block"
                    )
                channels.append(conv.out_channels)
            heads = torch.nn.ModuleList([SGRLocalHead(c, classes) for c in channels])
            model.load_state_dict(state["model"])
            heads.load_state_dict(state["heads"])
            heads = heads.to(dev).eval()
        else:
            from .models import TheoryResidualMLP

            classes = MLP_DATASETS.get(name, 10)
            model = TheoryResidualMLP(
                depth=int(cfg["depth"]),
                width=int(cfg["width"]),
                input_dim=int(cfg.get("input_dim", 3072)),
                classes=classes,
                eps=float(cfg.get("eps", 1e-5)),
                norm_placement=cfg.get("norm_placement", "post_linear"),
                label_embedding_norm=float(cfg.get("label_embedding_norm", 1.0)),
                residual_exponent=float(
                    (cfg.get("experiment_config") or cfg).get("residual_exponent", 1.0)
                ),
            )
            model.load_state_dict(state["model"])
        model = model.to(dev)
    else:
        name = cfg["dataset"]
        if name in ("cifar10", "cifar100"):
            ds = DecodedCIFARDataset(torchvision_cifar(name, data_root, train=False))
            classes = 10 if name == "cifar10" else 100
        elif name == "tiny_imagenet":
            ds = TinyImageNetDataset(
                data_root, split="heldout", expected_classes=200, image_size=64
            )
            classes = 200
        else:
            raise ValueError(
                "final held-out evaluation is available only for registered real datasets"
            )
        dev = initialize_cuda_device(device)
        model = RankingCNN(
            cfg["architecture"],
            classes=classes,
            width_multiplier=float(cfg.get("width_multiplier", 1.0)),
            residual_blocks=int(cfg.get("residual_blocks", 6)),
        ).to(dev)
        model.load_state_dict(state["model"])
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    correct = seen = 0
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(dev)
            y = y.to(dev)
            if is_native and native_output == "goodness":
                evaluator = (
                    native_module._lc_eval
                    if native_metadata["method"] == "layer_collab"
                    else native_module.evaluate
                )
                accuracy = evaluator(model, [(x, y)], dev)
                correct += round(float(accuracy) * len(y))
            elif is_sgr:
                hidden = model.stem(x) if hasattr(model, "stem") else x
                for block in model.blocks:
                    hidden = block(hidden)
                correct += int((heads[-1](hidden).argmax(1) == y).sum())
            elif is_native and native_output == "lpredsim":
                activations = x
                for block in model.blocks:
                    activations = block(activations)
                correct += int((model.heads[-1](activations).argmax(1) == y).sum())
            else:
                scores = (
                    model(x)
                    if is_deeper or (is_native and native_output == "logits")
                    else model.candidate_scores(x, int(cfg.get("candidate_chunk", 10)))
                )
                correct += int((scores.argmax(1) == y).sum())
            seen += len(y)
    result = {
        "status": "ok",
        "checkpoint": str(Path(checkpoint).resolve()),
        "config_hash": state["config_hash"],
        "dataset": name,
        "official_heldout_evaluated": True,
        "heldout_examples": seen,
        "accuracy": correct / seen if seen else None,
        "device": str(dev),
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--deeperforward-source-root")
    p.add_argument("--baseline-source-root")
    p.add_argument("--confirm-final", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            evaluate(
                a.checkpoint,
                a.data_root,
                a.out,
                a.device,
                a.confirm_final,
                a.batch_size,
                a.deeperforward_source_root,
                a.baseline_source_root,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
