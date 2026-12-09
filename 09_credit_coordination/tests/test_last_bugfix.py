import json

import numpy as np
import pytest
import torch
from PIL import Image

from credit_coordination import experiments
from credit_coordination.archive import export_results, restore_results
from credit_coordination.cnn_v2 import RankingCNN
from credit_coordination.datasets_v2 import (
    DecodedCIFARDataset,
    cifar_preprocessing,
)
from credit_coordination.experiments import execute_job, make_jobs
from credit_coordination.final_evaluation import evaluate
from credit_coordination.models import TheoryResidualMLP


class MemoryCIFAR:
    def __init__(self, images, labels):
        self.data = images
        self.targets = list(labels)
        self.sample_ids = list(range(len(labels)))
        self.transform = None

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = Image.fromarray(self.data[index])
        if self.transform is not None:
            image = self.transform(image)
        else:
            image = (
                torch.from_numpy(self.data[index].copy()).permute(2, 0, 1).float() / 255
            )
        return image, self.targets[index]


def _fixture(seed=91):
    rng = np.random.default_rng(seed)
    train = MemoryCIFAR(
        rng.integers(0, 256, (20, 32, 32, 3), dtype=np.uint8),
        [i for _ in range(2) for i in range(10)],
    )
    heldout = MemoryCIFAR(
        rng.integers(0, 256, (10, 32, 32, 3), dtype=np.uint8), list(range(10))
    )
    return train, heldout


def _base_config(method, architecture=None):
    return {
        "protocol": "smoke",
        "dataset": "cifar10",
        "methods": [method],
        "depths": [3 if architecture or method == "sgr" else 2],
        "seeds": [13],
        "epochs": 1,
        "width": 4,
        "batch_size": 10,
        "lr": 0.001,
        "diagnostic_per_class": 1,
        "diagnostic_probe_batches": 1,
        "goodness_gram_pairs": 0,
        "architecture": architecture,
        "width_multiplier": 0.0625,
        "data_split": "fixture stratified 90/10",
    }


def test_common_dispatch_final_evaluation_reloads_mlp_sgr_and_cnn(
    tmp_path, monkeypatch
):
    torch.set_num_threads(1)
    train_fixture, heldout_fixture = _fixture()
    mean, std = cifar_preprocessing("cifar10")

    def patched_loader(name, root, train=True):
        assert name == "cifar10"
        source = train_fixture if train else heldout_fixture
        return MemoryCIFAR(source.data.copy(), list(source.targets))

    monkeypatch.setattr(
        "credit_coordination.cnn_runner.torchvision_cifar", patched_loader
    )
    monkeypatch.setattr(
        "credit_coordination.sgr_runner.torchvision_cifar", patched_loader
    )
    monkeypatch.setattr(
        "credit_coordination.final_evaluation.torchvision_cifar", patched_loader
    )

    decoded = DecodedCIFARDataset(train_fixture, mean, std)
    train = experiments.SubsetWithMetadata(decoded, list(range(10, 20)))
    validation = experiments.SubsetWithMetadata(decoded, list(range(10)))
    monkeypatch.setattr(
        experiments, "dataset", lambda config, seed: (train, validation)
    )

    cases = (
        ("ranking_ffa", None),
        ("sgr", "cnn3"),
        ("ranking_ffa", "cnn3"),
    )
    for index, (method, architecture) in enumerate(cases):
        config = _base_config(method, architecture)
        job = make_jobs(config)[0]
        job["run_id"] = f"final-eval-{index}"
        result = execute_job(job, config, "fixture-root", tmp_path, "cpu")
        assert result["status"] == "ok"
        run_dir = tmp_path / "runs" / job["run_id"]
        checkpoint = run_dir / "checkpoint.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        status = json.loads((run_dir / "status.json").read_text())
        assert status["config_hash"] == saved["config_hash"] == result["config_hash"]

        prediction_cache = []
        if method == "sgr":
            from credit_coordination.sgr_runner import SGRLocalHead

            original = SGRLocalHead.forward

            def capture(head, x):
                logits = original(head, x)
                prediction_cache.append(logits.detach().cpu())
                return logits

            monkeypatch.setattr(SGRLocalHead, "forward", capture)
        else:
            model_class = TheoryResidualMLP if architecture is None else RankingCNN
            original = model_class.candidate_scores

            def capture(model, x, *args, **kwargs):
                scores = original(model, x, *args, **kwargs)
                prediction_cache.append(scores.detach().cpu())
                return scores

            monkeypatch.setattr(model_class, "candidate_scores", capture)

        output = run_dir / "final.json"
        evaluated = evaluate(
            checkpoint,
            "fixture-root",
            output,
            device="cpu",
            confirm_final=True,
            batch_size=10,
        )
        assert evaluated["status"] == "ok" and evaluated["heldout_examples"] == 10
        assert prediction_cache

        if method == "sgr":
            from credit_coordination.sgr_runner import SGRLocalHead

            classes = 10
            expected_model = RankingCNN(
                "cnn3", classes=classes, width_multiplier=0.0625
            )
            expected_model.load_state_dict(saved["model"])
            channels = [
                next(
                    m.out_channels
                    for m in reversed(list(b.modules()))
                    if isinstance(m, torch.nn.Conv2d)
                )
                for b in expected_model.blocks
            ]
            heads = torch.nn.ModuleList([SGRLocalHead(c, classes) for c in channels])
            heads.load_state_dict(saved["heads"])
            expected_model.eval()
            heads.eval()
            heldout = DecodedCIFARDataset(
                heldout_fixture, (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
            )
            x = torch.stack([heldout[i][0] for i in range(len(heldout))])
            with torch.inference_mode():
                h = x
                for block in expected_model.blocks:
                    h = block(h)
                expected = heads[-1](h)
        elif architecture is None:
            cfg = saved["resolved_config"]
            expected_model = TheoryResidualMLP(
                depth=cfg["depth"],
                width=cfg["width"],
                input_dim=3072,
                classes=10,
                norm_placement=cfg["norm_placement"],
                label_embedding_norm=cfg["label_embedding_norm_target"],
            )
            expected_model.load_state_dict(saved["model"])
            expected_model.eval()
            heldout = DecodedCIFARDataset(heldout_fixture, mean, std)
            x = torch.stack([heldout[i][0] for i in range(len(heldout))])
            with torch.inference_mode():
                expected = expected_model.candidate_scores(x)
        else:
            expected_model = RankingCNN("cnn3", classes=10, width_multiplier=0.0625)
            expected_model.load_state_dict(saved["model"])
            expected_model.eval()
            heldout = DecodedCIFARDataset(heldout_fixture)
            x = torch.stack([heldout[i][0] for i in range(len(heldout))])
            with torch.inference_mode():
                expected = expected_model.candidate_scores(x)
        torch.testing.assert_close(prediction_cache[-1], expected.cpu())

        original_status = (run_dir / "status.json").read_text()
        bad_status = json.loads(original_status)
        bad_status["config_hash"] = "wrong-hash"
        (run_dir / "status.json").write_text(json.dumps(bad_status))
        with pytest.raises(ValueError, match="successful matching"):
            evaluate(checkpoint, "fixture-root", output, "cpu", True, 10)
        (run_dir / "status.json").write_text(original_status)

        original_hash = saved["config_hash"]
        saved["config_hash"] = "wrong-hash"
        torch.save(saved, checkpoint)
        with pytest.raises(ValueError, match="configuration hash"):
            evaluate(checkpoint, "fixture-root", output, "cpu", True, 10)
        saved["config_hash"] = original_hash
        torch.save(saved, checkpoint)
        monkeypatch.undo()
        monkeypatch.setattr(
            "credit_coordination.cnn_runner.torchvision_cifar", patched_loader
        )
        monkeypatch.setattr(
            "credit_coordination.sgr_runner.torchvision_cifar", patched_loader
        )
        monkeypatch.setattr(
            "credit_coordination.final_evaluation.torchvision_cifar", patched_loader
        )
        monkeypatch.setattr(
            experiments, "dataset", lambda config, seed: (train, validation)
        )


def test_archive_restore_roundtrip_and_traversal_rejection(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "archives"
    source.mkdir()
    (source / "checkpoint.pt").write_bytes(b"checkpoint bytes")
    (source / "status.json").write_text('{"status":"ok"}')
    archive = export_results(source, destination, "completed-run")
    restored = tmp_path / "restored"
    restore_results(archive, restored)
    assert (restored / "checkpoint.pt").read_bytes() == b"checkpoint bytes"
    assert json.loads((restored / "status.json").read_text())["status"] == "ok"

    unsafe = destination / "unsafe.zip"
    import zipfile

    with zipfile.ZipFile(unsafe, "w") as bundle:
        bundle.writestr("../escape.txt", "no")
    with pytest.raises(ValueError, match="unsafe path"):
        restore_results(unsafe, tmp_path / "unsafe-restore")


def test_cnn_retained_checkpoint_reanalysis_uses_saved_grouped_probes(tmp_path):
    import csv

    from credit_coordination.analysis import analyze_checkpoint
    from credit_coordination.cnn_runner import run

    torch.set_num_threads(1)
    config = {
        "protocol": "smoke",
        "dataset": "synthetic",
        "classes": 3,
        "examples": 24,
        "seed": 37,
        "architecture": "cnn3",
        "width_multiplier": 0.0625,
        "method": "ranking_ffa",
        "horizon": 3,
        "batch_size": 4,
        "lr": 0.001,
        "epochs": 2,
        "validation_fraction": 0.25,
        "diagnostic_per_class": 1,
        "diagnostic_probe_batches": 1,
        "goodness_gram_pairs": 0,
        "retained_checkpoint_epochs": [0, 2],
    }
    run(config, tmp_path)
    run_dir = tmp_path
    with (run_dir / "credit.csv").open(newline="") as handle:
        original_rows = {int(row["epoch"]): row for row in csv.DictReader(handle)}
    probe_bank = json.loads((run_dir / "diagnostic_samples.json").read_text())
    saved_state = torch.load(
        run_dir / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    assert saved_state["diagnostic_probe_bank"] == probe_bank
    assert (
        saved_state["split_fingerprint"]["validation_index_sha256"]
        == saved_state["resolved_config"]["validation_index_sha256"]
    )
    (run_dir / "credit.csv").unlink()
    (run_dir / "layer.csv").unlink()

    for epoch in (0, 2):
        checkpoint = run_dir / "checkpoints" / f"epoch-{epoch:04d}.pt"
        recomputed = analyze_checkpoint(
            checkpoint, tmp_path / f"analysis-{epoch}.json", e3=True
        )
        expected = original_rows[epoch]
        assert recomputed["epoch"] == epoch
        assert recomputed["diagnostic_sample_ids"] == probe_bank[0]["sample_ids"]
        assert recomputed["negative_labels"] == probe_bank[0]["negative_labels"]
        assert recomputed["e3"]["gradient_kind"] == "executed_grouped_local"
        for field in ("D", "O", "CUE", "ELC"):
            assert recomputed["e3"][field] == pytest.approx(
                float(expected[field]), rel=1e-6, abs=1e-8
            )
