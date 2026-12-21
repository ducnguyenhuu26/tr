"""Measurements and testbeds added by FORMULATION v1.2."""

import csv
import json
import math

import numpy as np
import pytest
import torch

from credit_coordination import datasets_v2, experiments
from credit_coordination.balance import balance_from_gradients
from credit_coordination.diagnostics import (
    aggregate_diagnostics,
    cross_rule_diagnostics,
    residual_transport,
)
from credit_coordination.final_evaluation import evaluate
from credit_coordination.models import TheoryResidualMLP


def _model(depth=4, placement="post_linear"):
    torch.manual_seed(3)
    model = TheoryResidualMLP(
        depth=depth, width=6, input_dim=9, classes=4, norm_placement=placement
    ).double()
    x = torch.randn(8, 9, dtype=torch.float64)
    y = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    return model, x, y, (y + 1) % 4


def test_negative_budget_share_counts_only_opposing_blocks():
    one = torch.tensor([1.0, 0.0])
    p = [(one,), (one,), (one,)]
    g = [(one,), (-3 * one,), (torch.zeros(2),)]
    r = balance_from_gradients(p, g, g)
    assert math.isclose(r.negative_budget_share, 0.75)
    assert r.coordination_fields()["negative_budget_share"] == r.negative_budget_share


def test_cross_rule_rows_share_the_state_terms():
    model, x, y, neg = _model()
    rows = {r["rule"]: r for r in cross_rule_diagnostics(model, x, y, neg, 2.0)}
    assert set(rows) == {"ranking_ffa", "direct_ffa", "threshold_ffa"}
    rank, direct = rows["ranking_ffa"], rows["direct_ffa"]
    for key in ("B", "Q", "V"):
        assert all(math.isclose(r[key], rank[key], rel_tol=1e-9) for r in rows.values())
    # Proposition 2: the paired change of descent is exactly the mismatch term.
    assert math.isclose(rank["D"] - direct["D"], rank["X"], abs_tol=1e-10)
    assert abs(direct["X"]) < 1e-10
    assert math.isclose(direct["O"], rank["O_direct"], rel_tol=1e-9)
    alone = aggregate_diagnostics(model, x, y, neg, goodness_pairs=0)
    assert math.isclose(alone.CUE, rank["CUE"], rel_tol=1e-12)


@pytest.mark.parametrize("placement", ["post_linear", "pre_linear"])
def test_residual_transport_matches_autograd_jacobian(placement):
    model, x, y, _ = _model(depth=3, placement=placement)
    rows = residual_transport(model, x[:2], y[:2])
    states = [model.stem(x[:2]) + model.label(y[:2])]
    states += model.forward_chain(x[:2], y[:2])
    for j, row in enumerate(rows):
        norm, block = model.norms[j], model.blocks[j]

        def step(h):
            f = torch.nn.functional.gelu
            if placement == "post_linear":
                return h + f(norm(block(h))) / 3
            return h + f(block(norm(h))) / 3

        jac = [
            torch.autograd.functional.jacobian(step, h) for h in states[j].detach()
        ]
        expected = min(float(torch.linalg.svdvals(v)[-1]) for v in jac)
        assert math.isclose(row["sigma_min"], expected, rel_tol=1e-8)
        # ||A|| < L is sufficient for invertibility: sigma_min >= 1 - ||A||/L.
        assert row["sigma_min"] >= 1 - row["jacobian_norm_max"] / 3 - 1e-10
        assert row["norm_condition_holds"] == (row["jacobian_norm_max"] < 3)


class _FakeVision:
    """Stands in for a torchvision dataset; learnable per-class pixel offsets."""

    classes = 10
    shape = (32, 32, 3)

    def __init__(self, root, train=True, download=False, transform=None):
        assert not download
        n = self.classes * (60 if train else 4)
        rng = np.random.default_rng(int(train))
        self.targets = [i % self.classes for i in range(n)]
        self.data = rng.integers(0, 255, (n, *self.shape), dtype=np.uint8)
        self.data[:, 0, 0] = 200

    def __len__(self):
        return len(self.targets)


@pytest.mark.parametrize("name,classes", [("fashion_mnist", 10), ("cifar100", 100)])
def test_new_mlp_testbeds_run_resume_and_evaluate(tmp_path, monkeypatch, name, classes):
    import torchvision.datasets as tv

    fake = type("Fake", (_FakeVision,), {"classes": classes})
    if name == "fashion_mnist":
        fake.shape = (28, 28)
        fake.__init__ = lambda self, root, train=True, download=False: (
            _FakeVision.__init__(self, root, train, download)
        )
    monkeypatch.setattr(tv, "FashionMNIST" if classes == 10 else "CIFAR100", fake)
    config = {
        "protocol": "theory_aligned",
        "dataset": name,
        "methods": ["ranking_ffa"],
        "depths": [2],
        "seeds": [0],
        "epochs": 1,
        "width": 8,
        "batch_size": 256,
        "lr": 0.1,
        "diagnostic_per_class": 1,
        "diagnostic_epochs": [0, 1],
        "goodness_gram_pairs": 0,
        "cross_rule_diagnostics": True,
        "transport_examples": 2,
    }
    path = tmp_path / "c.json"
    path.write_text(json.dumps(config))
    job = experiments.plan_jobs(path, tmp_path / "out")[0]
    args = (job, experiments.load_config(path), str(tmp_path), tmp_path / "out", "cpu")
    status = experiments.execute_job(*args)
    assert status["status"] == "ok", status
    rd = tmp_path / "out" / "runs" / job["run_id"]
    assert json.loads((rd / "config_resolved.json").read_text())["classes"] == classes

    def read(name):
        return list(csv.DictReader((rd / name).open(encoding="utf-8")))

    assert {(r["epoch"], r["rule"]) for r in read("rules.csv")} == {
        (e, m) for e in "01" for m in ("ranking_ffa", "direct_ffa", "threshold_ffa")
    }
    assert len(read("transport.csv")) == 4
    before = read("rules.csv")
    assert experiments.execute_job(*args, resume=True)["status"] == "ok"
    assert read("rules.csv") == before
    result = evaluate(rd / "checkpoint.pt", tmp_path, tmp_path / "e.json", "cpu", True)
    assert result["heldout_examples"] == classes * 4


def test_fashion_mnist_is_padded_to_the_common_input(monkeypatch):
    import torchvision.datasets as tv

    fake = type("Fake", (_FakeVision,), {"shape": (28, 28)})
    monkeypatch.setattr(tv, "FashionMNIST", fake)
    ds = datasets_v2.mlp_dataset("fashion_mnist", "unused")
    image, _ = ds[0]
    assert image.shape == (3, 32, 32)
    assert torch.equal(image[0], image[2])
    assert torch.allclose(image[:, 0], torch.tensor(-0.2860 / 0.3530))
    with pytest.raises(ValueError, match="residual MLP"):
        datasets_v2.mlp_dataset("tiny_imagenet", "unused")
