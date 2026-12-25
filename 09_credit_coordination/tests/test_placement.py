"""Shared weights and aligned updates in part of the network (FORMULATION 16, 17)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "scripts"),
    str(ROOT / "docs" / "experiment_design"),
    str(Path(__file__).resolve().parent),
]
import campaign as C  # noqa: E402
import make_placement_tables as T  # noqa: E402
from test_campaign import fake_launch  # noqa: E402
from credit_coordination.diagnostics import aggregate_diagnostics  # noqa: E402
from credit_coordination.experiments import load_config, make_jobs  # noqa: E402
from credit_coordination.models import TheoryResidualMLP  # noqa: E402
from credit_coordination.objectives import (  # noqa: E402
    align_updates,
    local_kind_for,
    training_losses,
)

PLACED = {"shared_first_ffa": range(2), "shared_last_ffa": range(14, 16)}
ALIGNED = {
    "aligned_ffa": range(16),
    "aligned_first_ffa": range(2),
    "aligned_last_ffa": range(14, 16),
}


def setting():
    torch.manual_seed(1)
    model = TheoryResidualMLP(16, 8, input_dim=9, classes=4).double()
    with torch.no_grad():  # away from initialization the two weightings differ clearly
        for block in model.blocks:
            block.weight.mul_(3)
    y = torch.arange(20) % 4
    return model, torch.randn(20, 9, dtype=torch.float64), y, (y + 1) % 4


def gradients(model, x, y, neg, method):
    good = model.stacked_goodness(x, y, neg, local=method != "aggregate_bp")
    objective, loss = training_losses(*good, method, 2.0)
    return torch.autograd.grad(objective, [b.weight for b in model.blocks]), loss


@pytest.mark.parametrize("method", PLACED)
def test_only_the_chosen_blocks_change_their_update(method):
    model, *batch = setting()
    placed, loss = gradients(model, *batch, method)
    ranking, _ = gradients(model, *batch, "ranking_ffa")
    shared, task = gradients(model, *batch, "direct_ffa")
    assert torch.equal(loss, task)
    for j, g in enumerate(placed):
        want, other = (
            (shared[j], ranking[j]) if j in PLACED[method] else (ranking[j], shared[j])
        )
        assert torch.allclose(g, want, rtol=1e-10, atol=1e-14)
        assert not torch.allclose(g, other, rtol=1e-3, atol=1e-8)


@pytest.mark.parametrize("method", ALIGNED)
def test_aligned_updates_turn_but_keep_their_length(method):
    model, *batch = setting()
    own, _ = gradients(model, *batch, method)
    shared, _ = gradients(model, *batch, "direct_ffa")
    task, _ = gradients(model, *batch, "aggregate_bp")
    assert all(torch.equal(a, b) for a, b in zip(own, shared))
    turned = align_updates(own, task, method)
    assert len(turned) == 16
    for j, (g, d, b) in enumerate(zip(turned, own, task)):
        cosine = float((g * b).sum() / g.norm() / b.norm())
        assert float(g.norm()) == pytest.approx(float(d.norm()), rel=1e-12)
        if j in ALIGNED[method]:
            assert cosine == pytest.approx(1, abs=1e-12)
        else:
            assert torch.equal(g, d)
    zero = align_updates(own, [torch.zeros_like(b) for b in task], method)
    assert all(torch.equal(a, b) for a, b in zip(zero, own))


def test_depth_must_be_divisible_by_eight():
    margins = torch.zeros(12, 4)
    with pytest.raises(ValueError):
        training_losses(margins, margins, "shared_first_ffa", 2.0)


@pytest.mark.parametrize("method", [*PLACED, *ALIGNED, "ranking_ffa", "direct_ffa"])
def test_utilization_from_the_log_equals_the_applied_update(method):
    model, *batch = setting()
    g, _ = gradients(model, *batch, method)
    b, _ = gradients(model, *batch, "aggregate_bp")
    if method in ALIGNED:
        g = align_updates(g, b, method)
    want = sum((u * v).sum() for u, v in zip(b, g)) / sum(
        u.norm() * v.norm() for u, v in zip(b, g)
    )
    kind = local_kind_for(method)
    assert kind == ("ranking" if method in (*PLACED, "ranking_ffa") else "direct")
    logged = aggregate_diagnostics(
        model, *batch, local_kind=kind, threshold=2.0, gradient_kind="actual_local"
    )
    assert T.utilization(pd.DataFrame(logged.layers), method) == pytest.approx(
        float(want), rel=1e-9
    )


def test_configs_change_only_rules_rates_and_seeds():
    skip = {"methods", "depths", "seeds", "lr", "lr_grid", "lr_table", "spec"}
    for data, rates in (("cifar10", [3, 10]), ("cifar100", [3, 10]), ("fashion", [10])):
        base = "s1_inv" if data == "cifar10" else f"r1_{data}_inv"
        new = load_config(ROOT / f"configs/r4_{data}.json")
        old = json.loads((ROOT / f"configs/{base}.json").read_text())
        deep = json.loads((ROOT / f"configs/r3_{data}_inv.json").read_text())["lr_table"]
        assert {k: v for k, v in new.items() if k not in skip} == {
            k: v for k, v in old.items() if k not in skip
        }
        assert new["lr_grid"] == rates == sorted(set(deep.values()))
        assert new["methods"] == list(T.RULES) and new["seeds"] == list(range(10, 20))
        assert len(make_jobs(new)) == 40 * len(rates)


def test_configs_of_section_17():
    skip = {"methods", "depths", "seeds", "lr", "lr_grid", "lr_table", "spec"}
    for data in T.DATA:
        for scale, rate in (("sqrt", 0.3), ("inv", 10.0)):
            base = f"s1_{scale}" if data == "cifar10" else f"r1_{data}_{scale}"
            new = load_config(ROOT / f"configs/r5_{data}_{scale}.json")
            old = json.loads((ROOT / f"configs/{base}.json").read_text())
            deep = json.loads((ROOT / f"configs/r3_{data}_{scale}.json").read_text())
            assert {k: v for k, v in new.items() if k not in skip} == {
                k: v for k, v in old.items() if k not in skip
            }
            assert new["lr"] == rate == deep["lr_table"]["direct_ffa@64"]
            assert set(new["methods"]) == set(T.ALIGNED) and len(make_jobs(new)) == 40
    new = load_config(ROOT / "configs/r4_width.json")
    old = json.loads((ROOT / "configs/s3_width.json").read_text())
    assert {k: v for k, v in new.items() if k not in skip} == {
        k: v for k, v in old.items() if k not in skip
    }
    table = json.loads((ROOT / "configs/r2_width_seeds.json").read_text())["lr_table"]
    assert new["lr_grid"] == sorted(table[f"{m}@64"] for m in ("ranking_ffa", "direct_ffa"))
    assert {s for s, *_ in C.PLANS["night"]} == set(T.STAGES)


def test_plan_launches_all_seeds_together(tmp_path, monkeypatch):
    sizes = []
    launch = fake_launch(1.0, [])

    def counted(self, config_path, out, dataset, batch, hours):
        sizes.append(len(batch))
        return launch(self, config_path, out, dataset, batch, hours)

    monkeypatch.setattr(C.Campaign, "launch", counted)
    assert C.Campaign(tmp_path, tmp_path, "place").run(1.0)
    assert sizes == [80, 80, 40]


@pytest.mark.parametrize(
    "gain,first,last,seeds,want",
    [
        (1.6, 1.3, 0.0, 10, ["holds", "holds", "holds"]),
        (1.6, 0.3, 0.3, 10, ["does not hold", "does not hold", "holds"]),
        (0.0, 0.0, 0.0, 10, ["not testable (no gain to recover)"] * 3),
        (1.6, 1.3, 0.0, 5, ["undecided (too few complete seeds)"] * 3),
    ],
)
def test_reading_rules(gain, first, last, seeds, want):
    noise = 0.1 * np.random.default_rng(0).normal(size=(seeds, 4))
    acc = 45 + np.array([0, first, last, gain]) + noise
    _, verdict = T.reading(pd.DataFrame(acc, columns=list(T.RULES)))
    assert list(verdict.values()) == want


@pytest.mark.parametrize(
    "every,first,want",
    [
        (1.5, 0.9, ["holds", "holds"]),
        (1.5, 0.0, ["holds", "does not hold"]),
        (0.0, 0.9, ["does not hold", "not testable (no gain to place)"]),
    ],
)
def test_reading_rules_for_aligned_updates(every, first, want):
    noise = 0.1 * np.random.default_rng(1).normal(size=(10, 4))
    acc = pd.DataFrame(45 + np.array([0, first, 0, every]) + noise, columns=list(T.ALIGNED))
    assert list(T.reading_aligned(acc)[1].values()) == want
    assert T.reading_aligned(acc[:5])[1]["U1"].startswith("undecided")


def test_a_seed_with_a_missing_rate_is_dropped():
    rows = [(m, r, s, 1.0 * r) for m in T.RULES for r in (3.0, 10.0) for s in (10, 11)]
    frame = pd.DataFrame(rows, columns=["method", "lr", "seed", "acc"])
    assert T.per_seed(frame, "acc", [3.0, 10.0]).shape == (2, 4)
    assert list(T.per_seed(frame[:-1], "acc", [3.0, 10.0]).index) == [10]
