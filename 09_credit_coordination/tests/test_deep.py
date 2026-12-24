"""Larger depth at fixed learning rates (FORMULATION 15)."""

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
import make_deep_tables as T  # noqa: E402
import measure_probe_size as P  # noqa: E402
from test_campaign import fake_launch  # noqa: E402
from credit_coordination.diagnostics import cross_rule_diagnostics  # noqa: E402
from credit_coordination.models import TheoryResidualMLP  # noqa: E402


def test_deep_configs_change_only_depth_seeds_and_rates():
    skip = {"methods", "depths", "seeds", "lr_table", "spec"}
    for stage, config, _ in C.DEEP:
        _, data, scale = stage.split("_")
        base = f"s1_{scale}" if data == "cifar10" else f"r1_{data}_{scale}"
        new = json.loads((ROOT / f"configs/{config}.json").read_text())
        old = json.loads((ROOT / f"configs/{base}.json").read_text())
        assert {k: v for k, v in new.items() if k not in skip} == {
            k: v for k, v in old.items() if k not in skip
        }
        assert new["depths"] == [64, 128, 256] and new["seeds"] == list(range(10))
        for method in new["methods"]:  # one rate per rule, whatever the depth
            assert len({new["lr_table"][f"{method}@{d}"] for d in new["depths"]}) == 1


def test_deep_plan_launches_all_seeds_together(tmp_path, monkeypatch):
    sizes = []
    launch = fake_launch(1.0, [])

    def counted(self, config_path, out, dataset, batch, hours):
        sizes.append(len(batch))
        return launch(self, config_path, out, dataset, batch, hours)

    monkeypatch.setattr(C.Campaign, "launch", counted)
    assert C.Campaign(tmp_path, tmp_path, "deep").run(1.0)
    assert sizes == [60] * 6


@pytest.mark.parametrize(
    "slope,noise,want",
    [(0, 0.003, "levels off"), (-0.1, 0.003, "keeps declining"), (0, 0.2, "unresolved")],
)
def test_reading_rules(slope, noise, want):
    rng = np.random.default_rng(0)
    depth = np.array(T.DEPTHS)
    cue = 0.8 * (depth / 64) ** slope * np.exp(noise * rng.normal(size=(10, 3)))
    fitted = T.slopes(pd.DataFrame(cue, columns=T.DEPTHS))
    assert T.reading(*T.interval(fitted)) == want
    cue[0, 0] = -0.1
    fitted = T.slopes(pd.DataFrame(cue, columns=T.DEPTHS))
    assert T.reading(*T.interval(fitted)).startswith("unresolved")


def test_utilization_converges_for_random_blocks():
    """The proposition of FORMULATION 15, with smooth means and independent noise."""

    def cue(depth, seed):
        rng = np.random.default_rng(seed)
        t = np.arange(depth) / depth
        a = np.c_[np.cos(2 * t), np.sin(3 * t), 1 + t] + 0.7 * rng.normal(size=(depth, 3))
        phi = np.eye(3) * (1 + t)[:, None, None] + 0.7 * rng.normal(size=(depth, 3, 3))
        s = np.cumsum(a[::-1], 0)[::-1] / depth
        p, g = (np.einsum("jik,ji->jk", phi, v) for v in (s, a))
        size = np.linalg.norm(p, axis=1) * np.linalg.norm(g, axis=1)
        return (p * g).sum() / size.sum()

    values = {d: np.array([cue(d, s) for s in range(60)]) for d in (64, 1024, 4096)}
    assert values[4096].std() < values[64].std() / 4
    assert abs(values[4096].mean() - values[1024].mean()) < 0.01 < values[4096].mean()


def test_probe_size_measures_both_weightings():
    class Fake:
        targets = np.arange(400) % 4
        sample_ids = np.arange(400)

        def __getitem__(self, i):
            return torch.randn(9, generator=torch.Generator().manual_seed(int(i))), i

    torch.manual_seed(0)
    model = TheoryResidualMLP(5, 8, input_dim=9, classes=4)
    small = P.measure(model, Fake(), 40, 1, torch.device("cpu"), 4)
    again = P.measure(model, Fake(), 40, 1, torch.device("cpu"), 4)
    assert small["direct_ffa"]["CUE"] == again["direct_ffa"]["CUE"]
    assert {"direct_ffa", "ranking_ffa"} <= set(small)
    assert small["direct_ffa"]["CUE"] != P.measure(
        model, Fake(), 80, 1, torch.device("cpu"), 4
    )["direct_ffa"]["CUE"]


@pytest.mark.parametrize("exponent", [1.0, 0.5])
def test_fast_utilization_equals_the_logged_diagnostics(exponent):
    torch.manual_seed(1)
    model = TheoryResidualMLP(12, 8, input_dim=9, classes=4, residual_exponent=exponent)
    model, x = model.double(), torch.randn(20, 9, dtype=torch.float64)
    with torch.no_grad():  # away from initialization the two rules differ clearly
        for block in model.blocks:
            block.weight.mul_(3)
    y = torch.arange(20) % 4
    fast = P.utilization(model, x, y, (y + 1) % 4)
    for row in cross_rule_diagnostics(model, x, y, (y + 1) % 4, 2.0):
        for key in ("D", "O", "CUE"):
            if row["rule"] in fast:
                assert fast[row["rule"]][key] == pytest.approx(row[key], rel=1e-9)
