"""Follow-up study (FORMULATION 13): residual scaling, calibration scope, stage plan."""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign as C  # noqa: E402
from test_campaign import fake_launch  # noqa: E402
from credit_coordination.diagnostics import (  # noqa: E402
    aggregate_diagnostics,
    residual_transport,
)
from credit_coordination.experiments import calibrate_initial_goodness  # noqa: E402
from credit_coordination.models import TheoryResidualMLP  # noqa: E402


def make(exponent=None, depth=4):
    torch.manual_seed(3)
    extra = {} if exponent is None else {"residual_exponent": exponent}
    model = TheoryResidualMLP(depth, 6, input_dim=9, classes=4, **extra).double()
    x = torch.randn(8, 9, dtype=torch.float64)
    y = torch.arange(8) % 4
    return model, x, y, (y + 1) % 4


def test_default_scaling_is_bitwise_unchanged():
    (a, x, y, _), (b, *_) = make(), make(1.0)
    assert a.residual_divisor == 4 and isinstance(a.residual_divisor, int)
    for u, v in zip(a.forward_chain(x, y), b.forward_chain(x, y)):
        assert torch.equal(u, v)


@pytest.mark.parametrize("exponent,divisor", [(1.0, 4), (0.5, 2), (0.0, 1)])
def test_scaling_reaches_every_forward_path(exponent, divisor):
    model, x, y, neg = make(exponent)
    h = model.stem(x) + model.label(y)
    states = []
    for norm, block in zip(model.norms, model.blocks):
        h = h + torch.nn.functional.gelu(norm(block(h))) / divisor
        states.append(h)
    for want, got in zip(states, model.forward_chain(x, y)):
        assert torch.allclose(want, got, rtol=1e-12)
    want = torch.stack([model.goodness(s) for s in states]).mean(0)
    scores = model.candidate_scores(x, 3)
    assert torch.allclose(scores[torch.arange(8), y], want, rtol=1e-12)
    # The credit balance is an identity for any scaling.
    row = aggregate_diagnostics(model, x, y, neg, goodness_pairs=0)
    assert row.balance_error_scaled < 1e-10
    first = residual_transport(model, x[:2], y[:2])[0]
    source = (model.stem(x[:2]) + model.label(y[:2])).detach()
    sigma = []
    for v in source:
        jac = torch.autograd.functional.jacobian(
            lambda t: t
            + torch.nn.functional.gelu(model.norms[0](model.blocks[0](t[None])))[0]
            / divisor,
            v,
        )
        sigma.append(float(torch.linalg.svdvals(jac)[-1]))
    assert min(sigma) == pytest.approx(first["sigma_min"], rel=1e-8)


def test_input_calibration_targets_the_first_state():
    model, x, y, _ = make(0.0, depth=16)
    calibrate_initial_goodness(model, x, y, 6.0, "input")
    source = model.stem(x) + model.label(y)
    assert float(model.goodness(source).mean()) == pytest.approx(6.0, rel=1e-3)
    with pytest.raises(ValueError):
        calibrate_initial_goodness(model, x, y, 6.0, "typo")


def test_followup_runs_all_stages(tmp_path, monkeypatch):
    log = []
    monkeypatch.setattr(C.Campaign, "launch", fake_launch(1.0, log))
    assert C.Campaign(tmp_path, tmp_path, "followup").run(1.0)
    assert {name for name, *_ in log} == {stage for stage, *_ in C.FOLLOWUP}
    assert {seed for name, seed, _ in log if name == "s2_fashion"} == {3, 4, 5, 6}


def test_a_grid_edge_stops_only_its_family(tmp_path, monkeypatch):
    log = []
    ok, edge = fake_launch(1.0, log), fake_launch(1e6, log)

    def launch(self, config_path, out, *rest):
        inside = "s1grid_none" in str(out)
        return (edge if inside else ok)(self, config_path, out, *rest)

    monkeypatch.setattr(C.Campaign, "launch", launch)
    assert C.Campaign(tmp_path, tmp_path, "followup").run(1.0)
    names = {name for name, *_ in log}
    assert "s1_none" not in names and {"s1_sqrt", "s1_inv", "s3_width"} <= names


def test_seed_configs_reuse_the_recorded_rates():
    for name, base in (("fashion", "fashion_mnist"), ("cifar100", "cifar100")):
        new = json.loads((ROOT / f"configs/s2_{name}_seeds.json").read_text())
        old = json.loads((ROOT / f"configs/g6_{base}.json").read_text())
        skip = {"seeds", "lr_table", "spec"}
        assert {k: v for k, v in new.items() if k not in skip} == {
            k: v for k, v in old.items() if k not in skip
        }
        assert not set(new["seeds"]) & set(old["seeds"])
        assert all(isinstance(v, float) for v in new["lr_table"].values())


def test_confirmation_plan_changes_only_the_data(tmp_path, monkeypatch):
    log = []
    monkeypatch.setattr(C.Campaign, "launch", fake_launch(1.0, log))
    assert C.Campaign(tmp_path, tmp_path, "confirm").run(1.0)
    assert {name for name, *_ in log} == {stage for stage, *_ in C.CONFIRM}
    read = lambda name: json.loads((ROOT / f"configs/{name}.json").read_text())
    free = {"dataset", "data_split", "diagnostic_per_class", "spec", "lr_table"}
    for data in ("fashion", "cifar100"):
        for scale in ("inv", "sqrt"):
            for kind in ("", "_lr_grid"):
                new, old = read(f"r1_{data}_{scale}{kind}"), read(f"s1_{scale}{kind}")
                assert {k: v for k, v in new.items() if k not in free} == {
                    k: v for k, v in old.items() if k not in free
                }
    new, old = read("r2_width_seeds"), read("s3_width")
    skip = {"seeds", "lr_table", "spec"}
    assert {k: v for k, v in new.items() if k not in skip} == {
        k: v for k, v in old.items() if k not in skip
    }
    assert new["seeds"] == [3, 4, 5, 6] and len(new["lr_table"]) == 9
