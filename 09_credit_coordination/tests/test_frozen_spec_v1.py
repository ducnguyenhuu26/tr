import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from credit_coordination.diagnostics import preconditioned_cue
from credit_coordination.experiments import (
    block_lr_multipliers,
    load_config,
    make_jobs,
    run_id,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _base():
    return json.loads((CONFIGS / "paper_core.json").read_text())


def test_existing_configs_keep_their_jobs_and_ids():
    c = _base()
    jobs = make_jobs(c)
    assert all("block_lr_schedule" not in j and j["optimizer"] == "SGD" for j in jobs)
    assert all(j["base_lr"] == c["lr"] for j in jobs)
    assert len({run_id(j, "x", c) for j in jobs}) == len(jobs)


def test_lr_grid_and_table_are_exclusive_and_resolved():
    c = dict(_base(), depths=[4, 8], seeds=[0], lr_grid=[0.1, 1.0])
    assert sorted({j["base_lr"] for j in make_jobs(c)}) == [0.1, 1.0]
    c = dict(
        _base(),
        depths=[4, 8],
        seeds=[0],
        lr_table={
            "ranking_ffa@4": 0.3,
            "ranking_ffa": 1.0,
            "threshold_ffa": 2.0,
            "aggregate_bp": 3.0,
        },
    )
    got = {(j["method"], j["depth"]): j["base_lr"] for j in make_jobs(c)}
    assert got[("ranking_ffa", 4)] == 0.3 and got[("ranking_ffa", 8)] == 1.0
    with pytest.raises(ValueError, match="either lr_grid or lr_table"):
        make_jobs(dict(c, lr_grid=[0.1, 1.0]))
    with pytest.raises(ValueError, match="placeholder"):
        make_jobs(dict(c, lr_table={"ranking_ffa": "FILL_FROM_G1"}))


def test_block_schedules_are_budget_matched():
    for name in ("uniform", "increasing", "decreasing"):
        eta = np.array(block_lr_multipliers(name, 16))
        assert math.isclose(float(np.sqrt(np.mean(eta**2))), 1.0, rel_tol=1e-12)
    assert (
        block_lr_multipliers("increasing", 4)[0]
        < block_lr_multipliers("increasing", 4)[-1]
    )
    c = dict(
        _base(),
        depths=[4],
        seeds=[0],
        methods=["ranking_ffa"],
        optimizers=["SGD", "Adam"],
        block_lr_schedules=["uniform", "decreasing"],
    )
    jobs = make_jobs(c)
    assert {(j["optimizer"], j["block_lr_schedule"]) for j in jobs} == {
        ("SGD", "uniform"),
        ("SGD", "decreasing"),
        ("Adam", "uniform"),
        ("Adam", "decreasing"),
    }


def test_preconditioned_cue_matches_manual_adam_direction():
    torch.manual_seed(0)
    w1 = torch.nn.Parameter(torch.randn(3, 3))
    w2 = torch.nn.Parameter(torch.randn(3, 3))
    opt = torch.optim.Adam([{"params": [w1]}, {"params": [w2]}], lr=1e-2)
    (w1.square().sum() + (w2**3).sum()).backward()
    opt.step()
    g = [(torch.randn(3, 3),), (torch.randn(3, 3),)]
    b = [(torch.randn(3, 3),), (torch.randn(3, 3),)]
    out = preconditioned_cue([[w1], [w2]], g, b, opt)
    D = O = 0.0
    for w, (gj,), (bj,) in zip((w1, w2), g, b):
        st = opt.state[w]
        vhat = st["exp_avg_sq"].double() / (1 - 0.999 ** float(st["step"]))
        direction = gj.double() / (vhat.sqrt() + 1e-8)
        D += float((bj.double() * direction).sum())
        O += float(bj.double().norm() * direction.norm())
    assert out["preconditioner"] == "adam_second_moment"
    assert math.isclose(out["preconditioned_CUE"], D / O, rel_tol=1e-10)
    sgd = torch.optim.SGD([w1, w2], lr=0.1)
    raw = preconditioned_cue([[w1], [w2]], g, b, sgd)
    assert raw["preconditioner"] == "raw"


def test_gpu_configs_with_placeholders_refuse_to_plan():
    for name in (
        "g2_depth_main",
        "g3_first_order",
        "g4_geometry",
        "g4_adam",
        "g5_residual_cnn_L16",
        "g6_fashion_mnist",
        "g6_cifar100",
    ):
        c = json.loads((CONFIGS / f"{name}.json").read_text())
        with pytest.raises(ValueError, match="placeholder"):
            make_jobs(c)
    counts = {
        "g1_lr_grid": 160,
        "g1b_adam_lr_grid": 10,
        "g5_residual_cnn_lr_grid_L4": 12,
        "g5_residual_cnn_lr_grid_L8": 12,
        "g5_residual_cnn_lr_grid_L16": 12,
        "g6_fashion_mnist_lr_grid": 48,
        "g6_cifar100_lr_grid": 48,
    }
    for name, count in counts.items():
        jobs = make_jobs(load_config(CONFIGS / f"{name}.json"))
        assert len(jobs) == count, name


def test_direct_ffa_gradient_is_exactly_direct_credit():
    from credit_coordination.diagnostics import aggregate_diagnostics
    from credit_coordination.interventions import gradients_for_task_and_local
    from credit_coordination.models import TheoryResidualMLP
    from credit_coordination.objectives import direct_credit_loss

    torch.manual_seed(7)
    model = TheoryResidualMLP(depth=5, width=6, input_dim=9, classes=4).double()
    x = torch.randn(8, 9, dtype=torch.float64)
    y = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    neg = (y + 1) % 4
    _, params, g, b, d = gradients_for_task_and_local(
        model, x, y, neg, local_kind="direct"
    )
    # Training-path gradient: one backward of the summed objective.
    margins, _, _ = model.margins(x, y, neg, detach_between=True)
    flat = [p for block in params for p in block]
    trained = torch.autograd.grad(direct_credit_loss(margins), flat, allow_unused=True)
    k = 0
    for block_g, block_d in zip(g, d):
        for gj, dj in zip(block_g, block_d):
            tj = trained[k]
            k += 1
            tj = torch.zeros_like(dj) if tj is None else tj
            assert torch.allclose(gj, dj, atol=1e-12, rtol=0)
            assert torch.allclose(tj, dj, atol=1e-12, rtol=0)
    diag = aggregate_diagnostics(model, x, y, neg, local_kind="direct", goodness_pairs=0)
    assert abs(diag.X) <= 1e-10 * max(1.0, abs(diag.O))
    assert math.isclose(diag.CUE, diag.CUE_direct, rel_tol=1e-9)
    assert diag.mismatch_norm_ratio < 1e-9


def test_direct_ffa_trains_and_is_planned():
    c = dict(_base(), methods=["direct_ffa"], depths=[4], seeds=[0])
    assert make_jobs(c)[0]["method"] == "direct_ffa"
