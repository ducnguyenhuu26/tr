"""Turning bounds for credit utilization (docs/THEORY_TURNING.md), common metric."""

import math

import numpy as np
import pytest


def angle(u, v):
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return 2 * np.arctan2(
        np.linalg.norm(u - v, axis=-1), np.linalg.norm(u + v, axis=-1)
    )


def profile(a):
    """CUE, credit turning, turning of the accumulated credit, smallest contribution."""
    s = np.cumsum(a[..., ::-1, :], axis=-2)[..., ::-1, :]
    dot = (s * a).sum(-1)
    budget = np.linalg.norm(s, axis=-1) * np.linalg.norm(a, axis=-1)
    omega = angle(a[..., :-1, :], a[..., 1:, :]).sum(-1)
    theta = angle(s[..., :-1, :], s[..., 1:, :]).sum(-1)
    return dot.sum(-1) / budget.sum(-1), omega, theta, dot.min(-1)


def planar(angles, size=1.0):
    return np.stack([np.cos(angles), np.sin(angles)], -1) * np.reshape(size, (-1, 1))


@pytest.mark.parametrize("dim", [2, 3, 8])
@pytest.mark.parametrize("depth", [2, 5, 30])
def test_bounds_hold_for_random_profiles(dim, depth):
    rng = np.random.default_rng(depth * 10 + dim)
    seen = [0, 0]
    for scale in (0.05, 0.2, 0.6):
        steps = rng.normal(size=(1500, depth, dim)) * scale * rng.random((1500, 1, 1))
        steps[:, 0] = rng.normal(size=(1500, dim))
        a = np.cumsum(steps, 1)
        a /= np.linalg.norm(a, axis=-1, keepdims=True)
        a *= np.exp(2 * rng.normal(size=(1500, depth, 1)) * rng.random((1500, 1, 1)))
        cue, omega, theta, low = profile(a)
        small, aligned = omega < math.pi, low >= 0
        assert (cue[small] >= np.cos(omega[small] / 2) ** 2 - 1e-9).all()
        assert (cue[aligned] >= 1 / (1 + 2 * theta[aligned]) - 1e-9).all()
        assert (theta <= omega + 1e-6).all()
        seen = [seen[0] + small.sum(), seen[1] + aligned.sum()]
    assert min(seen) > 500


@pytest.mark.parametrize("omega", [0.5, 2.0, math.pi, 5.0])
def test_uniform_turning_has_the_closed_form(omega):
    depth = 4096
    cue = profile(planar(np.arange(depth) * omega / depth))[0]
    assert cue == pytest.approx(math.cos(omega / 4) ** 2, abs=1e-3)


def test_full_turn_recovers_the_circle_of_the_paper():
    for depth in (4, 16, 64):
        cue = profile(planar(2 * math.pi * np.arange(depth) / depth))[0]
        assert cue == pytest.approx(depth * math.sin(math.pi / (2 * depth)) ** 2)


def test_pi_is_the_threshold_at_inverse_depth_scaling():
    """Turning at most chi/L per block with chi = 1.5 pi > pi already allows order 1/L."""
    scaled = []
    for depth in (60, 240, 960):
        chi, side = 1.5 * math.pi, depth // 6
        turn = depth - 2 * side
        angles = np.concatenate(
            [np.zeros(side), np.linspace(0, math.pi, turn), np.full(side, math.pi)]
        )
        assert np.diff(angles).max() <= chi / depth * 1.05
        size = np.concatenate([np.ones(side), np.full(turn, 1e-6), np.ones(side)])
        scaled.append(depth * profile(planar(angles, size))[0])
    assert max(scaled) < 10 and max(scaled) / min(scaled) < 1.2


def slow_turn(depth, exponent, chi=1.0):
    """Conflict-free profile: a semicircle, then an orbit around the origin."""
    turn = min(chi * depth**-exponent, depth**-0.5)
    x, t, orbit, credits = np.zeros(2), 0.0, False, []
    for _ in range(depth):
        u = np.array([math.cos(t), math.sin(t)])
        orbit = orbit or (len(credits) > 1 and x @ u <= 0)
        if orbit:
            step = 2 * math.asin(1 / (2 * np.hypot(*x)))
            c, s = math.cos(step), math.sin(step)
            u = np.array([c * x[0] - s * x[1], s * x[0] + c * x[1]]) - x
        x, t = x + u, t + turn
        credits.append(u)
    return np.array(credits[::-1])


@pytest.mark.parametrize("exponent,rate", [(0.75, -0.25), (0.5, -0.5), (0.0, -0.5)])
def test_conflict_free_rate_below_the_critical_exponent(exponent, rate):
    depths = (4096, 16384)
    values = [profile(slow_turn(depth, exponent)) for depth in depths]
    assert all(low > 0 for *_, low in values)
    slope = math.log(values[1][0] / values[0][0]) / math.log(4)
    assert slope == pytest.approx(rate, abs=0.07)


def test_critical_exponent_keeps_utilization():
    cues = [profile(slow_turn(depth, 1.0))[0] for depth in (64, 1024)]
    assert min(cues) >= math.cos(0.5) ** 2


def test_block_bound_without_a_common_metric():
    """c_j >= min_k cos(beta_kj, beta_jj) for arbitrary contributions."""
    rng = np.random.default_rng(1)
    for _ in range(500):
        beta = rng.normal(size=(6, 4)) * np.exp(rng.normal(size=(6, 1)))
        beta += 2 * rng.normal(size=4)
        cos = np.cos(angle(beta, beta[:1]))
        if cos.min() >= 0:
            assert np.cos(angle(beta.sum(0), beta[0])) >= cos.min() - 1e-9


@pytest.mark.parametrize("exponent", [1.0, 0.5, 0.0])
def test_measurement_agrees_with_the_diagnostics(exponent):
    import sys
    from pathlib import Path

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from measure_turning import turning

    from credit_coordination.diagnostics import aggregate_diagnostics
    from credit_coordination.models import TheoryResidualMLP

    torch.manual_seed(4)
    model = TheoryResidualMLP(
        5, 8, input_dim=9, classes=4, residual_exponent=exponent
    ).double()
    x, y = torch.randn(12, 9, dtype=torch.float64), torch.arange(12) % 4
    neg = (y + 1) % 4
    got = turning(model, x, y, neg)
    want = aggregate_diagnostics(model, x, y, neg, local_kind="direct", goodness_pairs=0)
    assert got["cue"] == pytest.approx(want.CUE_direct, rel=1e-9)
    assert got["bound_first_metric"] <= got["cue_first_metric"] + 1e-9
    assert got["turning_net"] <= got["turning_path"] + 1e-9
    assert got["cosines"][-1] == pytest.approx(1.0)
    for cosine, widest in zip(got["cosines"], got["widest"]):
        if widest <= math.pi / 2:
            assert cosine >= math.cos(widest) - 1e-9
