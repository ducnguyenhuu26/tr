import math

import torch

from credit_coordination.balance import balance_from_gradients
from credit_coordination.verification import circle_case


def _blocks(values):
    return [(torch.tensor(v, dtype=torch.float64),) for v in values]


def test_cue_direct_equals_cue_when_local_equals_direct():
    p = _blocks([[1.0, 0.5], [0.4, -0.2], [0.3, 0.1]])
    d = _blocks([[0.6, 0.5], [0.1, -0.4], [0.3, 0.1]])  # p_L == d_L
    bal = balance_from_gradients(p, d, d)
    assert abs(bal.X) < 1e-15
    assert math.isclose(bal.CUE, bal.CUE_direct, rel_tol=1e-12)
    assert bal.mismatch_norm_ratio == 0.0


def test_cue_direct_isolates_objective_mismatch():
    p = _blocks([[1.0, 0.0], [0.5, 0.5]])
    d = _blocks([[0.5, 0.0], [0.5, 0.5]])
    g = _blocks([[0.0, 3.0], [-0.5, 2.5]])  # mostly orthogonal common-mode drive
    bal = balance_from_gradients(p, g, d)
    # D - X = B + Q + V is unchanged by g; CUE_direct ignores the local objective.
    assert math.isclose(
        bal.CUE_direct * bal.O_direct, bal.B + bal.Q + bal.V, rel_tol=1e-12
    )
    assert bal.CUE < bal.CUE_direct
    assert bal.mismatch_norm_ratio > 0.9
    assert bal.frac_layers_negative_cos == 0.0


def test_circle_construction_contains_conflicting_layers():
    """Theorem 3's circle is not conflict-free: some local cosines are negative."""
    for L in (8, 16, 32):
        row = circle_case(L)
        assert math.isclose(
            row["CUE"], L * math.sin(math.pi / (2 * L)) ** 2, rel_tol=1e-8
        )
    blocks = [
        [math.cos(2 * math.pi * j / 16), math.sin(2 * math.pi * j / 16)]
        for j in range(1, 17)
    ]
    a = torch.tensor(blocks, dtype=torch.float64)
    suffix = torch.flip(torch.cumsum(torch.flip(a, [0]), 0), [0])
    cos = (suffix * a).sum(1) / (suffix.norm(dim=1) * a.norm(dim=1))
    assert float(cos.min()) < -0.9
