from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import math
import torch

TensorBlock = Sequence[torch.Tensor]


def _dot(a: TensorBlock, b: TensorBlock) -> torch.Tensor:
    if len(a) != len(b):
        raise ValueError("gradient blocks have different tensor counts")
    if not a:
        raise ValueError("parameter block cannot be empty")
    return sum(
        (
            x.reshape(-1).to(torch.float64).dot(y.reshape(-1).to(torch.float64))
            for x, y in zip(a, b)
        ),
        torch.zeros((), dtype=torch.float64, device=a[0].device),
    )


def _norm(a: TensorBlock) -> torch.Tensor:
    return _dot(a, a).clamp_min(0).sqrt()


@dataclass
class BalanceResult:
    D: float
    O: float
    CUE: float | None
    B: float
    Q: float
    V: float
    X: float
    balance_error_abs: float
    balance_error_scaled: float
    terminal_residual: float
    layers: list[dict[str, float]]
    valid: bool
    invalid_reason: str | None = None
    # Coordination/mismatch separation (frozen spec v1, see docs/FORMULATION.md).
    O_direct: float | None = None
    CUE_direct: float | None = None
    mismatch_norm_ratio: float | None = None
    layer_cos_min: float | None = None
    frac_layers_negative_cos: float | None = None
    negative_budget_share: float | None = None

    def coordination_fields(self) -> dict:
        """Report-ready extras: e=0 counterfactual CUE and per-layer conflict summary."""
        return {
            "O_direct": self.O_direct,
            "CUE_direct": self.CUE_direct,
            "mismatch_norm_ratio": self.mismatch_norm_ratio,
            "layer_cos_min": self.layer_cos_min,
            "frac_layers_negative_cos": self.frac_layers_negative_cos,
            "negative_budget_share": self.negative_budget_share,
        }


def balance_from_gradients(
    p: Sequence[TensorBlock], g: Sequence[TensorBlock], d: Sequence[TensorBlock]
) -> BalanceResult:
    """Matrix-free parameter-space balance. Inputs are detached block gradients."""
    L = len(p)
    if L == 0 or len(g) != L or len(d) != L:
        raise ValueError("p, g, d must have the same nonzero depth")
    for blocks in (p, g, d):
        for j, block in enumerate(blocks):
            if not block or any(not torch.isfinite(t).all() for t in block):
                raise ValueError(f"nonfinite or empty tensor at block {j}")
            if any(x.shape != y.shape for x, y in zip(block, p[j])):
                raise ValueError(f"block shape mismatch at layer {j}")
    dots = [_dot(pj, gj) for pj, gj in zip(p, g)]
    norms_p = [_norm(x) for x in p]
    norms_g = [_norm(x) for x in g]
    norms_d = [_norm(x) for x in d]
    D = sum(dots, torch.zeros_like(dots[0]))
    O = sum((a * b for a, b in zip(norms_p, norms_g)), torch.zeros_like(D))
    B = 0.5 * _dot(p[0], p[0])
    Q = 0.5 * sum((x * x for x in norms_d), torch.zeros_like(D))
    v_incs = []
    V = torch.zeros_like(D)
    for j in range(1, L):
        prev = [x - y for x, y in zip(p[j - 1], d[j - 1])]
        inc = 0.5 * (_dot(p[j], p[j]) - _dot(prev, prev))
        v_incs.append(inc)
        V = V + inc
    X = sum(
        (_dot(pj, [x - y for x, y in zip(gj, dj)]) for pj, gj, dj in zip(p, g, d)),
        torch.zeros_like(D),
    )
    err = (D - (B + Q + V + X)).abs()
    scale = max(
        float(O),
        abs(float(B)) + abs(float(Q)) + abs(float(V)) + abs(float(X)),
        torch.finfo(torch.float64).tiny,
    )
    terminal = float(_norm([x - y for x, y in zip(p[-1], d[-1])]))
    layers = []
    for j, (pj, gj, dj) in enumerate(zip(p, g, d)):
        dp = float(dots[j])
        pg = float(norms_p[j] * norms_g[j])
        cos = dp / pg if pg > 0 else math.nan
        layers.append(
            dict(
                layer_id=j + 1,
                dot_pg=dp,
                mismatch_increment=float(_dot(pj, [x - y for x, y in zip(gj, dj)])),
                g_norm=float(norms_g[j]),
                b_norm=float(norms_p[j]) / L,
                d_norm=float(norms_d[j]),
                local_cos=cos,
                variation_increment=float(v_incs[j - 1]) if j else 0.0,
                suffix_credit_norm=float(_norm([x - y for x, y in zip(pj, dj)])),
            )
        )
    valid = float(O) > 0 and math.isfinite(float(O))
    reason = None if valid else "O is zero or nonfinite; CUE undefined"
    # e=0 counterfactual: replace each local derivative g_j by the direct task
    # credit d_j (same residual as T). Then D - X = B + Q + V exactly.
    O_direct = sum((a * b for a, b in zip(norms_p, norms_d)), torch.zeros_like(D))
    cue_direct = (
        float((D - X) / O_direct)
        if float(O_direct) > 0 and math.isfinite(float(O_direct))
        else None
    )
    g_sq = sum((x * x for x in norms_g), torch.zeros_like(D))
    mis_sq = sum(
        (
            _dot([a - c for a, c in zip(gj, dj)], [a - c for a, c in zip(gj, dj)])
            for gj, dj in zip(g, d)
        ),
        torch.zeros_like(D),
    )
    mismatch_ratio = float((mis_sq / g_sq).sqrt()) if float(g_sq) > 0 else None
    cosines = [row["local_cos"] for row in layers if math.isfinite(row["local_cos"])]
    result = BalanceResult(
        float(D),
        float(O),
        float(D / O) if valid else None,
        float(B),
        float(Q),
        float(V),
        float(X),
        float(err),
        float(err) / scale,
        terminal,
        layers,
        valid,
        reason,
        O_direct=float(O_direct),
        CUE_direct=cue_direct,
        mismatch_norm_ratio=mismatch_ratio,
        layer_cos_min=min(cosines) if cosines else None,
        frac_layers_negative_cos=(
            sum(c < 0 for c in cosines) / len(cosines) if cosines else None
        ),
        # Share of the budget held by blocks that oppose the task (spec v1.2, RQ4).
        negative_budget_share=(
            sum(
                float(a * b)
                for dot, a, b in zip(dots, norms_p, norms_g)
                if float(dot) < 0
            )
            / float(O)
            if valid
            else None
        ),
    )
    return result
