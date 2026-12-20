from __future__ import annotations
import math
import random
from typing import Callable, Sequence
import numpy as np
import torch
from .objectives import direct_credit_loss, pair_loss, pair_residual, threshold_loss

TensorBlocks = Sequence[Sequence[torch.Tensor]]


def _dot(a, b):
    return sum(
        (
            x.reshape(-1).to(torch.float64).dot(y.reshape(-1).to(torch.float64))
            for x, y in zip(a, b)
        ),
        torch.zeros((), dtype=torch.float64, device=a[0].device),
    )


def _norm(a):
    return _dot(a, a).clamp_min(0).sqrt()


def _clone_blocks(blocks):
    return [[x.detach().clone() for x in b] for b in blocks]


def _flatten(blocks):
    return torch.cat([x.reshape(-1) for block in blocks for x in block])


def matched_norm_directions(g: TensorBlocks, b: TensorBlocks):
    if len(g) != len(b):
        raise ValueError("local and task gradients must have same block count")
    oracle = []
    errors = []
    for gj, bj in zip(g, b):
        ng, nb = _norm(gj), _norm(bj)
        # A zero task-gradient block has no oracle direction. Fall back to that
        # block's local direction so the matched-norm comparison stays defined.
        uj = [
            (x * (ng / nb).to(x.dtype) if float(nb) > 0 else y.detach().clone())
            for x, y in zip(bj, gj)
        ]
        oracle.append(uj)
        errors.append(abs(float(_norm(uj) - ng)))
    return oracle, errors


def directional_curvature(
    task: torch.Tensor,
    parameters: Sequence[torch.Tensor],
    direction: Sequence[torch.Tensor],
):
    """Exact directional HVP curvature with a detached direction."""
    grads = torch.autograd.grad(
        task, parameters, create_graph=True, retain_graph=True, allow_unused=True
    )
    safe = [torch.zeros_like(p) if g is None else g for p, g in zip(parameters, grads)]
    v = [q.detach() for q in direction]
    first = sum((g * q).sum() for g, q in zip(safe, v))
    hv = torch.autograd.grad(first, parameters, retain_graph=True, allow_unused=True)
    return float(
        sum(
            ((torch.zeros_like(p) if h is None else h) * q).sum()
            for p, h, q in zip(parameters, hv, v)
        ).detach()
    )


def evaluate_matched_steps(
    model,
    task_fn: Callable[[], torch.Tensor],
    block_params: Sequence[Sequence[torch.nn.Parameter]],
    g: TensorBlocks,
    b: TensorBlocks,
    reference_lr: float,
    multipliers=(0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0),
    compute_curvature=True,
    seed=0,
):
    """Same-checkpoint local/oracle finite steps, with complete parameter/buffer/mode/RNG restoration."""
    params = [p for block in block_params for p in block]
    gflat = [x for block in g for x in block]
    bflat = [x for block in b for x in block]
    if len(params) != len(gflat) or len(params) != len(bflat):
        raise ValueError("gradient tensors do not align with parameter ownership")
    oracle, norm_errors = matched_norm_directions(g, b)
    D = sum(
        (_dot(bj, gj) for bj, gj in zip(b, g)),
        torch.zeros((), dtype=torch.float64, device=params[0].device),
    )
    O = sum((_norm(bj) * _norm(gj) for bj, gj in zip(b, g)), torch.zeros_like(D))
    cue = float(D / O) if float(O) > 0 else None
    module_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    mode = model.training
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    base = [p.detach().clone() for p in params]
    rows = []
    generator = torch.Generator(device=params[0].device).manual_seed(int(seed))
    random_blocks = []
    for gj, bj in zip(g, b):
        noise = [
            torch.randn(q.shape, dtype=q.dtype, device=q.device, generator=generator)
            for q in bj
        ]
        nnorm = _norm(noise)
        gnorm = _norm(gj)
        random_blocks.append(
            [
                (
                    q * (gnorm / nnorm).to(q.dtype)
                    if float(nnorm) > 0
                    else torch.zeros_like(q)
                )
                for q in noise
            ]
        )
    bnorm = _norm(bflat)
    gnorm = _norm(gflat)
    global_scale = (gnorm / bnorm) if float(bnorm) > 0 else torch.ones_like(bnorm)
    scalar_task = (
        [q * global_scale.to(q.dtype) for q in bflat]
        if float(bnorm) > 0
        else [q.detach().clone() for q in gflat]
    )
    directions = {
        "raw_local": gflat,
        "matched_norm_oracle": [x for block in oracle for x in block],
        "matched_norm_random": [x for block in random_blocks for x in block],
        "global_scalar_task": scalar_task,
    }
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    curvature = {}
    try:
        model.eval()
        task_before = float(task_fn().detach())
        direction_info = {}
        for name, direction in directions.items():
            slope = float(sum((q * r).sum() for q, r in zip(bflat, direction)).detach())
            if name == "matched_norm_random":
                error = max(
                    (
                        abs(float(_norm(blk_g) - _norm(blk_d)))
                        for blk_g, blk_d in zip(g, random_blocks)
                    ),
                    default=0.0,
                )
            elif name == "global_scalar_task":
                error = abs(float(_norm(direction) - _norm(gflat)))
            elif name == "matched_norm_oracle":
                error = max(norm_errors, default=0.0)
            else:
                error = 0.0
            direction_info[name] = (slope, error)
        if compute_curvature:
            for name, direction in directions.items():
                curvature[name] = directional_curvature(task_fn(), params, direction)
        with torch.no_grad():
            for name, direction in directions.items():
                slope, direction_error = direction_info[name]
                for mult in multipliers:
                    alpha = float(mult) * float(reference_lr)
                    if alpha == 0:
                        after = task_before
                    else:
                        for p, w, v in zip(params, base, direction):
                            p.copy_(w - alpha * v.detach())
                        after = float(task_fn().detach())
                    predicted = alpha * slope
                    rows.append(
                        {
                            "direction": name,
                            "alpha": alpha,
                            "alpha_multiplier": float(mult),
                            "task_before": task_before,
                            "task_after": after,
                            "predicted_reduction": predicted,
                            "actual_reduction": task_before - after,
                            "curvature": curvature.get(name),
                            "norm_match_error_max": direction_error,
                            "CUE_small_step_reference": (
                                cue if name == "matched_norm_oracle" else None
                            ),
                        }
                    )
                    for p, w in zip(params, base):
                        p.copy_(w)
    finally:
        with torch.no_grad():
            for p, w in zip(params, base):
                p.copy_(w)
        model.load_state_dict(module_state)
        model.train(mode)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_rng)
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    return rows


def metric_interventions(p: TensorBlocks, g: TensorBlocks, d: TensorBlocks, depth: int):
    """Bounded depth weights with the actual weighted update-direction norm preserved."""
    if depth != len(p) or len(g) != depth or len(d) != depth:
        raise ValueError("intervention depth mismatch")
    schedules = {
        "uniform": torch.ones(depth, dtype=torch.float64),
        "increasing_bounded": torch.linspace(0.5, 1.5, depth, dtype=torch.float64),
        "decreasing_bounded": torch.linspace(1.5, 0.5, depth, dtype=torch.float64),
    }
    baseline_sq = sum(float(_dot(gj, gj)) for gj in g)
    baseline_norm = math.sqrt(max(baseline_sq, 0.0))
    rows = []
    for name, eta in schedules.items():
        weighted_sq = sum(
            float(eta[j]) ** 2 * float(_dot(g[j], g[j])) for j in range(depth)
        )
        scale = (
            math.sqrt(baseline_sq / weighted_sq)
            if weighted_sq > 0 and baseline_sq > 0
            else 1.0
        )
        eta = eta * scale
        weighted_norm = math.sqrt(
            max(
                sum(float(eta[j]) ** 2 * float(_dot(g[j], g[j])) for j in range(depth)),
                0.0,
            )
        )
        raw_D = raw_O = 0.0
        for j in range(depth):
            raw_D += float(eta[j]) * float(_dot(p[j], g[j]))
            raw_O += float(eta[j]) * float(_norm(p[j]) * _norm(g[j]))
        B = float(eta[0]) * 0.5 * float(_dot(p[0], p[0]))
        Q = 0.5 * sum(float(eta[j]) * float(_dot(d[j], d[j])) for j in range(depth))
        V = 0.5 * sum(
            float(eta[j]) * float(_dot(p[j], p[j]))
            - float(eta[j - 1])
            * float(
                _dot(
                    [a - b for a, b in zip(p[j - 1], d[j - 1])],
                    [a - b for a, b in zip(p[j - 1], d[j - 1])],
                )
            )
            for j in range(1, depth)
        )
        X = sum(
            float(eta[j]) * float(_dot(p[j], [a - b for a, b in zip(g[j], d[j])]))
            for j in range(depth)
        )
        rows.append(
            {
                "treatment": name,
                "eta": eta.tolist(),
                "D": raw_D,
                "O": raw_O,
                "CUE": raw_D / raw_O if raw_O > 0 else None,
                "B": B,
                "Q": Q,
                "V": V,
                "X": X,
                "normalization_scale": scale,
                "baseline_update_direction_norm": baseline_norm,
                "weighted_update_direction_norm": weighted_norm,
                "update_norm_ratio": (
                    weighted_norm / baseline_norm if baseline_norm > 0 else 1.0
                ),
                "total_update_budget_preserved": math.isclose(
                    weighted_norm, baseline_norm, rel_tol=1e-10, abs_tol=1e-12
                ),
            }
        )
    return rows


def gradients_for_task_and_local(
    model, x, y_pos, y_neg, local_kind="ranking", threshold=2.0, actual_bp=False
):
    """Return same-state full aggregate-task and detached local gradient blocks."""
    L = len(model.blocks)
    margins, _, _ = model.margins(x, y_pos, y_neg, False)
    task = pair_loss(torch.stack(margins).mean(0))
    block_params = [list(block.parameters()) for block in model.blocks]
    flat = [p for block in block_params for p in block]
    bg = torch.autograd.grad(task, flat, retain_graph=True, allow_unused=True)
    b = []
    offset = 0
    for block in block_params:
        b.append(
            tuple(
                (torch.zeros_like(p) if v is None else v).detach()
                for p, v in zip(block, bg[offset : offset + len(block)])
            )
        )
        offset += len(block)
    local_m, local_pos, local_neg = model.margins(x, y_pos, y_neg, True)
    s = pair_residual(torch.stack(margins).mean(0))
    g = []
    d = []
    for j, (block, m) in enumerate(zip(block_params, local_m)):
        if local_kind == "ranking":
            loss = pair_loss(m)
        elif local_kind == "direct":
            loss = direct_credit_loss(local_m)
        else:
            loss = threshold_loss(
                model.goodness(local_pos[j]), model.goodness(local_neg[j]), threshold
            )
        v = torch.autograd.grad(loss, block, retain_graph=True, allow_unused=True)
        direct = torch.autograd.grad(
            (s * m).sum(), block, retain_graph=j < L - 1, allow_unused=True
        )
        g.append(
            tuple(
                (torch.zeros_like(p) if q is None else q).detach()
                for p, q in zip(block, v)
            )
        )
        d.append(
            tuple(
                (torch.zeros_like(p) if q is None else q).detach()
                for p, q in zip(block, direct)
            )
        )
    return task, block_params, g, b, d
