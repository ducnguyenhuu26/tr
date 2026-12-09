"""Exact, norm-preserving transforms for matrix-valued optimizer updates.

Transforms operate on the input device; callers own optimizer state and apply
the returned tensor to the same pre-update parameter snapshot.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import torch


def transform_update(
    update: torch.Tensor,
    mode: str = "interpolate",
    *,
    rho: float = 0.0,
    rank: int | None = None,
) -> torch.Tensor:
    if update.ndim < 2:
        raise ValueError("a matrix or convolution kernel is required")
    if mode not in ("interpolate", "truncate", "flat_rank"):
        raise ValueError(f"unknown spectral mode: {mode}")
    if mode == "interpolate" and not 0 <= rho <= 1:
        raise ValueError("rho must be in [0, 1]")
    matrix = update.detach().reshape(update.shape[0], -1)
    max_rank = min(matrix.shape)
    if mode != "interpolate" and (rank is None or not 1 <= rank <= max_rank):
        raise ValueError("rank must be between 1 and the smaller matrix dimension")
    if mode == "interpolate" and rho == 0:
        return update.clone()
    # Training transforms and diagnostics use FP32. FP64 inputs remain available
    # for explicit reference checks and cancellation-sensitive experiments.
    work = matrix.to(torch.float64 if matrix.dtype == torch.float64 else torch.float32)
    if not torch.isfinite(work).all():
        raise ValueError("nonfinite update")
    if torch.count_nonzero(work) == 0:
        return update.clone()
    u, s, vh = torch.linalg.svd(work, full_matrices=False)
    if mode == "interpolate":
        target = ((1 - rho) * s.square() + rho * s.square().mean()).sqrt()
    else:
        target = torch.zeros_like(s)
        if mode == "truncate":
            target[:rank] = s[:rank]
            target = target * (
                torch.linalg.vector_norm(s) / torch.linalg.vector_norm(target)
            )
        else:
            target[:rank] = torch.linalg.vector_norm(s) / (rank**0.5)
    return ((u * target.unsqueeze(0)) @ vh).reshape_as(update).to(update.dtype)


@torch.no_grad()
def spectral_optimizer_step(
    optimizer,
    parameters: Iterable[torch.nn.Parameter],
    rho: float,
    *,
    collect: bool = False,
    depth: int = 1,
    task_gradients=None,
    blocks=None,
):
    """Advance once and transform convolution deltas without changing optimizer state.

    Collection computes full-parameter raw/applied update alignment and detailed
    per-convolution spectra. Training steps do neither unless explicitly selected.
    """
    if not 0 <= rho <= 1:
        raise ValueError("rho must be in [0, 1]")
    if depth < 1:
        raise ValueError("depth must be positive")
    owned = list(parameters)
    if not owned:
        raise ValueError("spectral optimizer requires owned parameters")
    if blocks is None:
        physical_blocks = [[parameter] for parameter in owned]
    else:
        physical_blocks = [list(block) for block in blocks]
        if len(physical_blocks) != depth:
            raise ValueError("physical block count must match depth")
        flattened = [parameter for block in physical_blocks for parameter in block]
        if len({id(parameter) for parameter in flattened}) != len(flattened):
            raise ValueError("physical parameter ownership must be unique")
        if {id(parameter) for parameter in flattened} != {
            id(parameter) for parameter in owned
        }:
            raise ValueError("physical blocks must own every optimizer parameter once")
    if rho == 0 and not collect:
        optimizer.step()
        return None

    if not collect:
        convolutional = [
            parameter
            for parameter in owned
            if parameter.ndim == 4 and parameter.grad is not None
        ]
        previous = [parameter.detach().clone() for parameter in convolutional]
        optimizer.step()
        for parameter, old in zip(convolutional, previous):
            delta = parameter.detach() - old
            parameter.copy_(old + transform_update(delta, rho=rho))
        return None

    if task_gradients is None:
        raise ValueError("collection requires explicit full-task gradients")

    before = [parameter.detach().clone() for parameter in owned]
    if isinstance(task_gradients, Mapping):
        if len(task_gradients) != len(owned):
            raise ValueError("task gradient mapping must cover owned parameters")
        gradients = []
        for parameter in owned:
            gradient = (
                task_gradients[id(parameter)]
                if id(parameter) in task_gradients
                else task_gradients.get(parameter)
            )
            gradients.append(None if gradient is None else gradient.detach().clone())
    else:
        if len(task_gradients) != len(owned):
            raise ValueError("task gradients must align with owned parameters")
        gradients = [None if g is None else g.detach().clone() for g in task_gradients]
    gradient_by_id = {id(parameter): grad for parameter, grad in zip(owned, gradients)}
    conv_indices = [
        index
        for index, parameter in enumerate(owned)
        if parameter.ndim == 4 and (rho > 0 or collect) and parameter.grad is not None
    ]
    optimizer.step()

    raw_deltas = [parameter.detach() - old for parameter, old in zip(owned, before)]
    delta_by_id = {id(parameter): delta for parameter, delta in zip(owned, raw_deltas)}
    if rho > 0:
        for index in conv_indices:
            parameter = owned[index]
            parameter.copy_(
                before[index] + transform_update(raw_deltas[index], rho=rho)
            )
    # Measure the applied update only after the spectral writeback. This captures
    # both the transformed direction and any rounding in the stored parameter.
    applied_delta_by_id = {
        id(parameter): parameter.detach() - old for parameter, old in zip(owned, before)
    }

    # Concatenated-vector reductions are evaluated without materializing the
    # vector and include all block-owned trainable tensors (including stems).
    block_metrics = []
    d_value = torch.zeros((), dtype=torch.float64, device=owned[0].device)
    o_value = torch.zeros_like(d_value)
    applied_d = torch.zeros_like(d_value)
    applied_o = torch.zeros_like(d_value)
    for block_index, block in enumerate(physical_blocks):
        block_grads = [gradient_by_id[id(parameter)] for parameter in block]
        raw_directions = [-delta_by_id[id(parameter)] for parameter in block]
        applied_directions = [
            -applied_delta_by_id[id(parameter)] for parameter in block
        ]
        grad_norm_sq = torch.zeros_like(d_value)
        raw_norm_sq = torch.zeros_like(d_value)
        applied_norm_sq = torch.zeros_like(d_value)
        block_dot = torch.zeros_like(d_value)
        applied_dot = torch.zeros_like(d_value)
        for gradient, raw_u, applied_u in zip(
            block_grads, raw_directions, applied_directions
        ):
            raw64 = raw_u.to(torch.float64)
            applied64 = applied_u.to(torch.float64)
            raw_norm_sq += raw64.square().sum()
            applied_norm_sq += applied64.square().sum()
            if gradient is None:
                continue
            grad64 = gradient.to(torch.float64)
            grad_norm_sq += grad64.square().sum()
            block_dot += (grad64 * raw64).sum()
            applied_dot += (grad64 * applied64).sum()
        grad_norm = grad_norm_sq.clamp_min(0).sqrt()
        raw_norm = raw_norm_sq.clamp_min(0).sqrt()
        applied_norm = applied_norm_sq.clamp_min(0).sqrt()
        raw_block_o = grad_norm * raw_norm
        applied_block_o = grad_norm * applied_norm
        d_value += block_dot
        o_value += raw_block_o
        applied_d += applied_dot
        applied_o += applied_block_o
        block_metrics.append(
            {
                "block_id": block_index + 1,
                "task_gradient_norm": float(grad_norm),
                "raw_update_norm": float(raw_norm),
                "applied_update_norm": float(applied_norm),
                "raw_dot": float(block_dot),
                "applied_dot": float(applied_dot),
                "raw_O": float(raw_block_o),
                "applied_O": float(applied_block_o),
            }
        )

    spectral = []
    for index in conv_indices:
        raw = (
            raw_deltas[index].reshape(raw_deltas[index].shape[0], -1).to(torch.float32)
        )
        applied = (
            (owned[index].detach() - before[index]).reshape(raw.shape).to(torch.float32)
        )
        raw_s = torch.linalg.svdvals(raw)
        applied_s = torch.linalg.svdvals(applied)
        raw_tol = torch.finfo(raw.dtype).eps * max(raw.shape) * raw_s.max()
        applied_tol = (
            torch.finfo(applied.dtype).eps * max(applied.shape) * applied_s.max()
        )
        spectral.append(
            {
                "parameter_index": index,
                "raw_rank": int((raw_s > raw_tol).sum()),
                "applied_rank": int((applied_s > applied_tol).sum()),
                "raw_participation_rank": float(
                    raw_s.sum().square()
                    / raw_s.square().sum().clamp_min(torch.finfo(raw_s.dtype).tiny)
                ),
                "applied_participation_rank": float(
                    applied_s.sum().square()
                    / applied_s.square()
                    .sum()
                    .clamp_min(torch.finfo(applied_s.dtype).tiny)
                ),
                "raw_singular_values": raw_s.cpu().tolist(),
                "applied_singular_values": applied_s.cpu().tolist(),
                "raw_norm": float(torch.linalg.vector_norm(raw)),
                "applied_norm": float(torch.linalg.vector_norm(applied)),
                "rounding_norm_error": float(
                    (
                        torch.linalg.vector_norm(applied)
                        - torch.linalg.vector_norm(raw)
                    ).abs()
                ),
                "rounding_tolerance": float(
                    torch.finfo(applied.dtype).eps
                    * max(applied.shape)
                    * torch.linalg.vector_norm(raw).clamp_min(1.0)
                ),
            }
        )
    raw_o = float(o_value)
    applied_o_value = float(applied_o)
    return {
        "raw_D": depth * float(d_value),
        "raw_O": depth * raw_o,
        "raw_CUE": (
            float(d_value / o_value) if raw_o > 0 and torch.isfinite(o_value) else None
        ),
        "raw_cue_reason": (
            None
            if raw_o > 0 and torch.isfinite(o_value)
            else "raw task-alignment denominator is zero or nonfinite"
        ),
        "applied_D": depth * float(applied_d),
        "applied_O": depth * applied_o_value,
        "applied_CUE": (
            float(applied_d / applied_o)
            if applied_o_value > 0 and torch.isfinite(applied_o)
            else None
        ),
        "applied_cue_reason": (
            None
            if applied_o_value > 0 and torch.isfinite(applied_o)
            else "applied task-alignment denominator is zero or nonfinite"
        ),
        "block_metrics": block_metrics,
        "spectral_weights": spectral,
        "precision": "float32_svd_float64_scalar_reductions",
    }
