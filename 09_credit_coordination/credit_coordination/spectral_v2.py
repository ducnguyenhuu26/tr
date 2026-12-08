"""Exact, norm-preserving transforms for matrix-valued optimizer updates.

Transforms operate on the input device; callers own optimizer state and apply
the returned tensor to the same pre-update parameter snapshot.
"""

from __future__ import annotations

from collections.abc import Iterable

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

    before = [parameter.detach().clone() for parameter in owned]
    if collect and task_gradients is not None:
        if len(task_gradients) != len(owned):
            raise ValueError("task_gradients must align with owned parameters")
        gradients = [
            None if gradient is None else gradient.detach().clone()
            for gradient in task_gradients
        ]
    else:
        gradients = [
            None if parameter.grad is None else parameter.grad.detach().clone()
            for parameter in owned
        ]
    conv_indices = [
        index
        for index, parameter in enumerate(owned)
        if parameter.ndim == 4 and (rho > 0 or collect) and gradients[index] is not None
    ]
    optimizer.step()

    raw_deltas = [parameter.detach() - old for parameter, old in zip(owned, before)]
    if rho > 0:
        for index in conv_indices:
            parameter = owned[index]
            parameter.copy_(
                before[index] + transform_update(raw_deltas[index], rho=rho)
            )

    # The full partition is parameter-identity aligned, including biases,
    # normalization parameters, and the untransformed stem/readout.
    d_value = torch.zeros((), dtype=torch.float64, device=owned[0].device)
    o_value = torch.zeros_like(d_value)
    for gradient, raw_delta, parameter, old in zip(
        gradients, raw_deltas, owned, before
    ):
        if gradient is None:
            continue
        applied_delta = parameter.detach() - old
        grad64 = gradient.to(torch.float64)
        raw64 = raw_delta.to(torch.float64)
        applied64 = applied_delta.to(torch.float64)
        d_value += (grad64 * -raw64).sum()
        o_value += torch.linalg.vector_norm(grad64) * torch.linalg.vector_norm(raw64)
        # Retain applied values separately; the raw O is defined by the raw
        # direction and the applied O by the applied direction.
    applied_d = torch.zeros_like(d_value)
    applied_o = torch.zeros_like(o_value)
    for gradient, parameter, old in zip(gradients, owned, before):
        if gradient is None:
            continue
        grad64 = gradient.to(torch.float64)
        applied64 = (parameter.detach() - old).to(torch.float64)
        applied_d += (grad64 * -applied64).sum()
        applied_o += torch.linalg.vector_norm(grad64) * torch.linalg.vector_norm(
            applied64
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
            }
        )
    raw_o = float(o_value)
    applied_o_value = float(applied_o)
    return {
        "raw_D": depth * float(d_value),
        "raw_O": depth * raw_o,
        "raw_CUE": float(d_value / o_value) if raw_o > 0 else None,
        "applied_D": depth * float(applied_d),
        "applied_O": depth * applied_o_value,
        "applied_CUE": float(applied_d / applied_o) if applied_o_value > 0 else None,
        "spectral_weights": spectral,
        "precision": "float32_svd_float64_scalar_reductions",
    }
