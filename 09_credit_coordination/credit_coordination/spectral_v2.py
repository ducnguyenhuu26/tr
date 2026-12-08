"""Exact, norm-preserving transforms for matrix-valued optimizer updates.

Transforms operate on the input device; callers own optimizer state and apply
the returned tensor to the same pre-update parameter snapshot.
"""
from __future__ import annotations
import torch


def transform_update(update: torch.Tensor, mode: str = "interpolate", *, rho: float = 0., rank: int | None = None) -> torch.Tensor:
    if update.ndim < 2:
        raise ValueError("a matrix or convolution kernel is required")
    if mode not in ("interpolate", "truncate", "flat_rank"):
        raise ValueError(f"unknown spectral mode: {mode}")
    if mode == "interpolate" and not 0 <= rho <= 1:
        raise ValueError("rho must be in [0, 1]")
    matrix=update.detach().reshape(update.shape[0],-1)
    max_rank=min(matrix.shape)
    if mode != "interpolate" and (rank is None or not 1 <= rank <= max_rank):
        raise ValueError("rank must be between 1 and the smaller matrix dimension")
    if mode == "interpolate" and rho == 0:
        return update.clone()
    work=matrix.to(torch.float64 if matrix.dtype==torch.float64 else torch.float32)
    if not torch.isfinite(work).all():
        raise ValueError("nonfinite update")
    if torch.count_nonzero(work)==0:
        return update.clone()
    u,s,vh=torch.linalg.svd(work,full_matrices=False)
    if mode == "interpolate":
        target=((1-rho)*s.square()+rho*s.square().mean()).sqrt()
    else:
        target=torch.zeros_like(s)
        if mode == "truncate":
            target[:rank]=s[:rank]
            target=target*(torch.linalg.vector_norm(s)/torch.linalg.vector_norm(target))
        else:
            target[:rank]=torch.linalg.vector_norm(s)/(rank**.5)
    return ((u*target.unsqueeze(0))@vh).reshape_as(update).to(update.dtype)

@torch.no_grad()
def spectral_optimizer_step(optimizer, parameters, rho:float):
    """Advance optimizer once, then transform only convolution-weight deltas."""
    if not 0 <= rho <= 1: raise ValueError("rho must be in [0, 1]")
    conv=[p for p in parameters if p.ndim==4 and p.grad is not None]
    before=[p.detach().clone() for p in conv] if rho else []
    optimizer.step()
    for p,old in zip(conv,before):
        delta=p.detach()-old
        p.copy_(old+transform_update(delta,rho=rho))
