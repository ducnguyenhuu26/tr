from __future__ import annotations
import torch
import torch.nn.functional as F


def pair_loss(margins: torch.Tensor) -> torch.Tensor:
    """Frozen paired-ranking objective: 2/B sum softplus(-m/2)."""
    if margins.ndim != 1 or margins.numel() == 0:
        raise ValueError("margins must be a nonempty [B] tensor")
    return (2.0 / margins.numel()) * F.softplus(-margins / 2).sum()


def pair_residual(margins: torch.Tensor) -> torch.Tensor:
    """Detached derivative of pair_loss with respect to its margin vector."""
    return -torch.sigmoid(-margins.detach() / 2) / margins.numel()


def threshold_loss(
    pos: torch.Tensor, neg: torch.Tensor, threshold: float = 2.0
) -> torch.Tensor:
    """Declared threshold-FFA softplus objective; positive/negative sums scaled by B."""
    if pos.shape != neg.shape or pos.ndim != 1 or pos.numel() == 0:
        raise ValueError("pos and neg must be nonempty [B] tensors of equal shape")
    return (
        F.softplus(threshold - pos).sum() + F.softplus(neg - threshold).sum()
    ) / pos.numel()
