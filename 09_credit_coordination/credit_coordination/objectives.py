from __future__ import annotations
import torch
import torch.nn.functional as F


def pair_loss(margins: torch.Tensor) -> torch.Tensor:
    """Frozen paired-ranking objective: 2/B sum softplus(-m/2)."""
    if margins.ndim != 1 or margins.numel() == 0:
        raise ValueError("margins must be a nonempty [B] tensor")
    return (2.0 / margins.numel()) * F.softplus(-margins / 2).sum()


def local_kind_for(method: str) -> str:
    """Diagnostic local objective that matches a training method."""
    if method in ALIGNED_METHODS:
        return "direct"
    return {"threshold_ffa": "threshold", "direct_ffa": "direct"}.get(method, "ranking")


def direct_credit_loss(local_margins) -> torch.Tensor:
    """Direct-credit FFA objective (FORMULATION v1.1).

    ``local_margins`` are the per-block margins of a forward pass whose block
    inputs are detached, so margin k depends on block k's parameters only. The
    loss is L * pair_loss(mean_k m_k): its gradient with respect to block j is
    exactly the direct credit d_j = sum_i s_i dm_{j,i}/dw_j with
    s = pair_residual(m_bar). The rule is forward-only: each block needs its own
    margin and one broadcast scalar per example, ell'(m_bar).
    """
    stacked = torch.stack(list(local_margins))
    return stacked.shape[0] * pair_loss(stacked.mean(0))


PLACED_METHODS = ("shared_first_ffa", "shared_last_ffa")
# Collaborative FF whose update is turned to the task gradient, at the same length, in
# every block or in an eighth of them (FORMULATION 17). A probe, not a local rule.
ALIGNED_METHODS = ("aligned_ffa", "aligned_first_ffa", "aligned_last_ffa")


def shared_blocks(method: str, depth: int) -> slice:
    """The eighth of the blocks that receives shared pair weights (FORMULATION 16)."""
    if depth % 8 or depth < 16:
        raise ValueError(f"{method} needs a depth of 16 or more, divisible by 8")
    count = depth // 8
    return slice(0, count) if "_first_" in method else slice(-count, None)


def align_updates(gradients, task_gradients, method: str):
    """Turn chosen block updates to the task gradient and keep every update norm."""
    chosen = slice(None)
    if method != "aligned_ffa":
        chosen = shared_blocks(method, len(gradients))
    own = torch.stack(list(gradients[chosen]))
    task = torch.stack(list(task_gradients[chosen]))
    own_norm = torch.linalg.vector_norm(own, dim=(1, 2), keepdim=True)
    task_norm = torch.linalg.vector_norm(task, dim=(1, 2), keepdim=True)
    turned = task * (own_norm / task_norm.clamp_min(torch.finfo(task.dtype).tiny))
    result = list(gradients)
    result[chosen] = list(torch.where(task_norm > 0, turned, own))
    return result


def training_losses(good_pos, good_neg, method: str, threshold: float):
    """Objective to differentiate and per-run reported loss from ``[L, B]`` goodness.

    Local rules: the sum over blocks of each block's own loss. Block inputs are
    detached, so its gradient is the union of the per-block gradients.
    """
    depth, batch = good_pos.shape
    if method == "threshold_ffa":
        total = (
            F.softplus(threshold - good_pos).sum()
            + F.softplus(good_neg - threshold).sum()
        ) / batch
        return total, total.detach() / depth
    margins = good_pos - good_neg
    if method == "ranking_ffa":
        total = (2.0 / batch) * F.softplus(-margins / 2).sum()
        return total, total.detach() / depth
    task = pair_loss(margins.mean(0))
    if method in PLACED_METHODS:  # ranking FF, except for the chosen blocks
        chosen = shared_blocks(method, depth)
        local = torch.ones_like(margins)
        local[chosen] = 0
        ranking = (2.0 / batch) * (local * F.softplus(-margins / 2)).sum()
        shared = (pair_residual(margins.mean(0)) * margins[chosen]).sum()
        return ranking + shared, task.detach()
    if method == "direct_ffa" or method in ALIGNED_METHODS:  # forward-only direct credit, see direct_credit_loss
        return depth * task, task.detach()
    if method == "aggregate_bp":
        return task, task.detach()
    raise ValueError(f"no training objective for {method}")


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
