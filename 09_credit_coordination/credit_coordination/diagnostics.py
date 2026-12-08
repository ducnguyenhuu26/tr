from __future__ import annotations
import math
from typing import Sequence
import torch
from .balance import balance_from_gradients
from .objectives import pair_loss, pair_residual, threshold_loss


def effective_rank(signals: torch.Tensor, *, reference_fp64: bool = False) -> dict:
    """Uncentered sample-Gram participation ratio for activation covectors."""
    dtype = torch.float64 if reference_fp64 else torch.float32
    D = signals.reshape(signals.shape[0], -1).to(dtype)
    K = D @ D.T
    tr = torch.trace(K)
    den = (K * K).sum()
    if not torch.isfinite(den):
        return {
            "effective_rank": None,
            "zero": False,
            "invalid_reason": "nonfinite sample Gram",
            "n_signals": D.shape[0],
            "feature_dim": D.shape[1],
        }
    if float(den) == 0:
        return {
            "effective_rank": None,
            "zero": True,
            "invalid_reason": "zero error-signal Gram",
            "n_signals": D.shape[0],
            "feature_dim": D.shape[1],
        }
    return {
        "effective_rank": float(tr.square() / den),
        "zero": False,
        "n_signals": D.shape[0],
        "feature_dim": D.shape[1],
    }


def goodness_gram(
    score: torch.Tensor,
    params: Sequence[torch.Tensor],
    rank_tol: float = 1e-6,
    retain_graph: bool = False,
    *,
    reference_fp64: bool = False,
    score_chunk_size: int = 8,
) -> dict:
    """Exact score Jacobian Gram with bounded accelerator memory."""
    if not params:
        raise ValueError("goodness_gram requires at least one owned parameter")
    if score_chunk_size < 1:
        raise ValueError("score_chunk_size must be positive")
    flattened_score = score.reshape(-1)
    score_count = flattened_score.numel()
    identity = torch.eye(score_count, dtype=score.dtype, device=score.device)
    jacobian_chunks = []
    output_dtype = torch.float64 if reference_fp64 else torch.float32
    for start in range(0, score_count, score_chunk_size):
        end = min(start + score_chunk_size, score_count)
        grad_outputs = identity[start:end]
        gradients = torch.autograd.grad(
            flattened_score,
            params,
            grad_outputs=grad_outputs,
            is_grads_batched=True,
            retain_graph=retain_graph or end < score_count,
            allow_unused=True,
        )
        flattened = torch.cat(
            [
                (
                    torch.zeros_like(p).expand(end - start, *p.shape)
                    if grad is None
                    else grad
                ).reshape(end - start, -1)
                for p, grad in zip(params, gradients)
            ],
            dim=1,
        )
        # Keep Jacobian chunks on CPU so diagnostic batch size does not scale
        # accelerator memory with the number of owned parameters.
        jacobian_chunks.append(flattened.detach().to(device="cpu", dtype=output_dtype))
    J = torch.cat(jacobian_chunks, dim=0)
    H = J @ J.T
    eigenvalues = torch.linalg.eigvalsh(H)
    dtype_eps = torch.finfo(H.dtype).eps
    relative_tolerance = max(float(rank_tol), dtype_eps * max(H.shape))
    absolute_tolerance = relative_tolerance * float(eigenvalues.abs().max())
    positive = eigenvalues[eigenvalues > absolute_tolerance]
    rank = int((eigenvalues > absolute_tolerance).sum())
    full_rank = rank == len(eigenvalues)
    condition = (
        float(eigenvalues.max() / positive.min()) if positive.numel() else math.inf
    )
    return {
        "eigenvalues": eigenvalues.cpu().tolist(),
        "rank": rank,
        "effective_rank": float(
            eigenvalues.clamp_min(0).sum().square()
            / eigenvalues.clamp_min(0)
            .square()
            .sum()
            .clamp_min(torch.finfo(H.dtype).tiny)
        ),
        "numerical_rank": rank,
        "eig_min": float(eigenvalues.min()),
        "eig_min_positive": float(positive.min()) if positive.numel() else None,
        "eig_max": float(eigenvalues.max()),
        "positive_spectrum_condition_number": condition,
        "condition_number": condition,
        "full_condition_status": "finite" if full_rank else "rank_deficient",
        "rank_tolerance": relative_tolerance,
        "rank_tolerance_absolute": absolute_tolerance,
        "precision": "float64_reference" if reference_fp64 else "float32",
    }


def aggregate_diagnostics(
    model,
    x,
    y_pos,
    y_neg,
    local_kind="ranking",
    threshold=2.0,
    gradient_kind="actual_local",
    goodness_pairs=2,
):
    """Compute same-state full b and isolated local g,d for ordered theory blocks."""
    if goodness_pairs < 0 or goodness_pairs > len(x):
        raise ValueError(
            f"goodness_pairs must be in [0, batch_size={len(x)}], got {goodness_pairs}"
        )
    was_training = model.training
    model.eval()
    L = len(model.blocks)
    try:
        # With horizon one, each local loss depends on its own block output.
        # The full graph therefore gives the exact local parameter gradient
        # while retaining the true ancestors needed for BP activation covectors.
        m, hp, hn = model.margins(x, y_pos, y_neg, False)
        ml, hpl, hnl = m, hp, hn
        mbar = torch.stack(m).mean(0)
        task = pair_loss(mbar)
        params = [list(b.parameters()) for b in model.blocks]
        b = torch.autograd.grad(
            task, [p for ps in params for p in ps], retain_graph=True, allow_unused=True
        )
        b = [
            tuple(
                (torch.zeros_like(p) if grad is None else grad).detach()
                for p, grad in zip(
                    ps,
                    b[
                        sum(len(q) for q in params[:j]) : sum(
                            len(q) for q in params[: j + 1]
                        )
                    ],
                )
            )
            for j, ps in enumerate(params)
        ]
        s = pair_residual(mbar)
        local = []
        direct = []
        rank_rows = []
        grams = []
        for j, mj in enumerate(ml):
            if local_kind == "ranking":
                loss = pair_loss(mj)
            elif local_kind == "threshold":
                loss = threshold_loss(
                    model.goodness(hpl[j]), model.goodness(hnl[j]), threshold
                )
            else:
                raise ValueError(f"unknown local objective {local_kind}")
            # Signal diversity uses independent activation covectors, not parameter gradients.
            rank_loss = task if gradient_kind == "actual_bp" else loss
            act_pos, act_neg = (
                (hp[j], hn[j]) if gradient_kind == "actual_bp" else (hpl[j], hnl[j])
            )
            delta_pos, delta_neg = torch.autograd.grad(
                rank_loss, (act_pos, act_neg), retain_graph=True, allow_unused=False
            )
            er = effective_rank(
                torch.cat(
                    [
                        delta_pos.detach().reshape(delta_pos.shape[0], -1),
                        delta_neg.detach().reshape(delta_neg.shape[0], -1),
                    ],
                    dim=0,
                )
            )
            rank_rows.append(
                {
                    "layer_id": j + 1,
                    "error_effective_rank": er["effective_rank"],
                    "zero_error_gram": er["zero"],
                    "n_error_signals": er["n_signals"],
                    "activation_dim": er["feature_dim"],
                    "elc_definition": (
                        "native_bp_task"
                        if gradient_kind == "actual_bp"
                        else f"actual_{local_kind}_local_loss"
                    ),
                }
            )
            ps = params[j]
            gl = torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)
            if goodness_pairs > 0:
                count = min(int(goodness_pairs), len(x))
                raw_scores = torch.cat(
                    [model.goodness(hpl[j][:count]), model.goodness(hnl[j][:count])]
                )
                grams.append(goodness_gram(raw_scores, ps, retain_graph=True))
            else:
                grams.append(None)
            dl = torch.autograd.grad(
                (s * mj).sum(), ps, retain_graph=j < L - 1, allow_unused=True
            )
            source_grad = b[j] if gradient_kind == "actual_bp" else gl
            local.append(
                tuple(
                    (torch.zeros_like(p) if v is None else v).detach()
                    for p, v in zip(ps, source_grad)
                )
            )
            direct.append(
                tuple(
                    (torch.zeros_like(p) if v is None else v).detach()
                    for p, v in zip(ps, dl)
                )
            )
        p = [tuple(L * v for v in block) for block in b]
        result = balance_from_gradients(p, local, direct)
        undefined = [r for r in rank_rows if r["error_effective_rank"] is None]
        elc = (
            None if undefined else sum(r["error_effective_rank"] - 1 for r in rank_rows)
        )
        result.ELC = elc
        result.ELC_per_layer = elc / L if elc is not None else None
        result.zero_error_layers = sum(
            bool(r.get("zero_error_gram")) for r in rank_rows
        )
        result.ELC_valid = not undefined
        result.ELC_invalid_reason = (
            "; ".join(
                r.get("invalid_reason") or "undefined layer error rank"
                for r in undefined
            )
            or None
        )
        for row, signal, gram in zip(result.layers, rank_rows, grams):
            row.update(signal)
            if gram is None:
                row.update(
                    {
                        "goodness_gram_rank": None,
                        "goodness_gram_effective_rank": None,
                        "eig_min": None,
                        "eig_min_positive": None,
                        "eig_max": None,
                        "condition_number": None,
                        "positive_spectrum_condition_number": None,
                        "full_condition_status": None,
                        "gram_subset_size": 0,
                        "gram_reason": "disabled by config",
                    }
                )
            else:
                row.update(
                    {
                        "goodness_gram_rank": gram["numerical_rank"],
                        "goodness_gram_effective_rank": gram["effective_rank"],
                        "eig_min": gram["eig_min"],
                        "eig_min_positive": gram["eig_min_positive"],
                        "eig_max": gram["eig_max"],
                        "condition_number": gram["condition_number"],
                        "positive_spectrum_condition_number": gram[
                            "positive_spectrum_condition_number"
                        ],
                        "full_condition_status": gram["full_condition_status"],
                        "gram_subset_size": 2 * min(int(goodness_pairs), len(x)),
                        "rank_tolerance": gram["rank_tolerance"],
                        "rank_tolerance_absolute": gram["rank_tolerance_absolute"],
                        "gram_precision": gram["precision"],
                        "gram_reason": "exact per-score parameter Jacobian Gram on selected diagnostic pairs",
                    }
                )
        result.layers_metadata = {
            "objective": "mean-layer paired ranking",
            "local_objective": local_kind,
            "gradient_kind": gradient_kind,
            "mode": "eval",
            "goodness": "sum of squared hidden activations",
            "block_definition": "each residual Linear weight; stem and label embedding excluded",
            "elc": "uncentered sample Gram D D^T/N participation ratio",
        }
        return result
    finally:
        model.train(was_training)
