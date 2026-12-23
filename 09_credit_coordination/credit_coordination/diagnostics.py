from __future__ import annotations
import math
import json
from typing import Sequence
import torch
import torch.nn.functional as F
from .balance import balance_from_gradients
from .objectives import direct_credit_loss, pair_loss, pair_residual, threshold_loss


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
    """Exact score Jacobian Gram with bounded accelerator memory.

    ``positive_spectrum_condition_number`` conditions only on retained positive
    eigenvalues (and is ``None`` when none exist). ``condition_number`` describes
    the full Gram and is infinite whenever it is numerically rank deficient.
    """
    if not params:
        raise ValueError("goodness_gram requires at least one owned parameter")
    if score_chunk_size < 1:
        raise ValueError("score_chunk_size must be positive")
    flattened_score = score.reshape(-1)
    score_count = flattened_score.numel()
    output_dtype = torch.float64 if reference_fp64 else torch.float32
    # Accumulate J J^T parameter by parameter. At most one parameter's
    # score-by-weight Jacobian is resident at a time; batches of score VJPs
    # bound accelerator memory independently of the full block parameter count.
    H = torch.zeros((score_count, score_count), dtype=output_dtype, device=score.device)
    chunks = [
        (start, min(start + score_chunk_size, score_count))
        for start in range(0, score_count, score_chunk_size)
    ]
    for parameter_index, parameter in enumerate(params):
        jacobian_chunks = []
        for chunk_index, (start, end) in enumerate(chunks):
            grad_outputs = torch.zeros(
                (end - start, score_count), dtype=score.dtype, device=score.device
            )
            grad_outputs[:, start:end] = torch.eye(
                end - start, dtype=score.dtype, device=score.device
            )
            is_last = (
                parameter_index == len(params) - 1 and chunk_index == len(chunks) - 1
            )
            gradient = torch.autograd.grad(
                flattened_score,
                (parameter,),
                grad_outputs=grad_outputs,
                is_grads_batched=True,
                retain_graph=retain_graph or not is_last,
                allow_unused=True,
            )[0]
            if gradient is None:
                chunk = torch.zeros(
                    (end - start, parameter.numel()),
                    dtype=output_dtype,
                    device=score.device,
                )
            else:
                chunk = (
                    gradient.reshape(end - start, -1)
                    .detach()
                    .to(device=score.device, dtype=output_dtype)
                )
            jacobian_chunks.append(chunk)
        parameter_jacobian = torch.cat(jacobian_chunks, dim=0)
        H.add_(parameter_jacobian @ parameter_jacobian.T)
        del parameter_jacobian, jacobian_chunks
    eigenvalues = torch.linalg.eigvalsh(H)
    dtype_eps = torch.finfo(H.dtype).eps
    relative_tolerance = max(float(rank_tol), dtype_eps * max(H.shape))
    absolute_tolerance = relative_tolerance * float(eigenvalues.abs().max())
    positive = eigenvalues[eigenvalues > absolute_tolerance]
    rank = int((eigenvalues > absolute_tolerance).sum())
    full_rank = rank == len(eigenvalues)
    positive_condition = (
        float(eigenvalues.max() / positive.min()) if positive.numel() else None
    )
    # `condition_number` is the condition number of the full Gram matrix;
    # singular (numerically rank-deficient) Grams therefore have infinite
    # condition. The positive-spectrum ratio remains available separately.
    condition = positive_condition if full_rank else math.inf
    return {
        "eigenvalues": eigenvalues.detach().cpu().tolist(),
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
        "positive_spectrum_condition_number": positive_condition,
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
        # Keep each branch's activation as the actual graph ancestor. Slices
        # returned from a concatenated positive/negative forward are not graph
        # ancestors for downstream autograd.grad queries.
        m, hp, hn = model.margins(x, y_pos, y_neg, False, concatenate=False)
        ml, hpl, hnl = model.margins(x, y_pos, y_neg, True, concatenate=False)
        mbar = torch.stack(m).mean(0)
        task = pair_loss(mbar)
        params = [
            (
                model.block_parameters(j)
                if hasattr(model, "block_parameters")
                else list(model.blocks[j].parameters())
            )
            for j in range(L)
        ]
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
            elif local_kind == "direct":
                loss = direct_credit_loss(ml)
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


CROSS_RULES = {
    "ranking_ffa": "ranking",
    "direct_ffa": "direct",
    "threshold_ffa": "threshold",
}


def cross_rule_diagnostics(model, x, y_pos, y_neg, threshold) -> list[dict]:
    """Evaluate every local rule at one state and minibatch (spec v1.2).

    The task gradient, and hence B, Q and V, is shared by all rows; only the
    local gradient changes. Differences of D between rows are therefore paired.
    """
    rows = []
    for rule, kind in CROSS_RULES.items():
        diag = aggregate_diagnostics(
            model,
            x,
            y_pos,
            y_neg,
            local_kind=kind,
            threshold=threshold,
            gradient_kind="actual_local",
            goodness_pairs=0,
        )
        rows.append(
            {
                "rule": rule,
                **{k: getattr(diag, k) for k in ("D", "O", "CUE", "B", "Q", "V", "X")},
                **diag.coordination_fields(),
                "ELC_per_layer": diag.ELC_per_layer,
                "balance_error_scaled": diag.balance_error_scaled,
            }
        )
    return rows


@torch.no_grad()
def residual_transport(model, x, labels) -> list[dict]:
    """Extreme singular values of F_j = I + A_j/L for ``TheoryResidualMLP``.

    A_j acts on each example separately, so the stacked Jacobian is block
    diagonal and its extremes are extremes over examples. With a subset of the
    minibatch, ``sigma_min`` is an upper bound and ``jacobian_norm_max`` a lower
    bound for the full minibatch.
    """
    depth = model.depth
    states = [model.stem(x.flatten(1)) + model.label(labels)]
    states += model.forward_chain(x, labels)[:-1]
    rows = []
    for j, (norm, block, h) in enumerate(zip(model.norms, model.blocks, states)):
        # One backward pass on a batch replicated once per output coordinate.
        count, width = h.shape
        with torch.enable_grad():
            v = h.detach().repeat_interleave(width, 0).requires_grad_(True)
            if model.norm_placement == "post_linear":
                out = F.gelu(norm(block(v)))
            else:
                out = F.gelu(block(norm(v)))
            cotangents = torch.eye(width, dtype=h.dtype, device=h.device)
            (jac,) = torch.autograd.grad(out, v, cotangents.repeat(count, 1))
        jac = jac.view(count, width, width).double().cpu()
        step = torch.eye(jac.shape[-1], dtype=jac.dtype) + jac / model.residual_divisor
        sigma = torch.linalg.svdvals(step)
        norm_max = float(torch.linalg.svdvals(jac)[:, 0].max())
        rows.append(
            {
                "layer_id": j + 1,
                "sigma_min": float(sigma[:, -1].min()),
                "sigma_max": float(sigma[:, 0].max()),
                "jacobian_norm_max": norm_max,
                "norm_condition_holds": norm_max < model.residual_divisor,
                "transport_examples": len(h),
            }
        )
    return rows


def grouped_cnn_diagnostics(
    model,
    x,
    y_pos,
    y_neg,
    *,
    method="ranking_ffa",
    threshold=2.0,
    horizon=1,
    goodness_pairs=0,
):
    """Measure executed grouped gradients on a fixed physical block partition.

    Balance decomposition terms are intentionally undefined for grouped losses;
    D/O/CUE and activation ELC are computed from the actual grouped objective.
    Strict-local gradients are emitted as counterfactuals in separate fields.
    """
    if method not in ("ranking_ffa", "threshold_ffa"):
        raise ValueError("grouped diagnostics are defined only for local CNN methods")
    if goodness_pairs < 0 or goodness_pairs > len(x):
        raise ValueError("goodness_pairs must be between zero and the diagnostic batch")
    was_training = model.training
    model.eval()
    depth = len(model.blocks)
    if horizon < 1 or depth % horizon:
        raise ValueError("horizon must divide the physical CNN block count")

    def objective(positive, negative):
        if method == "threshold_ffa":
            return threshold_loss(
                model.goodness(positive), model.goodness(negative), threshold
            )
        return pair_loss(model.goodness(positive) - model.goodness(negative))

    try:
        params = [model.block_parameters(j) for j in range(depth)]
        # These are the true graph ancestors for the executed grouped objective.
        pos = model.forward_chain(x, y_pos, horizon=horizon)
        neg = model.forward_chain(x, y_neg, horizon=horizon)
        grouped_losses = [objective(a, b) for a, b in zip(pos, neg)]
        strict_pos = model.forward_chain(x, y_pos, horizon=1)
        strict_neg = model.forward_chain(x, y_neg, horizon=1)
        strict_losses = [objective(a, b) for a, b in zip(strict_pos, strict_neg)]
        full_pos = model.forward_chain(x, y_pos)
        full_neg = model.forward_chain(x, y_neg)
        full_margins = [
            model.goodness(a) - model.goodness(b) for a, b in zip(full_pos, full_neg)
        ]
        task = pair_loss(torch.stack(full_margins).mean(0))
        flat_params = [parameter for block in params for parameter in block]
        full_gradients = torch.autograd.grad(
            task, flat_params, retain_graph=True, allow_unused=True
        )
        task_by_block = []
        cursor = 0
        for block in params:
            chunk = full_gradients[cursor : cursor + len(block)]
            cursor += len(block)
            task_by_block.append(
                tuple(
                    (torch.zeros_like(parameter) if grad is None else grad).detach()
                    for parameter, grad in zip(block, chunk)
                )
            )

        executed = [None] * depth
        strict = [None] * depth
        layers = [None] * depth
        for start in range(0, depth, horizon):
            indices = list(range(start, start + horizon))
            group_loss = sum(grouped_losses[index] for index in indices)
            group_params = [
                parameter for index in indices for parameter in params[index]
            ]
            group_gradients = torch.autograd.grad(
                group_loss, group_params, retain_graph=True, allow_unused=True
            )
            cursor = 0
            for index in indices:
                block = params[index]
                block_gradients = group_gradients[cursor : cursor + len(block)]
                cursor += len(block)
                executed[index] = tuple(
                    (torch.zeros_like(parameter) if grad is None else grad).detach()
                    for parameter, grad in zip(block, block_gradients)
                )
                strict_gradients = torch.autograd.grad(
                    strict_losses[index], block, retain_graph=True, allow_unused=True
                )
                strict[index] = tuple(
                    (torch.zeros_like(parameter) if grad is None else grad).detach()
                    for parameter, grad in zip(block, strict_gradients)
                )
                positive_covector, negative_covector = torch.autograd.grad(
                    group_loss,
                    (pos[index], neg[index]),
                    retain_graph=True,
                    allow_unused=True,
                )
                if positive_covector is None:
                    positive_covector = torch.zeros_like(pos[index])
                if negative_covector is None:
                    negative_covector = torch.zeros_like(neg[index])
                error_rank = effective_rank(
                    torch.cat(
                        (
                            positive_covector.detach().reshape(len(x), -1),
                            negative_covector.detach().reshape(len(x), -1),
                        ),
                        dim=0,
                    )
                )
                if goodness_pairs:
                    count = int(goodness_pairs)
                    score_pair = torch.cat(
                        (
                            model.goodness(strict_pos[index][:count]),
                            model.goodness(strict_neg[index][:count]),
                        )
                    )
                    gram = goodness_gram(
                        score_pair, block, retain_graph=True, score_chunk_size=8
                    )
                else:
                    gram = None

                def norm(values):
                    return float(
                        torch.linalg.vector_norm(
                            torch.cat(
                                [
                                    value.detach().reshape(-1).double()
                                    for value in values
                                ]
                            )
                        )
                    )

                layers[index] = {
                    "layer_id": index + 1,
                    "group_id": start // horizon,
                    "gradient_kind": "executed_grouped_local",
                    "executed_gradient_norm": norm(executed[index]),
                    "full_task_gradient_norm": norm(task_by_block[index]),
                    "strict_local_gradient_norm": norm(strict[index]),
                    "error_effective_rank": error_rank["effective_rank"],
                    "ELC_invalid_reason": error_rank.get("invalid_reason"),
                    "zero_error_gram": error_rank["zero"],
                    "n_error_signals": error_rank["n_signals"],
                    "activation_dim": error_rank["feature_dim"],
                    "goodness_gram_rank": gram["numerical_rank"] if gram else None,
                    "goodness_gram_effective_rank": (
                        gram["effective_rank"] if gram else None
                    ),
                    "goodness_gram_eigenvalues": (
                        json.dumps(gram["eigenvalues"]) if gram else None
                    ),
                    "gram_subset_size": 2 * int(goodness_pairs) if gram else 0,
                    "gram_reason": (
                        "exact per-score Gram on fixed subset"
                        if gram
                        else "disabled by config"
                    ),
                    "gradient_kind_strict_counterfactual": "strict_local_counterfactual",
                }

        def dot(left, right):
            return sum(
                (
                    a.reshape(-1).double() @ b.reshape(-1).double()
                    for a, b in zip(left, right)
                ),
                torch.zeros((), dtype=torch.float64, device=x.device),
            )

        def block_norm(values):
            return dot(values, values).clamp_min(0).sqrt()

        scaled_task = [
            tuple(depth * value for value in block) for block in task_by_block
        ]
        D = sum(
            (dot(p, g) for p, g in zip(scaled_task, executed)),
            torch.zeros((), dtype=torch.float64, device=x.device),
        )
        O = sum(
            (block_norm(p) * block_norm(g) for p, g in zip(scaled_task, executed)),
            torch.zeros((), dtype=torch.float64, device=x.device),
        )
        valid = bool(torch.isfinite(O)) and float(O) > 0
        ranks = [row["error_effective_rank"] for row in layers]
        elc_valid = all(rank is not None for rank in ranks)
        elc = sum(rank - 1 for rank in ranks) if elc_valid else None
        return {
            "D": float(D),
            "O": float(O),
            "CUE": float(D / O) if valid else None,
            "B": None,
            "Q": None,
            "V": None,
            "X": None,
            "ELC": elc,
            "ELC_per_layer": elc / depth if elc is not None else None,
            "ELC_valid": elc_valid,
            "ELC_invalid_reason": (
                None
                if elc_valid
                else "one or more grouped activation errors are undefined"
            ),
            "balance_error_scaled": None,
            "terminal_residual": None,
            "balance_reason": "grouped objective has no asserted B/Q/V/X decomposition",
            "valid": valid,
            "invalid_reason": None if valid else "zero or nonfinite grouped O",
            "gradient_kind": "executed_grouped_local",
            "objective": f"sum of {method} losses over contiguous groups of {horizon}",
            "layers": layers,
            "strict_local_layers": [
                {
                    "layer_id": index + 1,
                    "gradient_kind": "strict_local_counterfactual",
                    "gradient_norm": norm(block),
                }
                for index, block in enumerate(strict)
            ],
        }
    finally:
        model.train(was_training)


def preconditioned_cue(block_params, g, b, optimizer) -> dict:
    """CUE of the optimizer-applied local direction against the task gradient.

    For Adam the direction is g / (sqrt(v_hat) + eps) per parameter (first-moment
    momentum is deliberately excluded so the statistic stays a same-state,
    same-batch quantity). For SGD the direction is the raw local gradient, so the
    value equals the raw CUE. Returns D, O, CUE in float64.
    """
    D = 0.0
    O = 0.0
    kind = "raw"
    for params, gj, bj in zip(block_params, g, b):
        directions = []
        for parameter, grad in zip(params, gj):
            state = optimizer.state.get(parameter, {})
            group = next(
                group
                for group in optimizer.param_groups
                if any(parameter is q for q in group["params"])
            )
            if "exp_avg_sq" in state and float(state.get("step", 0)) > 0:
                beta2 = group["betas"][1]
                bias = 1 - beta2 ** float(state["step"])
                vhat = state["exp_avg_sq"].to(torch.float64) / bias
                directions.append(grad.to(torch.float64) / (vhat.sqrt() + group["eps"]))
                kind = "adam_second_moment"
            else:
                directions.append(grad.to(torch.float64))
        dot = sum(
            float((u.to(torch.float64) * v).sum()) for u, v in zip(bj, directions)
        )
        nb = math.sqrt(sum(float(u.to(torch.float64).square().sum()) for u in bj))
        nd = math.sqrt(sum(float(v.square().sum()) for v in directions))
        D += dot
        O += nb * nd
    return {
        "preconditioned_D": D,
        "preconditioned_O": O,
        "preconditioned_CUE": D / O if O > 0 else None,
        "preconditioner": kind,
    }
