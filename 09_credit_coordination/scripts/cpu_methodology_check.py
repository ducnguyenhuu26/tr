"""CPU methodology check for the credit-coordination theory (pre-freeze gate).

Runs on CPU in minutes and needs no downloaded data: real-data checks use the
scikit-learn ``digits`` set (8x8, 10 classes) that ships with the library.
Nothing here is a paper result; every check answers "is the methodology sound
enough to freeze before the GPU campaign?".

Checks
  C1  Corollary 1: adversarial minimum of CUE over homogeneous credit profiles.
  C2  Theorem 3 stability: CUE of perturbed circle constructions (open-set evidence).
  C3  H1/H4 on real data: CUE, normalized B/Q/V/X, per-layer cosines and
      reference validity across depth, during ranking/threshold FFA training.
  C4  H2: CUE versus measured small/finite-step task reduction ratio.
  C5  H3: real per-block scalar LR schedules and Adam (preconditioned CUE).
  C6  Fairness: per-method LR grid; reports best validation accuracy.
  C7  Conflict regimes: tent (closed-form extremal) vs conflict-free minimum.

Usage:  python scripts/cpu_methodology_check.py --out <dir> [--quick]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from credit_coordination.balance import balance_from_gradients  # noqa: E402
from credit_coordination.diagnostics import aggregate_diagnostics  # noqa: E402
from credit_coordination.experiments import (  # noqa: E402
    calibrate_initial_goodness,
    uniform_wrong_labels,
)
from credit_coordination.interventions import (  # noqa: E402
    evaluate_matched_steps,
    gradients_for_task_and_local,
)
from credit_coordination.models import TheoryResidualMLP, make_circle  # noqa: E402
from credit_coordination.objectives import (  # noqa: E402
    direct_credit_loss,
    local_kind_for,
    pair_loss,
    pair_residual,
    threshold_loss,
)

torch.set_num_threads(max(1, torch.get_num_threads()))


# --------------------------------------------------------------------- C1
def profile_cue(a: torch.Tensor) -> torch.Tensor:
    """CUE of a homogeneous (M=I, e=0) credit profile a in R^{L x n}."""
    L = a.shape[0]
    S = torch.flip(torch.cumsum(torch.flip(a, [0]), 0), [0]) / L
    D = (S * a).sum() / L
    O = (S.norm(dim=1) * a.norm(dim=1)).sum() / L
    return D / O


def check_c1(depths, restarts, steps, dim=4, seed=0):
    rows = []
    gen = torch.Generator().manual_seed(seed)
    for L in depths:
        best = math.inf
        for _ in range(restarts):
            a = torch.randn(L, dim, generator=gen, dtype=torch.float64)
            a.requires_grad_(True)
            opt = torch.optim.Adam([a], lr=0.05)
            for _ in range(steps):
                opt.zero_grad()
                c = profile_cue(a)
                c.backward()
                opt.step()
            best = min(best, float(profile_cue(a.detach())))
        angles = 2 * math.pi * torch.arange(1, L + 1, dtype=torch.float64) / L
        circle = torch.stack([torch.cos(angles), torch.sin(angles)], 1)
        rows.append(
            dict(
                depth=L,
                adversarial_min_cue=best,
                L_times_min=L * best,
                circle_cue=float(profile_cue(circle)),
                bound_1_over_2L=1 / (2 * L),
                bound_tight=(1 / (2 * L)) * math.sqrt(2 * L / (L + 1)),
                code_bound_1_over_Lp1=1 / (L + 1),
                violates_code_bound=best < 1 / (L + 1) - 1e-9,
                violates_tight_bound=best
                < (1 / (2 * L)) * math.sqrt(2 * L / (L + 1)) - 1e-9,
            )
        )
    return rows


def layer_cosines(a: torch.Tensor) -> torch.Tensor:
    S = torch.flip(torch.cumsum(torch.flip(a, [0]), 0), [0])
    return (S * a).sum(1) / (S.norm(dim=1) * a.norm(dim=1) + 1e-12)


def tent_profile(L: int) -> torch.Tensor:
    """Closed-form extremal candidate (even L): a_j = -m/(m+1) for j<=m, +1 after."""
    m = L // 2
    a = torch.ones(L, 1, dtype=torch.float64)
    a[:m] = -m / (m + 1)
    return a


def check_c7(depths, restarts, steps, seed=0):
    """Tent (conflicting) versus conflict-free (all layer cosines >= 0) extremes."""
    gen = torch.Generator().manual_seed(seed)
    rows = []
    for L in depths:
        ang = 2 * math.pi * torch.arange(1, L + 1, dtype=torch.float64) / L
        circle = torch.stack([torch.cos(ang), torch.sin(ang), 0 * ang], 1)
        best = math.inf
        for _ in range(restarts):
            a = circle + 0.05 * torch.randn(
                circle.shape, generator=gen, dtype=torch.float64
            )
            a.requires_grad_(True)
            opt = torch.optim.Adam([a], lr=0.005)
            for _ in range(steps):
                opt.zero_grad()
                obj = (
                    profile_cue(a) + 200 * torch.relu(-layer_cosines(a)).square().sum()
                )
                obj.backward()
                opt.step()
            a2 = a.detach()
            if float(layer_cosines(a2).min()) > -1e-3:
                best = min(best, float(profile_cue(a2)))
        tent = tent_profile(L)
        rows.append(
            dict(
                depth=L,
                tent_cue=float(profile_cue(tent)),
                tent_formula=2 * (L + 1) / (L * L + 2 * L + 2),
                tent_min_layer_cos=float(layer_cosines(tent).min()),
                circle_cue=float(profile_cue(circle)),
                circle_min_layer_cos=float(layer_cosines(circle).min()),
                conflict_free_min_cue_found=best,
                L_times_conflict_free=L * best,
                sqrtL_times_conflict_free=math.sqrt(L) * best,
            )
        )
    return rows


# --------------------------------------------------------------------- C2
def circle_balance(L: int, eps: float, seed: int):
    blocks, zs = make_circle(L)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for blk in blocks:
            noise = torch.randn(2, 2, generator=gen, dtype=torch.float64)
            blk.weight.add_(eps * blk.weight.norm() * noise / noise.norm())
    yp = torch.tensor([1.0, 0.0], dtype=torch.float64)
    yn = torch.tensor([0.0, 1.0], dtype=torch.float64)

    def chain(detach):
        zp = zn = zs[0]
        out_p, out_n = [], []
        for blk in blocks:
            sp, sn = (zp.detach(), zn.detach()) if detach else (zp, zn)
            zp, zn = blk(sp, yp, L), blk(sn, yn, L)
            out_p.append(zp)
            out_n.append(zn)
        return [a.square().sum() - b.square().sum() for a, b in zip(out_p, out_n)]

    m = chain(False)
    mbar = torch.stack(m).mean().reshape(1)
    T = pair_loss(mbar)
    params = [blk.weight for blk in blocks]
    bg = torch.autograd.grad(T, params, retain_graph=True)
    s = pair_residual(mbar)
    ml = chain(True)
    p, g, d = [], [], []
    for j, w in enumerate(params):
        gl = torch.autograd.grad(pair_loss(ml[j].reshape(1)), w, retain_graph=True)[0]
        dl = torch.autograd.grad((s * ml[j].reshape(1)).sum(), w, retain_graph=True)[0]
        p.append((L * bg[j].detach(),))
        g.append((gl.detach(),))
        d.append((dl.detach(),))
    bal = balance_from_gradients(p, g, d)
    return bal


def check_c2(depths, eps_list, seeds):
    rows = []
    for L in depths:
        for eps in eps_list:
            cues = []
            xs = []
            for s in seeds:
                bal = circle_balance(L, eps, s)
                cues.append(bal.CUE)
                xs.append(abs(bal.X) / bal.O)
            rows.append(
                dict(
                    depth=L,
                    eps=eps,
                    cue_mean=float(np.mean(cues)),
                    cue_max=float(np.max(cues)),
                    L_times_cue_mean=L * float(np.mean(cues)),
                    abs_X_over_O_mean=float(np.mean(xs)),
                )
            )
    return rows


# --------------------------------------------------------------------- data
def digits_split(seed: int):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    X, y = load_digits(return_X_y=True)
    xtr, xva, ytr, yva = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    t = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)  # noqa: E731
    return (
        t(xtr),
        torch.tensor(ytr, dtype=torch.long),
        t(xva),
        torch.tensor(yva, dtype=torch.long),
    )


def train_loss(model, method, x, y, neg, threshold):
    if method == "aggregate_bp":
        m, _, _ = model.margins(x, y, neg, False)
        return pair_loss(torch.stack(m).mean(0))
    m, hp, hn = model.margins(x, y, neg, True)
    if method == "ranking_ffa":
        return sum(pair_loss(mj) for mj in m)
    if method == "direct_ffa":
        return direct_credit_loss(m)
    return sum(
        threshold_loss(model.goodness(a), model.goodness(b), threshold)
        for a, b in zip(hp, hn)
    )


@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    acc = float((model.candidate_scores(x).argmax(1) == y).float().mean())
    model.train()
    return acc


def task_value(model, x, y, neg):
    m, _, _ = model.margins(x, y, neg, False)
    return pair_loss(torch.stack(m).mean(0))


def preconditioned_cue(model, opt, x, y, neg, local_kind, threshold):
    """CUE of the Adam-preconditioned local direction (momentum ignored)."""
    task, block_params, g, b, _ = gradients_for_task_and_local(
        model, x, y, neg, local_kind=local_kind, threshold=threshold
    )
    D = O = 0.0
    for params, gj, bj in zip(block_params, g, b):
        dirs = []
        for p, gp in zip(params, gj):
            st = opt.state.get(p, {})
            if "exp_avg_sq" in st and int(st.get("step", 0)) > 0:
                beta2 = opt.param_groups[0]["betas"][1]
                step = float(st["step"])
                vhat = st["exp_avg_sq"] / (1 - beta2**step)
                dirs.append(gp / (vhat.sqrt() + opt.param_groups[0]["eps"]))
            else:
                dirs.append(gp)
        dot = sum(float((a * c).sum()) for a, c in zip(bj, dirs))
        nb = math.sqrt(sum(float((a * a).sum()) for a in bj))
        nd = math.sqrt(sum(float((c * c).sum()) for c in dirs))
        D += dot
        O += nb * nd
    return D / O if O > 0 else None


# --------------------------------------------------------------------- C3-C6
def run_training(
    method,
    depth,
    lr,
    seed,
    epochs,
    width,
    diag_epochs,
    optimizer="sgd",
    eta_schedule="uniform",
    matched_steps=False,
    batch=128,
):
    torch.manual_seed(seed)
    xtr, ytr, xva, yva = digits_split(seed)
    model = TheoryResidualMLP(depth, width, input_dim=64, classes=10)
    cal = torch.Generator().manual_seed(seed + 211)
    idx = torch.randperm(len(xtr), generator=cal)[:200]
    calibrate_initial_goodness(model, xtr[idx], ytr[idx], float(width))
    with torch.no_grad():
        neg_c = uniform_wrong_labels(ytr[idx], 10, cal)
        _, hp, hn = model.margins(xtr[idx], ytr[idx], neg_c)
        threshold = float(
            torch.stack(
                [
                    torch.cat([model.goodness(a), model.goodness(b)])
                    for a, b in zip(hp, hn)
                ]
            ).mean()
        )
    if eta_schedule == "uniform":
        eta = np.ones(depth)
    elif eta_schedule == "increasing":
        eta = np.linspace(0.5, 1.5, depth)
    elif eta_schedule == "decreasing":
        eta = np.linspace(1.5, 0.5, depth)
    else:
        raise ValueError(eta_schedule)
    eta = eta / math.sqrt(np.mean(eta**2))
    groups = [
        {"params": list(blk.parameters()), "lr": lr * float(e)}
        for blk, e in zip(model.blocks, eta)
    ]
    opt = (
        torch.optim.SGD(groups, lr=lr)
        if optimizer == "sgd"
        else torch.optim.Adam(groups, lr=lr)
    )
    probe_gen = torch.Generator().manual_seed(seed + 919)
    pidx = torch.randperm(len(xva), generator=probe_gen)[:200]
    px, py = xva[pidx], yva[pidx]
    pneg = uniform_wrong_labels(py, 10, probe_gen)
    local_kind = local_kind_for(method)
    neg_gen = torch.Generator().manual_seed(seed + 5)
    rows, steps_rows = [], []
    t0 = time.time()
    for epoch in range(epochs + 1):
        if epoch in diag_epochs:
            res = aggregate_diagnostics(
                model,
                px,
                py,
                pneg,
                local_kind=local_kind,
                threshold=threshold,
                goodness_pairs=0,
            )
            cos = [r["local_cos"] for r in res.layers]
            pn = [r["b_norm"] * depth for r in res.layers]
            row = dict(
                method=method,
                depth=depth,
                lr=lr,
                seed=seed,
                optimizer=optimizer,
                eta=eta_schedule,
                epoch=epoch,
                val_acc=accuracy(model, xva, yva),
                task=float(task_value(model, px, py, pneg).detach()),
                CUE=res.CUE,
                CUE_direct=res.CUE_direct,
                mismatch_norm_ratio=res.mismatch_norm_ratio,
                B_O=res.B / res.O,
                Q_O=res.Q / res.O,
                V_O=res.V / res.O,
                X_O=res.X / res.O,
                balance_err=res.balance_error_scaled,
                cos_min=float(np.nanmin(cos)),
                cos_median=float(np.nanmedian(cos)),
                cos_max=float(np.nanmax(cos)),
                frac_layers_neg_cos=float(np.mean(np.array(cos) < 0)),
                ref_min_over_max=float(min(pn) / max(pn)) if max(pn) > 0 else 0.0,
                ref_min_abs=float(min(pn)),
                ELC_per_layer=res.ELC_per_layer,
                precond_CUE=(
                    preconditioned_cue(model, opt, px, py, pneg, local_kind, threshold)
                    if optimizer == "adam"
                    else None
                ),
            )
            rows.append(row)
            if matched_steps:
                _, block_params, g, b, _ = gradients_for_task_and_local(
                    model, px, py, pneg, local_kind=local_kind, threshold=threshold
                )
                ev = evaluate_matched_steps(
                    model,
                    lambda: task_value(model, px, py, pneg),
                    block_params,
                    g,
                    b,
                    reference_lr=lr,
                    multipliers=(1e-4, 1e-2, 1.0, 10.0),
                    compute_curvature=True,
                    seed=seed,
                )
                by = {}
                for r in ev:
                    by.setdefault(r["alpha_multiplier"], {})[r["direction"]] = r
                for mult, d in by.items():
                    loc, ora = d["raw_local"], d["matched_norm_oracle"]
                    ratio = (
                        loc["actual_reduction"] / ora["actual_reduction"]
                        if ora["actual_reduction"] != 0
                        else None
                    )
                    kg, ku = loc["curvature"], ora["curvature"]
                    steps_rows.append(
                        dict(
                            method=method,
                            depth=depth,
                            seed=seed,
                            epoch=epoch,
                            alpha_multiplier=mult,
                            CUE=res.CUE,
                            reduction_ratio_local_over_oracle=ratio,
                            rand_reduction=d["matched_norm_random"]["actual_reduction"],
                            quad_ratio_pred=(
                                res.CUE**2 * ku / kg
                                if kg and ku and kg > 0 and ku > 0
                                else None
                            ),
                            kappa_local=kg,
                            kappa_oracle=ku,
                        )
                    )
        if epoch == epochs:
            break
        perm = torch.randperm(len(xtr), generator=neg_gen)
        for start in range(0, len(xtr), batch):
            bi = perm[start : start + batch]
            x, y = xtr[bi], ytr[bi]
            neg = uniform_wrong_labels(y, 10, neg_gen)
            opt.zero_grad()
            loss = train_loss(model, method, x, y, neg, threshold)
            if not torch.isfinite(loss):
                rows.append(
                    dict(
                        method=method,
                        depth=depth,
                        lr=lr,
                        seed=seed,
                        epoch=epoch,
                        diverged=True,
                    )
                )
                return rows, steps_rows
            loss.backward()
            opt.step()
    for r in rows:
        r["seconds"] = time.time() - t0
    return rows, steps_rows


def check_c8(out, depths, seeds, epochs, width, lrs):
    """C8: direct-credit FFA (X = 0 by construction) vs ranking FFA vs aggregate BP.

    Per method@depth LR selection on seed 0 (best final validation accuracy), then
    all seeds at the selected LR with diagnostics and matched steps.
    """
    methods = ("ranking_ffa", "direct_ffa", "aggregate_bp")
    grid, chosen = [], {}
    for method in methods:
        for L in depths:
            best = None
            for lr in lrs:
                r, _ = run_training(method, L, lr, 0, epochs, width, {epochs})
                grid += r
                final = r[-1]
                if final.get("diverged"):
                    continue
                if best is None or final["val_acc"] > best[1]:
                    best = (lr, final["val_acc"])
            chosen[f"{method}@{L}"] = best[0] if best else None
            print("C8 grid", method, L, best, flush=True)
    write_csv(out / "c8_lr_grid.csv", grid)
    rows, srows = [], []
    diag = {0, 1, epochs // 2, epochs}
    for method in methods:
        for L in depths:
            lr = chosen[f"{method}@{L}"]
            if lr is None:
                continue
            for s_ in seeds:
                r, sr = run_training(
                    method,
                    L,
                    lr,
                    s_,
                    epochs,
                    width,
                    diag,
                    matched_steps=(method != "aggregate_bp"),
                )
                rows += r
                srows += sr
        print("C8", method, "done", flush=True)
    write_csv(out / "c8_direct_credit.csv", rows)
    write_csv(out / "c8_matched_steps.csv", srows)
    return chosen


def write_csv(path, rows):
    if not rows:
        return
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="c1,c2,c7,c6,c3,c4,c5")
    ap.add_argument("--c8-lrs", default="0.3,1,3,10,30", help="C8 per-depth LR grid")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(","))
    q = a.quick
    seeds = [0, 1] if q else [0, 1, 2]
    depths = [2, 4, 8, 16] if q else [2, 4, 8, 16, 32]
    epochs = 10 if q else 30
    width = 64
    diag = {0, 1, epochs // 2, epochs}
    summary = {}
    if "c1" in only:
        rows = check_c1([2, 3, 4, 8, 16, 32, 64], 4 if q else 12, 800 if q else 2500)
        write_csv(a.out / "c1_bound.csv", rows)
        summary["C1"] = rows
        print("C1 done", flush=True)
    if "c7" in only:
        rows = check_c7([4, 8, 16, 32, 64], 3 if q else 6, 3000 if q else 6000)
        write_csv(a.out / "c7_conflict_regimes.csv", rows)
        summary["C7"] = rows
        print("C7 done", flush=True)
    if "c2" in only:
        rows = check_c2([4, 8, 16, 32, 64], [0.0, 0.05, 0.2, 0.5], range(5))
        write_csv(a.out / "c2_circle_stability.csv", rows)
        summary["C2"] = rows
        print("C2 done", flush=True)
    if "c6" in only:
        grid_rows = []
        for method in ("ranking_ffa", "threshold_ffa", "aggregate_bp"):
            for L in (4, 16):
                for lr in (0.1, 0.3, 1.0, 3.0, 10.0):
                    r, _ = run_training(method, L, lr, 0, epochs, width, {epochs})
                    grid_rows += r
        write_csv(a.out / "c6_lr_grid.csv", grid_rows)
        best = {}
        for r in grid_rows:
            if r.get("diverged"):
                continue
            k = (r["method"], r["depth"])
            if k not in best or r["val_acc"] > best[k]["val_acc"]:
                best[k] = r
        summary["C6_best_lr"] = {
            f"{k[0]}@L{k[1]}": (v["lr"], v["val_acc"]) for k, v in best.items()
        }
        print("C6 done", summary["C6_best_lr"], flush=True)
    lr_of = {"ranking_ffa": 0.1, "threshold_ffa": 0.1, "aggregate_bp": 0.1}
    if "C6_best_lr" in summary:
        for m in lr_of:
            cands = [v for k, v in summary["C6_best_lr"].items() if k.startswith(m)]
            if cands:
                lr_of[m] = max(cands, key=lambda t: t[1])[0]
    if "c3" in only or "c4" in only:
        rows, srows = [], []
        for method in ("ranking_ffa", "threshold_ffa", "aggregate_bp"):
            for L in depths:
                for s in seeds:
                    r, sr = run_training(
                        method,
                        L,
                        lr_of[method],
                        s,
                        epochs,
                        width,
                        diag,
                        matched_steps=("c4" in only and method != "aggregate_bp"),
                    )
                    rows += r
                    srows += sr
            print("C3", method, "done", flush=True)
        write_csv(a.out / "c3_depth_diagnostics.csv", rows)
        write_csv(a.out / "c4_matched_steps.csv", srows)
    if "c8" in only:
        summary["C8_lr"] = check_c8(
            a.out,
            depths,
            [0, 1, 2] if q else [0, 1, 2, 3, 4],
            epochs,
            width,
            [float(v) for v in a.c8_lrs.split(",")],
        )
    if "c5" in only:
        rows = []
        L = 16
        for opt_name, sched in (
            ("sgd", "uniform"),
            ("sgd", "increasing"),
            ("sgd", "decreasing"),
            ("adam", "uniform"),
        ):
            lr = lr_of["ranking_ffa"] if opt_name == "sgd" else 1e-3
            for s in seeds:
                r, _ = run_training(
                    "ranking_ffa",
                    L,
                    lr,
                    s,
                    epochs,
                    width,
                    diag,
                    optimizer=opt_name,
                    eta_schedule=sched,
                )
                rows += r
        write_csv(a.out / "c5_schedules.csv", rows)
        print("C5 done", flush=True)
    summary["lr_used"] = lr_of
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
