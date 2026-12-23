"""Apply the pre-registered decision rules (FORMULATION 7 and 12.5) to a finished campaign.

Usage: python scripts/analyze_campaign.py --root results/campaign [--out results/analysis]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from credit_coordination.experiments import block_lr_multipliers  # noqa: E402

NAME = {"ranking_ffa": "rank", "direct_ffa": "coll", "threshold_ffa": "thr", "aggregate_bp": "bp"}
STAGES = "g1 g2 g3 g1b g4 g4_adam g6grid_fashion g6_fashion g6grid_cifar100 g6_cifar100".split()
STAGES += [f"g5{k}_L{n}" for n in (4, 8, 16) for k in ("grid", "")]


def read(root, stage, table):
    """One long table over the runs of a stage, with the run settings as columns."""
    frames = []
    for run in sorted(Path(root, stage).glob("**/runs/*")):
        path = run / f"{table}.csv"
        if not path.exists() or path.stat().st_size == 0:
            continue
        meta = json.loads((run / "config_resolved.json").read_text(encoding="utf-8"))
        frame = pd.read_csv(path)
        keep = ("method", "depth", "seed", "lr", "optimizer", "block_lr_schedule", "dataset")
        for key in keep:
            frame[key] = meta.get(key)
        if meta.get("residual_blocks"):  # the CNN runner names its depth differently
            frame["depth"] = meta["residual_blocks"]
        frame["arm"] = NAME.get(meta["method"], meta["method"])
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def interval(values):
    """Mean and 95% t half-width over seeds."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (v.mean() if len(v) else np.nan), np.nan
    return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def show(values, digits=3):
    m, h = interval(values)
    return f"{m:.{digits}f} ±{h:.{digits}f}"


def slopes(frame, column):
    """Per-seed slope of log(column) on log(depth); nonpositive values are reported."""
    out, bad = [], 0
    for _, g in frame.groupby("seed"):
        ok = g[column] > 0
        bad += int((~ok).sum())
        if ok.sum() >= 2:
            out.append(np.polyfit(np.log(g.depth[ok]), np.log(g[column][ok]), 1)[0])
    return out, bad


def probe0(frame):
    return frame[frame.probe_id == 0] if "probe_id" in frame else frame


def integrity(root):
    rows = []
    for stage in STAGES:
        states = [
            json.loads(p.read_text(encoding="utf-8")).get("status")
            for p in Path(root, stage).glob("runs/*/status.json")
        ]
        rows.append((stage, len(states), states.count("ok")))
    print(pd.DataFrame(rows, columns=["stage", "runs", "ok"]).to_string(index=False))


def depth_study(root, stage, out=None):
    credit, train, rules = (read(root, stage, t) for t in ("credit", "training", "rules"))
    credit = probe0(credit)
    last = credit.epoch.max()
    end = credit[credit.epoch == last]
    print(f"\n=== {stage}: final epoch {last} ===")
    print("duplicated (run, epoch):", int(credit.duplicated(["run_id", "epoch"]).sum()),
          "| max scaled balance error:", f"{credit.balance_error_scaled.max():.1e}",
          "| invalid rows:", int((~credit.valid.astype(bool)).sum()))
    acc = train[train.epoch == train.epoch.max()]
    table = end.groupby(["arm", "depth"]).agg(
        lr=("lr", "first"), n=("CUE", "size"), CUE=("CUE", show), CUE_direct=("CUE_direct", show),
        V_O=("V_over_O", show), X_O=("X_over_O", show), neg=("negative_budget_share", show),
        ELC=("ELC", "mean"))
    table["val_acc"] = acc.groupby(["arm", "depth"]).val_acc.agg(lambda v: show(100 * v, 2))
    print(table.to_string())
    print("\nH1/H3 slopes of log CUE on log L (mean and 95% t-interval over seeds)")
    for arm in ("rank", "coll", "thr"):
        for column in ("CUE", "CUE_direct"):
            parts = []
            for epoch in sorted({0, 10, last}):
                part = credit[(credit.arm == arm) & (credit.epoch == epoch)]
                if len(part):
                    s, bad = slopes(part, column)
                    parts.append(f"ep{epoch}: {show(s)}" + (f" [{bad} nonpositive]" if bad else ""))
            if parts:
                print(f"  {arm:5} {column:10}", " | ".join(parts))
    if len(rules):
        same_checkpoint(rules, last)
    if out:
        table.to_csv(Path(out) / f"{stage}_final.csv")
    return credit, train, rules


def same_checkpoint(rules, epoch):
    """H4: ranking against collaborative credit on identical states, paired by seed."""
    label = {r: ("rank" if "rank" in r else "coll" if "direct" in r or "coll" in r else "thr")
             for r in rules.rule.unique()}
    rules = rules.assign(r=rules.rule.map(label))
    print("\nH4 paired rule effect: log ratios ranking / collaborative on the same checkpoint")
    for state in ("rank", "coll", "bp"):
        part = rules[(rules.arm == state) & (rules.epoch == epoch)]
        for depth, g in part.groupby("depth"):
            a = g[g.r == "rank"].set_index("seed")
            b = g[g.r == "coll"].set_index("seed").loc[a.index]
            ok = (a.D > 0) & (b.D > 0)
            budget, descent = np.log(a.O / b.O), np.log(a.D[ok] / b.D[ok])
            print(f"  state {state:5} L={depth:<3} O ratio {np.exp(budget.mean()):5.2f}"
                  f"  D ratio {np.exp(descent.mean()):5.2f}  delta {show(budget[ok] - descent)}"
                  f"  CUE {a.CUE.mean():.3f} vs {b.CUE.mean():.3f}  X>0 {int((a.X > 0).sum())}/{len(a)}"
                  f"  D>0 {int(ok.sum())}/{len(a)}")


def transport(root, stage):
    t = read(root, stage, "transport")
    if len(t):
        print(f"\nTransport ({stage}): min sigma_min(F_j) and share of blocks with ||A_j|| >= L")
        g = t.groupby(["arm", "epoch", "depth"])
        print(pd.DataFrame({"sigma_min": g.sigma_min.min(),
                            "violated": 1 - g.norm_condition_holds.mean()})
              .unstack("depth").round(3).to_string())


def update_cue(root, stage):
    """Utilization of the applied update eta_j g_j; raw CUE ignores the block rates."""
    layer = probe0(read(root, stage, "layer"))
    layer = layer[(layer.arm == "coll") & (layer.epoch == 50) & layer.depth.isin([16, 64])]
    rows = []
    for (depth, seed, schedule), g in layer.groupby(
        ["depth", "seed", layer.block_lr_schedule.fillna("uniform")]):
        g = g.sort_values("layer_id")
        eta = np.array(block_lr_multipliers(schedule, int(depth)))
        cue = (eta * g.dot_pg).sum() / (eta * depth * g.b_norm * g.g_norm).sum()
        rows.append((schedule, depth, seed, cue))
    return rows


def rates(root):
    parts = [probe0(read(root, s, "credit")) for s in ("g2", "g4", "g4_adam")]
    parts[0] = parts[0][(parts[0].arm == "coll") & parts[0].depth.isin([16, 64])]
    accs = [read(root, s, "training") for s in ("g2", "g4", "g4_adam")]
    accs[0] = accs[0][(accs[0].arm == "coll") & accs[0].depth.isin([16, 64])]
    c, a = pd.concat(parts), pd.concat(accs)
    keys = ["optimizer", "block_lr_schedule", "depth"]
    for f in (c, a):
        f["block_lr_schedule"] = f.block_lr_schedule.fillna("uniform")
        f["optimizer"] = f.optimizer.fillna("SGD")
    c, a = c[c.epoch == 50], a[a.epoch == 50]
    t = c.groupby(keys).agg(n=("CUE", "size"), CUE=("CUE", show), V_O=("V_over_O", show))
    t["val_acc"] = a.groupby(keys).val_acc.agg(lambda v: show(100 * v, 2))
    print("\n=== G4: block learning rates, collaborative FF ===\n" + t.to_string())
    u = pd.DataFrame(update_cue(root, "g2") + update_cue(root, "g4"),
                     columns=["schedule", "depth", "seed", "CUE_update"])
    print(u.groupby(["schedule", "depth"]).CUE_update.agg(show).to_string())
    adam = parts[2][parts[2].epoch == 50]
    print("Adam, applied update:", adam.groupby("depth").preconditioned_CUE.agg(show).to_dict())


def first_order(root):
    """H2: utilization against the realized local / norm-matched-oracle decrease."""
    steps, credit = read(root, "g3", "steps"), probe0(read(root, "g3", "credit"))
    keys = ["run_id", "epoch", "alpha_multiplier"]
    wide = steps.pivot_table(index=keys, columns="direction", values="actual_reduction").reset_index()
    wide = wide.merge(credit[["run_id", "epoch", "CUE", "arm", "depth", "seed"]], on=["run_id", "epoch"])
    print("\n=== G3 / H2: CUE against realized decrease ratio ===")
    for mult, g in wide[wide.alpha_multiplier > 0].groupby("alpha_multiplier"):
        good = g[g.matched_norm_oracle > 0]
        ratio = good.raw_local / good.matched_norm_oracle
        rho = stats.spearmanr(good.CUE, ratio).statistic
        by_arm = " ".join(f"{m}:{stats.spearmanr(q.CUE, q.raw_local / q.matched_norm_oracle).statistic:.2f}"
                          for m, q in good.groupby("arm"))
        print(f"  step {mult:<7} n={len(good)}/{len(g)}  median|ratio-CUE| {(ratio - good.CUE).abs().median():.4f}"
              f"  spearman {rho:.2f} ({by_arm})  local step lowers T {np.mean(g.raw_local > 0):.0%}"
              f"  oracle {np.mean(g.matched_norm_oracle > 0):.0%}  random {np.mean(g.matched_norm_random > 0):.0%}")
    return wide


def convolutional(root):
    print("\n=== G5: residual CNN, epoch 100, 3 seeds ===")
    credit = [probe0(read(root, f"g5_L{n}", "credit")) for n in (4, 8, 16)]
    credit = pd.concat([c for c in credit if len(c)])
    train = pd.concat([read(root, f"g5_L{n}", "training") for n in (4, 8, 16)])
    end, acc = credit[credit.epoch == 100], train[train.epoch == 100]
    t = end.groupby(["arm", "depth"]).agg(lr=("lr", "first"), n=("CUE", "size"), CUE=("CUE", show),
        CUE_direct=("CUE_direct", show), X_O=("X_over_O", show), neg=("negative_budget_share", show))
    t["val_acc"] = acc.groupby(["arm", "depth"]).val_acc.agg(lambda v: show(100 * v, 2))
    print(t.to_string())
    for depth, g in end[end.arm == "rank"].groupby("depth"):
        # the collaborative rule at the same state: D_direct = D - X
        budget, descent = np.log(g.O / g.O_direct), np.log(g.D / (g.D - g.X))
        print(f"  same ranking checkpoint L={depth}: O ratio {np.exp(budget.mean()):.2f}"
              f"  D ratio {np.exp(descent.mean()):.2f}  delta {show(budget - descent)}")


def grid_sensitivity(root):
    """S8 (exploratory): does the rule effect depend on the selected learning rate?"""
    runs = pd.concat([read(root, s, "credit") for s in ("g1", "g1_ext")])
    acc = pd.concat([read(root, s, "training") for s in ("g1", "g1_ext")])
    runs, acc = probe0(runs)[lambda f: f.epoch == 10], acc[acc.epoch == 10]
    print("\n=== S8: G1 grid, epoch 10, one seed ===")
    for name, f, col, k in (("validation accuracy (%)", acc, "val_acc", 100), ("CUE", runs, "CUE", 1)):
        print(name + "\n" + (k * f.pivot_table(index=["arm", "depth"], columns="lr", values=col))
              .round(1 if k > 1 else 2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    integrity(a.root)
    depth_study(a.root, "g2", a.out)
    transport(a.root, "g2")
    rates(a.root)
    first_order(a.root)
    convolutional(a.root)
    grid_sensitivity(a.root)
    for stage in ("g6_fashion", "g6_cifar100"):
        depth_study(a.root, stage, a.out)


if __name__ == "__main__":
    main()
