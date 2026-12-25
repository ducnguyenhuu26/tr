"""Apply the reading rules of FORMULATION 16 and 17 to the R4 and R5 runs.

Usage: python docs/experiment_design/make_placement_tables.py results/night
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "fashion": "Fashion-MNIST"}
STAGES = {f"r4_{d}": f"R4, {title}" for d, title in DATA.items()}
STAGES["r4_width"] = "R4, CIFAR-10 at width 512"
for _scale, _name in (("sqrt", "1/2"), ("inv", "1")):
    STAGES |= {f"r5_{d}_{_scale}": f"R5, {t}, a = {_name}" for d, t in DATA.items()}
RULES = {
    "ranking_ffa": "ranking",
    "shared_first_ffa": "shared, first 8",
    "shared_last_ffa": "shared, last 8",
    "direct_ffa": "shared, all",
}
ALIGNED = {
    "direct_ffa": "collaborative",
    "aligned_first_ffa": "aligned, first 8",
    "aligned_last_ffa": "aligned, last 8",
    "aligned_ffa": "aligned, all",
}
MIN_SEEDS = 8


def interval(values):
    v = np.asarray(values, float)
    if len(v) < 2 or not np.isfinite(v).all():
        return np.nan, np.nan
    return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5


def utilization(layer, method):
    """CUE of one update rule, from the logged gradients of ``layer`` (one probe)."""
    layer = layer.sort_values("layer_id")
    depth = len(layer)
    own_dot, own_norm = layer.dot_pg.to_numpy(), layer.g_norm.to_numpy()
    shared_dot = own_dot - layer.mismatch_increment.to_numpy()
    chosen = np.zeros(depth, bool)
    if "_first_" in method:
        chosen[: depth // 8] = True
    elif "_last_" in method:
        chosen[-(depth // 8) :] = True
    elif method == "aligned_ffa":
        chosen[:] = True
    if method.startswith("aligned"):  # same length, cosine one
        size = depth * layer.b_norm.to_numpy() * own_norm
        return np.where(chosen, size, own_dot).sum() / size.sum()
    # The log of a placed rule holds the ranking gradient in every block. The log of
    # collaborative FF already holds the shared gradient.
    dot = np.where(chosen, shared_dot, own_dot)
    norm = np.where(chosen, layer.d_norm.to_numpy(), own_norm)
    return dot.sum() / (depth * (layer.b_norm.to_numpy() * norm).sum())


def load_stage(root, stage):
    rows, lost = [], []
    for path in sorted((root / stage / "runs").glob("*/config_resolved.json")):
        job, run = json.loads(path.read_text(encoding="utf-8")), path.parent
        status = {}
        if (run / "status.json").exists():
            status = json.loads((run / "status.json").read_text(encoding="utf-8"))
        name = (job["method"], job["lr"], job["seed"])
        if status.get("status") != "ok":
            lost.append((*name, status.get("status")))
            continue
        train = pd.read_csv(run / "training.csv").set_index("epoch")
        layer = pd.read_csv(run / "layer.csv")
        layer = layer[(layer.epoch == job["epochs"]) & (layer.probe_id == 0)]
        cue = utilization(layer, job["method"])
        rows.append((*name, 100 * train.val_acc[job["epochs"]], cue))
    return pd.DataFrame(rows, columns=["method", "lr", "seed", "acc", "cue"]), lost


def per_seed(frame, column, rates, rules=RULES):
    """Seeds in rows, rules in columns, averaged over the rates. Complete seeds only."""
    wide = frame.pivot(index="seed", columns=["method", "lr"], values=column)
    wide = wide.reindex(columns=pd.MultiIndex.from_product([rules, rates])).dropna()
    return wide.T.groupby(level=0).mean().T[list(rules)]


def reading(acc):
    """P1, P2 and P3 of FORMULATION 16 for one data set."""
    base = acc["ranking_ffa"]
    gain = acc["direct_ffa"] - base
    first, last = acc["shared_first_ffa"] - base, acc["shared_last_ffa"] - base
    tests = {
        "P1": first - gain / 2,
        "P2": first - last,
        "P3": gain / 2 - last,
    }
    bounds = {name: interval(v) for name, v in tests.items()}
    mean, half = interval(gain)
    if len(acc) < MIN_SEEDS or not np.isfinite(mean):
        verdict = dict.fromkeys(tests, "undecided (too few complete seeds)")
    elif mean - half <= 0:
        verdict = dict.fromkeys(tests, "not testable (no gain to recover)")
    else:
        verdict = {
            name: "holds" if m - h > 0 else "does not hold"
            for name, (m, h) in bounds.items()
        }
    return bounds, verdict


def reading_aligned(acc):
    """U1 and U2 of FORMULATION 17 for one data set and scaling."""
    base = acc["direct_ffa"]
    tests = {
        "U1": acc["aligned_ffa"] - base,
        "U2": acc["aligned_first_ffa"] - acc["aligned_last_ffa"],
    }
    bounds = {name: interval(v) for name, v in tests.items()}
    if len(acc) < MIN_SEEDS:
        return bounds, dict.fromkeys(tests, "undecided (too few complete seeds)")
    verdict = {
        name: "holds" if m - h > 0 else "does not hold" for name, (m, h) in bounds.items()
    }
    if verdict["U1"] != "holds":
        verdict["U2"] = "not testable (no gain to place)"
    return bounds, verdict


def main(root):
    for stage, title in STAGES.items():
        rules, read = (RULES, reading) if stage[1] == "4" else (ALIGNED, reading_aligned)
        base = next(iter(rules))
        if not (root / stage / "runs").is_dir():
            print(f"missing stage {stage}")
            continue
        plan = json.loads((root / stage / "plan.json").read_text(encoding="utf-8"))
        frame, lost = load_stage(root, stage)
        rates = sorted({float(r["base_lr"]) for r in plan["runs"]})
        print(f"\n## {title}: {len(frame)} of {len(plan['runs'])} runs finished")
        if lost:
            print(f"runs without a result: {lost}")
        if frame.empty:
            continue
        for chosen in [rates] + ([[r] for r in rates] if len(rates) > 1 else []):
            acc = per_seed(frame, "acc", chosen, rules)
            cue = per_seed(frame, "cue", chosen, rules)
            print(f"\nrates {chosen}, {len(acc)} complete seeds")
            print(f"| Rule | validation accuracy | gain over {rules[base]} | CUE |")
            print("|---|---|---|---|")
            for rule, label in rules.items():
                gain, half = interval(acc[rule] - acc[base])
                print(
                    f"| {label} | {acc[rule].mean():.2f} | {gain:+.2f} ± {half:.2f} "
                    f"| {cue[rule].mean():.3f} |"
                )
            bounds, verdict = read(acc)
            if chosen == rates:
                for name, (mean, half) in bounds.items():
                    print(f"{name}: {mean:+.2f} ± {half:.2f}, {verdict[name]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(Path(sys.argv[1]))
