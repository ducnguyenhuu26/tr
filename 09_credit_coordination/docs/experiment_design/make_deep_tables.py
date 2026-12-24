"""Apply the reading rules of FORMULATION 15 to the R3 runs.

Usage: python docs/experiment_design/make_deep_tables.py results/deep
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

MARGIN, DEPTHS = 0.03, [64, 128, 256]
DATA = {"cifar10": "CIFAR-10", "fashion": "Fashion-MNIST", "cifar100": "CIFAR-100"}
SCALES = {"inv": "1", "sqrt": "1/2"}


def interval(values):
    v = np.asarray(values, float)
    if len(v) < 2 or not np.isfinite(v).all():
        return np.nan, np.nan
    return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5


def slopes(cue):
    """One least-squares slope per seed. ``cue`` has seeds in rows, depths in columns."""
    table = cue[DEPTHS]
    if table.isna().any().any() or (table <= 0).any().any():
        return pd.Series(np.nan, table.index)
    x = np.log(DEPTHS)
    x = x - x.mean()
    return pd.Series(np.log(table.to_numpy()) @ x / (x @ x), table.index)


def reading(mean, half):
    if not np.isfinite(mean):
        return "unresolved (undefined slope)"
    if -MARGIN < mean - half and mean + half < MARGIN:
        return "levels off"
    return "keeps declining" if mean + half < 0 else "unresolved"


def load_stage(root, stage):
    """Collaborative, ranking and matched CUE after the last epoch, and lost runs."""
    rows, lost = [], []
    for path in sorted((root / stage / "runs").glob("*/config_resolved.json")):
        job, run = json.loads(path.read_text(encoding="utf-8")), path.parent
        status = json.loads((run / "status.json").read_text(encoding="utf-8"))
        name = (job["method"], job["depth"], job["seed"])
        if status.get("status") != "ok":
            lost.append((*name, status.get("status")))
            continue
        rules = pd.read_csv(run / "rules.csv")
        rules = rules[rules.epoch == job["epochs"]].set_index("rule").CUE
        kinds = {"own": rules[job["method"]]}
        if job["method"] == "ranking_ffa":
            kinds["matched"] = rules["direct_ffa"]
        rows += [(*name, kind, value) for kind, value in kinds.items()]
    return pd.DataFrame(rows, columns=["method", "depth", "seed", "kind", "CUE"]), lost


def report(tables, title):
    print(f"\n## {title}\n")
    print("| Data | a | Rule | CUE at 64 / 128 / 256 | slope | reading |")
    print("|---|---|---|---|---|---|")
    fitted = {}
    for (data, scale), frame in tables.items():
        for label, method, kind in (
            ("collaborative", "direct_ffa", "own"),
            ("shared on ranking", "ranking_ffa", "matched"),
            ("ranking", "ranking_ffa", "own"),
        ):
            part = frame[(frame.method == method) & (frame.kind == kind)]
            cue = part.pivot(index="seed", columns="depth", values="CUE")
            cue = cue.reindex(columns=DEPTHS)
            values = slopes(cue)
            fitted[data, scale, label] = values
            mean, half = interval(values)
            shown = " / ".join(f"{cue[d].mean():.3f}" for d in DEPTHS)
            rule = reading(mean, half) if label == "collaborative" else ""
            print(
                f"| {DATA[data]} | {SCALES[scale]} | {label} | {shown} "
                f"| {mean:+.3f} ± {half:.3f} (n={len(values)}) | {rule} |"
            )
    print("\nSlope at a = 1/2 minus slope at a = 1, same seeds, collaborative (P2):")
    for data in DATA:
        pair = [fitted.get((data, s, "collaborative")) for s in ("sqrt", "inv")]
        if None in [None if p is None else 1 for p in pair]:
            continue
        mean, half = interval((pair[0] - pair[1]).to_numpy())
        verdict = "holds" if mean + half < 0 else "does not hold"
        print(f"  {DATA[data]}: {mean:+.3f} ± {half:.3f}, P2 {verdict}")


def main(root):
    tables = {}
    for data in DATA:
        for scale in SCALES:
            stage = f"r3_{data}_{scale}"
            if not (root / stage / "runs").is_dir():
                print(f"missing stage {stage}")
                continue
            tables[data, scale], lost = load_stage(root, stage)
            if lost:
                print(f"{stage}: {len(lost)} runs without a result: {lost}")
    report(tables, "Probe of the runs (100 pairs)")
    path = root / "probe_size.csv"
    if path.exists():
        probe = pd.read_csv(path)
        for size, part in probe.groupby("size"):
            again = {}
            for (data, scale), _ in tables.items():
                frame = part[part.stage == f"r3_{data}_{scale}"]
                own = frame[frame.rule == frame.method].assign(kind="own")
                shared = frame[
                    (frame.method == "ranking_ffa") & (frame.rule == "direct_ffa")
                ].assign(kind="matched")
                again[data, scale] = pd.concat([own, shared])
            report(again, f"New probe with {size} pairs")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(Path(sys.argv[1]))
