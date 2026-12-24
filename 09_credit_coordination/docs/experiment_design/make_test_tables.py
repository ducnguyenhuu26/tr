"""Test accuracies of the paper from the single evaluation (scripts/evaluate_test.py).

Usage (package root): python docs/experiment_design/make_test_tables.py \
    --csv results/test/test_accuracy.csv --roots results/campaign results/followup results/confirm
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "scripts")]
from analyze_campaign import NAME, show  # noqa: E402
from make_followup_figs import cell  # noqa: E402
from make_paper_figs import OUT  # noqa: E402

ARMS = ("thr", "rank", "coll", "bp")
FAMILIES = {
    "main depth study": ["g2"],
    "CIFAR-10 kappa=1": ["s1_inv"], "CIFAR-10 kappa=1/2": ["s1_sqrt"], "CIFAR-10 kappa=0": ["s1_none"],
    "Fashion-MNIST, 7 seeds": ["g6_fashion", "s2_fashion"],
    "CIFAR-100, 7 seeds": ["g6_cifar100", "s2_cifar100"],
    "width 512, 7 seeds": ["s3_width", "r2_width"], "CNN": ["g5_L4", "g5_L8"],
    "Fashion-MNIST kappa=1": ["r1_fashion_inv"], "Fashion-MNIST kappa=1/2": ["r1_fashion_sqrt"],
    "CIFAR-100 kappa=1": ["r1_cifar100_inv"], "CIFAR-100 kappa=1/2": ["r1_cifar100_sqrt"],
}


def wide(t, column):
    return 100 * t.pivot(index=["depth", "seed"], columns="arm", values=column)


def check(t, roots):
    """Every finished run of the listed stages appears once, with its logged validation accuracy."""
    print(len(t), "rows,", int(t.run_id.duplicated().sum()), "repeated run ids,", int(t.isna().sum().sum()), "missing values")
    for stage, g in t.groupby("stage"):
        found = [Path(r, stage, "runs") for r in roots if Path(r, stage, "runs").is_dir()]
        have = {p.parent.name for f in found for p in f.glob("*/training.csv")}
        if have != set(g.run_id):
            print("  MISMATCH", stage, len(have), "local,", len(g), "in the table")
        for f in found:
            for run, value in zip(g.run_id, g.validation_accuracy):
                path = f / run / "training.csv"
                if path.exists():
                    log = pd.read_csv(path).dropna(subset=["val_acc"])
                    if abs(log.loc[log.epoch.idxmax(), "val_acc"] - value) > 1e-9:
                        print("  validation differs", stage, run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--roots", nargs="+", required=True)
    a = ap.parse_args()
    t = pd.read_csv(a.csv)
    t["arm"] = t.method.map(NAME)
    check(t, a.roots)
    out = []
    for name, stages in FAMILIES.items():
        part = t[t.stage.isin(stages)]
        test, val = wide(part, "test_accuracy"), wide(part, "validation_accuracy")
        arms = [x for x in ARMS if x in test]
        for d, g in test.groupby("depth"):
            v = val.loc[d]
            g = g.droplevel("depth")
            line = f"{name} L={d} n={len(g)} | " + " & ".join(f"{x} {cell(g[x], 1)}" for x in arms)
            line += " | val " + " ".join(f"{v[x].mean():.1f}" for x in arms)
            line += f" | coll-rank {show(g.coll - g['rank'], 2)} (val {show(v.coll - v['rank'], 2)})"
            if "bp" in arms:
                line += f" | bp-coll {show(g.bp - g.coll, 2)} (val {show(v.bp - v.coll, 2)})"
            out.append(line)
        if name.endswith("7 seeds"):
            for label, seeds in (("0-2", range(3)), ("3-6", range(3, 7))):
                g = test[test.index.get_level_values("seed").isin(seeds)]
                gain = (g.coll - g["rank"]).groupby("depth")
                out.append(f"  gain, seeds {label}: " + " & ".join(show(x, 2) for _, x in gain))
    for data in ("CIFAR-10", "Fashion-MNIST", "CIFAR-100"):
        one, half = (wide(t[t.stage.isin(FAMILIES[f"{data} kappa={k}"])], "test_accuracy") for k in ("1", "1/2"))
        out.append(f"{data} L=64, 1/2 minus 1: " + ", ".join(f"{x} {show(half.loc[64][x] - one.loc[64][x], 2)}" for x in ARMS[1:]))
    out += schedules(t, a.roots)
    text = "\n".join(out)
    (OUT / "tables_test.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def schedules(t, roots):
    """Collaborative FF under each block-rate schedule, minus the uniform one on the same seeds."""
    part = t[(t.arm == "coll") & (t.depth.isin([16, 64])) & t.stage.isin(["g2", "g4", "g4_adam"])].copy()
    setting = {}
    for stage in part.stage.unique():
        for path in (p for r in roots for p in Path(r, stage, "runs").glob("*/config_resolved.json")):
            job = json.loads(path.read_text(encoding="utf-8"))
            schedule = job.get("block_lr_schedule", "uniform")
            setting[path.parent.name] = "Adam" if job["optimizer"] == "Adam" else schedule
    part["arm"] = part.run_id.map(setting)
    test, out = wide(part, "test_accuracy"), []
    for d, g in test.groupby("depth"):
        out += [f"{x} L={d}: {g[x].mean():.1f}, minus uniform {show(g[x] - g.uniform, 2)}" for x in g]
    return out


if __name__ == "__main__":
    main()
