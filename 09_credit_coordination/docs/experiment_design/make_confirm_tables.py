"""Tables of the confirmation runs (FORMULATION 14).

Usage (package root): python docs/experiment_design/make_confirm_tables.py \
    --followup results/followup --confirm results/confirm
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "scripts")]
from analyze_campaign import probe0, read, show, slopes  # noqa: E402
from make_followup_figs import final, rows, same_state, slope_of  # noqa: E402
from make_paper_figs import OUT  # noqa: E402

LAST = 50


def study(name, parts):
    """Rows of one network family and the per-seed slopes of collaborative FF."""
    out = [f"{name} {r}" for r in rows(parts, (4, 16, 64))]
    credit = pd.concat([probe0(read(root, stage, "credit")) for root, stage in parts])
    own = {}
    for arm in ("rank", "coll"):
        for epoch in (0, LAST):
            own[arm, epoch] = slopes(credit[(credit.arm == arm) & (credit.epoch == epoch)], "CUE")[0]
        out.append(f"  own-state slope {arm}: init {show(own[arm, 0])} final {show(own[arm, LAST])}")
    for state in ("rank", "coll"):
        w = same_state(parts, state)
        out.append(f"  on {state} states: slope ranking {show(slope_of(w.CUE['rank']))}, "
                   f"collaborative {show(slope_of(w.CUE['coll']))}")
        if state == "rank":
            x = np.log(w.loc[64])
            out.append(f"  L=64 log ratio budget minus descent: {show(x['O', 'rank'] - x['O', 'coll'] - x['D', 'rank'] + x['D', 'coll'])}")
    acc = 100 * final(parts, "training").pivot_table(index=["depth", "seed"], columns="arm", values="val_acc")
    out.append("  accuracy, collaborative minus ranking: "
               + " & ".join(show(acc.loc[d].coll - acc.loc[d]["rank"], 2) for d in (4, 16, 64)))
    layer = pd.concat([read(root, stage, "layer") for root, stage in parts])
    against = layer[layer.local_cos < 0].groupby(["arm", "depth", "epoch"]).size().to_dict()
    out.append(f"  blocks against the task: {against or 'none'}")
    return out, own["coll", LAST]


def turning(path):
    t = pd.read_csv(path)
    t["gap"] = t.tail_cue - t.cue
    out = [f"{path.name}: {len(t)} checkpoints, max |CUE - logged| {(t.cue - t.recorded_cue).abs().max():.1e}"]
    cols = ["turning_cap", "cue_first_metric", "cue", "tail_cue", "gap"]
    out.append(t.groupby(["stage", "depth"])[cols].mean().round(3).to_string())
    for stage, g in t.groupby("stage"):
        p = g.pivot(index="seed", columns="depth", values="turning_cap")
        out.append(f"  {stage}: angle 16 to 64 {show(p[64] - p[16])}; tail minus collaborative "
                   + " & ".join(show(x.gap) for _, x in g.groupby("depth")))
    inside = t[t.turning_cap < np.pi / 2]
    out.append(f"  cone bound violated: {int((inside.cue_first_metric < np.cos(inside.turning_cap) ** 2).sum())} of {len(inside)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--followup", required=True)
    ap.add_argument("--confirm", required=True)
    a = ap.parse_args()
    out = []
    for data in ("fashion", "cifar100"):
        final_slope = {}
        for scale in ("inv", "sqrt"):
            text, final_slope[scale] = study(f"{data} {scale}", [(a.confirm, f"r1_{data}_{scale}")])
            out += text
        gap = np.array(final_slope["sqrt"]) - np.array(final_slope["inv"])
        out.append(f"R1 {data}: collaborative slope at 1/2 minus at 1: {show(gap)}")
    out += study("width 512", [(a.followup, "s3_width"), (a.confirm, "r2_width")])[0]
    for name in ("turning_s1.csv", "turning_r1.csv"):
        out += turning(Path(a.confirm, name))
    (OUT / "tables_confirm.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
