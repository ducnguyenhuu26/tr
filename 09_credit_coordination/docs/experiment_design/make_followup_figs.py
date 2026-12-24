"""Figure and LaTeX rows of the follow-up study (FORMULATION 13).

Usage (package root): python docs/experiment_design/make_followup_figs.py \
    --main results/campaign --followup results/followup
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "scripts")]
from analyze_campaign import interval, probe0, read, show, slopes  # noqa: E402
from make_paper_figs import BLUE, INK, ORANGE, OUT, plt  # noqa: E402

LAST = 50
SCALES = (("1", "s1_inv", BLUE, "o", r"$\kappa=1$"),
          ("1/2", "s1_sqrt", ORANGE, "s", r"$\kappa=1/2$"),
          ("0", "s1_none", INK, "D", r"$\kappa=0$"))


def final(parts, table):
    f = pd.concat([probe0(read(root, stage, table)) for root, stage in parts])
    return f[f.epoch == f.epoch.max()]


def same_state(parts, state="rank"):
    """CUE, D and O of both rules on the checkpoints of one of them."""
    r = final(parts, "rules")
    r = r[r.arm == state]
    r = r[~r.rule.str.contains("threshold")]
    kind = r.rule.map(lambda s: "rank" if "rank" in s else "coll")
    return r.assign(kind=kind).pivot_table(index=["depth", "seed"], columns="kind", values=["CUE", "D", "O"])


def slope_of(series):
    return [np.polyfit(np.log(g.index.get_level_values(0)), np.log(g), 1)[0] for _, g in series.groupby("seed")]


def figure(root):
    fig, ax = plt.subplots(1, 2, figsize=(3.33, 1.5))
    x = np.arange(3)
    for name, stage, color, marker, label in SCALES:
        c = probe0(read(root, stage, "credit"))
        c = c[c.arm == "coll"]
        for a, epoch, value in ((ax[0], LAST, lambda v: v), (ax[1], 0, lambda v: 1 - v)):
            p = [interval(value(c[(c.epoch == epoch) & (c.depth == d)].CUE)) for d in (4, 16, 64)]
            a.errorbar(x, [m for m, _ in p], [h for _, h in p], color=color, marker=marker, ms=3, lw=1.2,
                       elinewidth=0.7, capsize=1.5, label=label)
    ax[0].set(ylabel="CUE", ylim=(0.3, 1), title="(a) After training")
    ax[1].set(ylabel=r"$1-$CUE", yscale="log", title="(b) At initialization", ylim=(1e-3, 0.5))
    handles, labels = ax[0].get_legend_handles_labels()
    ax[0].legend([h[0] for h in handles], labels, loc="lower left", handlelength=1.4, borderpad=0.1)
    for a in ax:
        a.set_xticks(x, (4, 16, 64))
        a.set_xlabel("depth $L$", labelpad=1)
    fig.tight_layout(pad=0.2, w_pad=0.8)
    fig.savefig(OUT / "fig_scaling.pdf")
    fig.savefig(OUT / "fig_scaling.png", dpi=220)
    plt.close(fig)


def cell(v, digits):
    text = f"{np.mean(v):.{digits}f}".removeprefix("0") if digits > 1 else f"{np.mean(v):.{digits}f}"
    spread = f"{np.std(v, ddof=1):.{digits}f}"
    return f"\\ms{{{text}}}{{{spread.removeprefix('0') if digits > 1 else spread}}}"


def rows(parts, depths, arms=("rank", "coll", "bp")):
    c, t, w = final(parts, "credit"), final(parts, "training"), same_state(parts)
    for d in depths:
        pick = lambda f, a: f[(f.arm == a) & (f.depth == d)]
        ratio = [np.exp(np.log(w[k, "rank"] / w[k, "coll"])[d].mean()) for k in ("D", "O")]
        yield (f"L={d} | CUE " + " & ".join(cell(pick(c, a).CUE, 2) for a in ("rank", "coll"))
               + f" | coll weights on ranking states {w['CUE', 'coll'][d].mean():.3f}"
               + f" | D,O ratio {ratio[0]:.2f} & {ratio[1]:.2f} | acc "
               + " & ".join(cell(100 * pick(t, a).val_acc, 1) for a in arms)
               + " | V/O " + " & ".join(f"{pick(c, a).V_over_O.mean():.2f}" for a in ("rank", "coll")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--followup", required=True)
    a = ap.parse_args()
    figure(a.followup)
    out = []
    for name, stage, *_ in SCALES:
        parts = [(a.followup, stage)]
        out += [f"kappa={name} " + r for r in rows(parts, (4, 16, 64))]
        c = probe0(read(a.followup, stage, "credit"))
        for arm in ("rank", "coll"):
            s = [show(slopes(c[(c.arm == arm) & (c.epoch == e)], "CUE")[0]) for e in (0, LAST)]
            out.append(f"  own-state slope {arm}: init {s[0]} final {s[1]}")
        for state in ("rank", "coll"):
            w = same_state(parts, state).CUE
            out.append(f"  on {state} states: slope ranking {show(slope_of(w['rank']))}, collaborative {show(slope_of(w['coll']))}")
        g = read(a.followup, stage.replace("s1_", "s1grid_"), "credit")
        g = probe0(g[g.epoch == g.epoch.max()])
        for arm in ("rank", "coll"):
            s = [f"{slopes(q, 'CUE')[0][0]:.3f}" for _, q in g[g.arm == arm].groupby("lr")]
            out.append(f"  grid slopes by LR {arm}: " + " & ".join(s))
        t = final(parts, "training")
        out.append("  LR " + str(t.groupby(["arm", "depth"]).lr.first().to_dict()))
    for name, parts, arms in (
        ("fashion 7", [(a.main, "g6_fashion"), (a.followup, "s2_fashion")], ("rank", "coll")),
        ("cifar100 7", [(a.main, "g6_cifar100"), (a.followup, "s2_cifar100")], ("rank", "coll")),
        ("width 512", [(a.followup, "s3_width")], ("rank", "coll", "bp"))):
        out += [f"{name} " + r for r in rows(parts, (4, 16, 64), arms)]
        w = same_state(parts).CUE
        out.append(f"  on ranking states: slope ranking {show(slope_of(w['rank']))}, collaborative {show(slope_of(w['coll']))}")
        c = final(parts, "credit")
        out.append(f"  own-state slope {show(slopes(c[c.arm == 'rank'], 'CUE')[0])}, {show(slopes(c[c.arm == 'coll'], 'CUE')[0])}")
        out.append("  LR " + str(final(parts, "training").groupby(["arm", "depth"]).lr.first().to_dict()))
    (OUT / "tables_followup.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
