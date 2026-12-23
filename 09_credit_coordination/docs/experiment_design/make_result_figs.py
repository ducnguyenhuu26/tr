"""Section 6 figures and LaTeX table rows from a finished campaign.

Usage (package root): python docs/experiment_design/make_result_figs.py --root results/campaign
Writes fig_credit, fig_blocks and fig_step (pdf, png) and tables.txt to paper_figs/.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "scripts")]
from analyze_campaign import interval, probe0, read, slopes  # noqa: E402
from make_paper_figs import BLUE, GREY, INK, ORANGE, OUT, plt  # noqa: E402

STYLE = {"rank": (ORANGE, "s", "ranking"), "coll": (BLUE, "o", "collaborative"),
         "thr": (GREY, "^", "threshold")}
DEPTHS = [4, 8, 16, 32, 64]
LAST = 50


def curve(a, frame, column, color, marker, label, dx=0.0):
    points = [interval(frame[frame.depth == d][column]) for d in DEPTHS]
    a.errorbar(np.arange(5) + dx, [m for m, _ in points], [h for _, h in points], color=color,
               marker=marker, ms=3, lw=1.2, elinewidth=0.7, capsize=1.5, label=label)


def depth_axis(a):
    a.set_xticks(range(5), DEPTHS)
    a.set_xlabel("depth $L$", labelpad=1)


def save(fig, name):
    fig.tight_layout(pad=0.2, w_pad=0.8)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)


def ratios(rules):
    """Ranking over collaborative descent and budget at each ranking checkpoint."""
    r = rules[(rules.arm == "rank")]
    a = r[r.rule.str.contains("rank")].set_index(["depth", "seed"])
    b = r[r.rule.str.contains("direct|coll")].set_index(["depth", "seed"]).loc[a.index]
    return pd.DataFrame({"D": a.D / b.D, "O": a.O / b.O}).reset_index()


def credit_figure(end, rules):
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 1.6))
    for arm in ("coll", "rank", "thr"):
        curve(ax[0], end[end.arm == arm], "CUE", *STYLE[arm])
    ax[0].set(ylabel="CUE", ylim=(-0.1, 1.05), title="(a) Utilization on own states")
    ax[0].legend(loc="center right", bbox_to_anchor=(1.0, 0.45), handlelength=1.6)
    r = ratios(rules)
    ax[1].axhline(1, color=GREY, lw=0.7, ls=":")
    curve(ax[1], r, "O", ORANGE, "s", r"budget $\Omega_L$", -0.05)
    curve(ax[1], r, "D", INK, "D", r"descent $\mathcal{D}_L$", 0.05)
    ax[1].set(ylabel="ranking / collaborative", title="(b) Same ranking checkpoint")
    ax[1].legend(loc="upper left", handlelength=1.6)
    c = end[end.arm == "coll"]
    for column, color, marker, label in (("B_over_O", BLUE, "o", r"boundary $\mathcal{B}_L$"),
                                         ("Q_over_O", INK, "D", r"direct $\mathcal{Q}_L$"),
                                         ("V_over_O", ORANGE, "s", r"variation $\mathcal{V}_L$")):
        curve(ax[2], c, column, color, marker, label)
    ax[2].axhline(0, color=GREY, lw=0.7, ls=":")
    ax[2].set(ylabel="share of budget", ylim=(-0.75, 2.4), title="(c) Terms under collaboration")
    ax[2].legend(loc="upper left", ncol=2, handlelength=1.6, columnspacing=1.0)
    for a in ax:
        depth_axis(a)
    save(fig, "fig_credit")


def blocks_figure(layer, credit):
    fig, ax = plt.subplots(1, 2, figsize=(3.33, 1.5))
    deep = layer[(layer.epoch == LAST) & (layer.depth == 64)]
    for arm in ("coll", "rank"):
        w = deep[deep.arm == arm].pivot(index="layer_id", columns="seed", values="local_cos")
        color, _, label = STYLE[arm]
        half = stats.t.ppf(0.975, 4) * w.std(axis=1) / np.sqrt(5)
        ax[0].plot(w.index / 64, w.mean(axis=1), color=color, lw=1.2, label=label,
                   ls="-" if arm == "coll" else (0, (3, 1)))
        ax[0].fill_between(w.index / 64, w.mean(axis=1) - half, w.mean(axis=1) + half,
                           color=color, alpha=0.18, lw=0)
    ax[0].set(xlabel="position $j/L$", ylabel="cosine $c_j$", ylim=(0, 1.05),
              title="(a) Alignment, $L=64$")
    ax[0].legend(loc="lower right", handlelength=1.6)
    points = credit[credit.epoch > 0].groupby(["arm", "depth", "epoch"])[["CUE", "ELC_per_layer"]].mean()
    for arm in ("coll", "rank"):
        color, marker, _ = STYLE[arm]
        ax[1].scatter(points.loc[arm].ELC_per_layer, points.loc[arm].CUE, s=9, color=color,
                      marker=marker, lw=0.3, edgecolor="white")
    ax[1].set(xlabel="capacity per block", ylabel="CUE", title="(b) Diversity vs. use")
    save(fig, "fig_blocks")


def step_table(root):
    steps, credit = read(root, "g3", "steps"), probe0(read(root, "g3", "credit"))
    w = steps.pivot_table(index=["run_id", "epoch", "alpha_multiplier"], columns="direction",
                          values="actual_reduction").reset_index()
    w["ratio"] = w.raw_local / w.matched_norm_oracle
    return w.merge(credit[["run_id", "epoch", "CUE", "arm"]], on=["run_id", "epoch"])


def step_figure(w):
    for mult in (0.01, 0.1, 1.0):
        g = w[w.alpha_multiplier == mult]
        rho = {a: round(stats.spearmanr(x.CUE, x.ratio).statistic, 2) for a, x in g.groupby("arm")}
        print("step", mult, "n", g.groupby("arm").size().to_dict(), "spearman", rho,
              "mean ratio - CUE", (g.ratio - g.CUE).groupby(g.arm).mean().round(3).to_dict())
    fig, ax = plt.subplots(1, 3, figsize=(3.33, 1.35), sharey=True)
    for a, mult in zip(ax, (0.01, 0.1, 1.0)):
        a.plot([0.68, 1], [0.68, 1], color=GREY, lw=0.7, ls=":")
        for arm in ("rank", "coll"):  # threshold FF is near zero; its values are in the text
            g = w[(w.alpha_multiplier == mult) & (w.arm == arm)]
            color, marker, label = STYLE[arm]
            a.scatter(g.CUE, g.ratio, s=7, facecolor="none", edgecolor=color, marker=marker, lw=0.6,
                      label=label)
        a.set(title=rf"step ${mult:g}\times$", xlabel="CUE", xticks=[0.7, 0.8, 0.9, 1], yticks=[0.7, 0.8, 0.9, 1])
    ax[0].set_ylabel("realized ratio")
    ax[2].legend(loc="lower right", handletextpad=0.1, borderpad=0, fontsize=6, bbox_to_anchor=(1.06, -0.02))
    save(fig, "fig_step")


def cell(v, digits):
    return f"{np.mean(v):.{digits}f}{{\\scriptsize$\\pm${np.std(v, ddof=1):.{digits}f}}}"


def tables(root, credit, train, rules):
    out = []
    end, acc = credit[credit.epoch == LAST], train[train.epoch == LAST]
    for arm in ("thr", "rank", "coll", "bp"):
        row = []
        for d in DEPTHS:
            row += [cell(end[(end.arm == arm) & (end.depth == d)].CUE, 2),
                    cell(100 * acc[(acc.arm == arm) & (acc.depth == d)].val_acc, 1)]
        for epoch in (0, LAST):
            s, bad = slopes(credit[(credit.arm == arm) & (credit.epoch == epoch)], "CUE")
            m, h = interval(s)
            row.append("undefined" if bad else f"${m:.3f}${{\\scriptsize$\\pm${h:.3f}}}")
        out.append(f"{arm}: " + " & ".join(row))
    for schedule, stage in (("uniform", "g2"), ("increasing", "g4"), ("decreasing", "g4"), ("Adam", "g4_adam")):
        c, t = probe0(read(root, stage, "credit")), read(root, stage, "training")
        row = []
        for d in (16, 64):
            pick = [f[(f.arm == "coll") & (f.epoch == LAST) & (f.depth == d)] for f in (c, t)]
            if stage == "g4":
                pick = [f[f.block_lr_schedule == schedule] for f in pick]
            row += [f"{pick[0].CUE.mean():.3f}", f"${pick[0].V_over_O.mean():.2f}$",
                    f"{100 * pick[1].val_acc.mean():.1f}"]
        out.append(f"{schedule}: " + " & ".join(row))
    for name, stages, depths in (("fashion", ["g6_fashion"], (4, 64)), ("cifar100", ["g6_cifar100"], (4, 64)),
                                 ("cnn", ["g5_L4", "g5_L8"], (4, 8))):
        c = pd.concat([probe0(read(root, s, "credit")) for s in stages])
        t = pd.concat([read(root, s, "training") for s in stages])
        c, t = c[c.epoch == c.epoch.max()], t[t.epoch == t.epoch.max()]
        for d in depths:
            g = c[(c.arm == "rank") & (c.depth == d)]
            values = [f"{c[(c.arm == a) & (c.depth == d)].CUE.mean():.2f}" for a in ("rank", "coll")]
            values += [f"{(g.D / (g.D - g.X)).mean():.2f}", f"{(g.O / g.O_direct).mean():.2f}"]
            values += [f"{100 * t[(t.arm == a) & (t.depth == d)].val_acc.mean():.1f}" for a in ("rank", "coll")]
            out.append(f"{name} L={d}: " + " & ".join(values))
    r = ratios(rules)
    out.append("ratios " + str(r.groupby("depth")[["D", "O"]].agg(lambda v: "%.3f+-%.3f" % interval(v)).to_dict()))
    (OUT / "tables.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    root = ap.parse_args().root
    credit, train, rules, layer = (read(root, "g2", t) for t in ("credit", "training", "rules", "layer"))
    credit, layer = probe0(credit), probe0(layer)
    rules = rules[rules.epoch == LAST]
    credit_figure(credit[credit.epoch == LAST], rules)
    blocks_figure(layer, credit)
    step_figure(step_table(root))
    tables(root, credit, train, rules)


if __name__ == "__main__":
    main()
