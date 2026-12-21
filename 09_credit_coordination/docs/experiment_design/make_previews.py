"""Layout previews for Section 6. fig_theory is exact; fig_pilot uses the CPU digits pilot.

Usage (package root): python docs/experiment_design/make_previews.py
"""
import collections
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent
BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#8a8a8a"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif", "axes.titlesize": 8, "legend.frameon": False})


def circle(L):
    t = 2 * np.pi * np.arange(1, L + 1) / L
    return np.c_[np.cos(t), np.sin(t)]


def arc(L):
    r = math.isqrt(L)
    th = 2 * math.asin(1 / (2 * r))
    x = np.array([[r * math.cos((L - r + 1 - j) * th), r * math.sin((L - r + 1 - j) * th)]
                  if j <= L - r else [L + 1 - j, 0.0] for j in range(1, L + 2)])
    return x[:-1] - x[1:]


def suffix(u):
    return np.cumsum(u[::-1], 0)[::-1]


def cue(u):
    x = suffix(u)
    return (x * u).sum() / np.linalg.norm(x, axis=1).sum()


def theory():
    fig, ax = plt.subplots(1, 4, figsize=(7.1, 1.9), width_ratios=[1, 1, 1, 1.7])
    L = 32
    for a, (name, u) in zip(ax, [("Aligned", np.tile([1.0, 0.0], (L, 1))),
                                 ("Weakly aligned", arc(L)), ("Conflicting", circle(L))]):
        x = np.vstack([suffix(u), [0, 0]])
        good = (suffix(u) * u).sum(1) >= -1e-9
        for j in range(L):
            a.plot(x[j:j + 2, 0], x[j:j + 2, 1], color=BLUE if good[j] else ORANGE, lw=2)
        a.plot(0, 0, "o", color=INK, ms=4)
        a.set_title(f"{name}\n$\\mathrm{{CUE}}={cue(u):.2f}$")
        a.set_aspect("equal", "datalim")
        a.margins(0.15)
        a.set_xticks([]), a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    ax[0].plot([], [], color=BLUE, lw=2, label="block helps")
    ax[0].plot([], [], color=ORANGE, lw=2, label="block opposes")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.13, -0.04), ncol=2)
    a, Ls = ax[3], np.array([4, 8, 16, 32, 64, 128, 256])
    a.loglog(Ls, np.ones(len(Ls)), "-s", color=INK, ms=4)
    a.loglog(Ls, [cue(arc(l)) for l in Ls], "-o", color=BLUE, ms=4)
    a.loglog(Ls, [cue(circle(l)) for l in Ls], "-^", color=ORANGE, ms=4)
    a.loglog(Ls, 1 / (2 * np.sqrt(Ls)), "--", color=GREY, lw=1)
    a.loglog(Ls, np.sqrt(2 * Ls / (Ls + 1)) / (2 * Ls), ":", color=GREY, lw=1)
    a.set_xlim(3.5, 1500), a.minorticks_off()
    a.set_xticks([4, 16, 64, 256], ["4", "16", "64", "256"])
    a.set_yticks([1, 0.1, 0.01], ["1", "0.1", "0.01"])
    a.set_xlabel("depth $L$"), a.set_ylabel("CUE")
    for y, s in [(1, "aligned"), (cue(arc(256)), "weakly aligned"), (1 / 32, "Thm. 2 bound"),
                 (cue(circle(256)), "conflicting"), (0.00276, "Thm. 1 bound")]:
        a.text(300, y, s, va="center", fontsize=7, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig_theory.png", dpi=200, bbox_inches="tight")


def pilot():
    g = collections.defaultdict(list)
    src = OUT.parents[1] / "results/c8_direct_credit/c8_direct_credit.csv"
    for r in csv.DictReader(src.open(encoding="utf-8")):
        if r["epoch"] == "30":
            g[r["method"], int(r["depth"])].append(r)
    Ls = [2, 4, 8, 16, 32]

    def series(m, f):
        v = np.array([[f(r) for r in g[m, l]] for l in Ls])
        return v.mean(1), v.std(1, ddof=1) * 2.776 / math.sqrt(v.shape[1])

    def line(a, m, f, c, mk, label):
        y, e = series(m, f)
        a.errorbar(Ls, y, e, color=c, marker=mk, ms=4, lw=2, elinewidth=1)
        a.text(38, y[-1], label, va="center", fontsize=7, color=INK)

    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.1))
    F = lambda k: (lambda r: float(r[k]))
    line(ax[0], "ranking_ffa", F("CUE"), BLUE, "o", "ranking")
    line(ax[0], "direct_ffa", F("CUE"), ORANGE, "s", "collab.")
    ax[0].set_ylim(0, 1), ax[0].set_ylabel("CUE"), ax[0].set_title("(a) utilization, own states")
    c, d, x = (lambda r: float(r["CUE"])), (lambda r: float(r["CUE_direct"])), (lambda r: float(r["X_O"]))
    line(ax[1], "ranking_ffa", lambda r: d(r) / (c(r) - x(r)), BLUE, "o", r"budget $\Omega$")
    line(ax[1], "ranking_ffa", lambda r: c(r) / (c(r) - x(r)), AQUA, "^", r"descent $\mathcal{D}$")
    ax[1].axhline(1, color=GREY, lw=1), ax[1].set_ylim(0, 3.2)
    ax[1].set_ylabel("ranking / collaborative"), ax[1].set_title("(b) same ranking checkpoint")
    for k, col, mk, lab in [("B_O", BLUE, "o", r"$\mathcal{B}/\Omega$"), ("Q_O", AQUA, "^", r"$\mathcal{Q}/\Omega$"),
                            ("V_O", ORANGE, "s", r"$\mathcal{V}/\Omega$")]:
        line(ax[2], "direct_ffa", F(k), col, mk, lab)
    ax[2].axhline(0, color=GREY, lw=1)
    ax[2].set_title("(c) collaborative FF, terms"), ax[2].set_ylabel("share of budget")
    for a in ax:
        a.set_xscale("log", base=2), a.set_xticks(Ls, Ls), a.set_xlabel("depth $L$"), a.minorticks_off(), a.set_xlim(1.7, 75)
    fig.suptitle("PILOT DATA (digits, CPU): layout only, not a paper result", fontsize=8, color="#b00020")
    fig.tight_layout()
    fig.savefig(OUT / "fig_pilot.png", dpi=200, bbox_inches="tight")


theory()
pilot()
