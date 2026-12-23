"""Section 6 figures at print size. fig_theory is final; ph_* are empty placeholders.

Usage (package root): python docs/experiment_design/make_paper_figs.py
"""
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent / "paper_figs"
BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#8a8a8a"
plt.rcParams.update({
    "font.size": 7.5, "font.family": "serif", "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "stix", "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42,
})
DEPTHS = [4, 8, 16, 32, 64]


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
    fig, ax = plt.subplots(1, 4, figsize=(7.0, 1.55), width_ratios=[1, 1, 1, 1.9])
    L = 32
    cases = [("(a) Aligned", np.tile([1.0, 0.0], (L, 1))), ("(b) Weakly aligned", arc(L)),
             ("(c) Conflicting", circle(L))]
    for a, (name, u) in zip(ax, cases):
        x = np.vstack([suffix(u), [0, 0]])
        good = (suffix(u) * u).sum(1) >= -1e-9
        for j in range(L):
            a.plot(x[j:j + 2, 0], x[j:j + 2, 1], color=BLUE if good[j] else ORANGE,
                   lw=1.8, ls="-" if good[j] else (0, (2, 0.8)))
        a.plot(0, 0, "o", color=INK, ms=3.5)
        a.set_title(f"{name}\n$\\mathrm{{CUE}}={cue(u):.2f}$")
        a.set_aspect("equal", "datalim"), a.margins(0.12), a.set_xticks([]), a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    ax[0].plot([], [], color=BLUE, lw=1.8, label="block helps")
    ax[0].plot([], [], color=ORANGE, lw=1.8, ls=(0, (2, 0.8)), label="block opposes")
    ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, -0.08), handlelength=1.6)
    a, Ls = ax[3], np.array([4, 8, 16, 32, 64, 128, 256])
    a.loglog(Ls, np.ones(len(Ls)), "-s", color=INK, ms=3, lw=1.3)
    a.loglog(Ls, [cue(arc(l)) for l in Ls], "-o", color=BLUE, ms=3, lw=1.3)
    a.loglog(Ls, [cue(circle(l)) for l in Ls], "-^", color=ORANGE, ms=3, lw=1.3)
    a.loglog(Ls, 1 / (2 * np.sqrt(Ls)), "--", color=GREY, lw=0.9)
    a.loglog(Ls, np.sqrt(2 * Ls / (Ls + 1)) / (2 * Ls), ":", color=GREY, lw=1.1)
    a.set_xlim(3.5, 1700), a.minorticks_off()
    a.set_xticks([4, 16, 64, 256], ["4", "16", "64", "256"])
    a.set_yticks([1, 0.1, 0.01], ["1", "0.1", "0.01"])
    a.set_xlabel("depth $L$", labelpad=1), a.set_ylabel("CUE"), a.set_title("(d) Utilization by depth")
    for y, s in [(1, "aligned"), (cue(arc(256)), "weakly aligned"), (0.029, "Theorem 2"),
                 (cue(circle(256)), "conflicting"), (0.0026, "Theorem 1")]:
        a.text(300, y, s, va="center", fontsize=6.5, color=INK)
    fig.tight_layout(pad=0.2, w_pad=0.8)
    fig.savefig(OUT / "fig_theory.pdf")
    fig.savefig(OUT / "fig_theory.png", dpi=200)


def blank(name, size, panels):
    fig, ax = plt.subplots(1, len(panels), figsize=size)
    for a, (title, x, y, ticks) in zip(np.atleast_1d(ax), panels):
        a.set_title(title), a.set_xlabel(x, labelpad=1), a.set_ylabel(y, labelpad=2)
        a.set_ylim(0, 1), a.set_yticks([])
        a.set_xlim(-0.5, len(ticks) - 0.5), a.set_xticks(range(len(ticks)), ticks)
        a.text(0.5, 0.5, "placeholder", transform=a.transAxes, ha="center", va="center",
               color=GREY, style="italic")
    fig.tight_layout(pad=0.2, w_pad=0.8)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    theory()
    D = [str(d) for d in DEPTHS]
    blank("ph_credit", (7.0, 1.55), [
        ("(a) Utilization on own states", "depth $L$", "CUE", D),
        ("(b) Same ranking checkpoint", "depth $L$", "ranking / collaborative", D),
        ("(c) Terms under collaboration", "depth $L$", "share of budget", D)])
    blank("ph_blocks", (3.33, 1.4), [
        ("(a) Alignment, $L=64$", "block position $j/L$", "cosine $c_j$", ["0", "0.5", "1"]),
        ("(b) Diversity vs. use", "capacity per block", "CUE", ["low", "", "high"])])
    blank("ph_step", (3.33, 1.25), [
        (r"step $0.01\times$", "CUE", "realized ratio", ["0", "0.5", "1"]),
        (r"step $0.1\times$", "CUE", "", ["0", "0.5", "1"]),
        (r"step $1\times$", "CUE", "", ["0", "0.5", "1"])])


if __name__ == "__main__":
    main()
