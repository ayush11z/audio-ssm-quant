#!/usr/bin/env python
"""Paper figures for Phase 8, read only from committed summary JSONs.

  paper/figures/fig_length_cliff.pdf  AuM/AST full-precision accuracy vs length
  paper/figures/fig_quant_excess.pdf  AuM-minus-AST excess drop under 8-bit
                                      per-tensor activations vs length

    python scripts/phase8_make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
OUT = ROOT / "paper" / "figures"
# Default validated categorical slots 1-4 (dataviz reference palette, light surface).
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_length():
    pos = json.load(open(R / "phase8_posembed_summary.json"))["accuracy"]
    conf = json.load(open(R / "phase8_confirm_summary.json"))["accuracy"]
    L = ["native", "2", "3", "5", "10"]
    x = [1, 2, 3, 5, 10]
    fig, ax = plt.subplots(figsize=(3.35, 2.25))
    style(ax)
    series = [
        ("AuM, 1.28s windows", [pos["chunk_max"][l] for l in L], x, C3, "o", "-"),
        ("AST", [conf["ast|fp"][l] for l in L[:4]], x[:4], C2, "s", "-"),
        ("AuM (as released)", [pos["resample"][l] for l in L], x, C1, "o", "-"),
        ("AuM, native pos. emb.", [pos["oracle_tile"][l] for l in L], x, C4, "D", "--"),
    ]
    for name, y, xx, c, m, ls in series:
        ax.plot(xx, y, color=c, marker=m, markersize=4, linewidth=1.6, linestyle=ls, label=name,
                markeredgecolor="white", markeredgewidth=0.6)
    ax.axhline(1 / 35, color=TEXT2, linewidth=0.8, linestyle=":")
    ax.text(10, 1 / 35 + 0.02, "chance", color=TEXT2, ha="right", va="bottom", fontsize=7)
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["~1\n(native)", "2", "3", "5", "10"])
    ax.minorticks_off()
    ax.set_xlabel("input length (s)")
    ax.set_ylabel("top-1 accuracy (full precision)")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(0.0, 0.18))
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_length_cliff.pdf")
    fig.savefig(OUT / "fig_length_cliff.png", dpi=200)


def fig_quant():
    conf = json.load(open(R / "phase8_confirm_summary.json"))
    mech = json.load(open(R / "phase8_mech_summary.json"))
    L = ["native", "2", "3", "5"]
    x = [1, 2, 3, 5]
    fig, ax = plt.subplots(figsize=(3.35, 2.1))
    style(ax)
    series = [
        ("static per-tensor (3 calib. sets)", conf["primary"], "excess", C1, "o"),
        ("per-input scale everywhere", conf["dynamic"], "excess_vs_w8a16", C2, "s"),
        ("static, per-input scale at out_proj only", mech["recipes"]["fix_dynout"], "excess", C3, "D"),
    ]
    for i, (name, d, k, c, m) in enumerate(series):
        y = [d[l][k]["est"] * 100 for l in L]
        lo = [(d[l][k]["est"] - d[l][k]["ci"][0]) * 100 for l in L]
        hi = [(d[l][k]["ci"][1] - d[l][k]["est"]) * 100 for l in L]
        xx = [v * (1 + 0.03 * (i - 1)) for v in x]
        ax.errorbar(xx, y, yerr=[lo, hi], color=c, marker=m, markersize=4, linewidth=1.6, capsize=2,
                    elinewidth=0.8, label=name, markeredgecolor="white", markeredgewidth=0.6)
    ax.axhline(0, color=TEXT2, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["~1\n(native)", "2", "3", "5"])
    ax.minorticks_off()
    ax.set_xlabel("input length (s)")
    ax.set_ylabel("extra AuM drop vs AST (pp)")
    ax.set_ylim(-2.5, 9.5)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_quant_excess.pdf")
    fig.savefig(OUT / "fig_quant_excess.png", dpi=200)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_length()
    fig_quant()
    print("wrote", OUT)
