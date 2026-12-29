#!/usr/bin/env python
"""Paper figures for Phase 8, read only from committed summary JSONs.

  paper/figures/fig_length_cliff.pdf  AuM/AST full-precision accuracy vs length
  paper/figures/fig_quant_excess.pdf  AuM-minus-AST excess drop under 8-bit
                                      per-tensor activations vs length
  paper/figures/fig_localize.pdf      step 7/8: where the extra tokens do their damage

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
C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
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
    s7 = json.load(open(R / "phase8_step7_summary.json"))["other_checkpoints"]
    ast10 = json.load(open(R / "phase8_step8_summary.json"))["fp_10s_700"]["ast"]["10"] / 100
    L = ["native", "2", "3", "5", "10"]
    x = [1, 2, 3, 5, 10]
    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    style(ax)
    o = lambda ck: [s7[ck]["acc"]["resample"][l] / 100 for l in L]
    series = [
        ("AuM-B (AS), 1.28 s windows", [pos["chunk_max"][l] for l in L], x, C3, "o", "--"),
        ("AST", [conf["ast|fp"][l] for l in L[:4]] + [ast10], x, C2, "s", "-"),
        ("AuM-B (AS), paper checkpoint", [pos["resample"][l] for l in L], x, C1, "o", "-"),
        ("AuM-B (scratch)", o("base-scratch_spc_v2"), x, C4, "D", "-"),
        ("AuM-S (ImageNet init.)", o("small-imgnet_spc_v2"), x, C5, "^", "-"),
    ]
    for name, y, xx, c, m, ls in series:
        ax.plot(xx, y, color=c, marker=m, markersize=4, linewidth=1.6, linestyle=ls, label=name,
                markeredgecolor="white", markeredgewidth=0.6)
    ax.axhline(1 / 35, color=TEXT2, linewidth=0.8, linestyle=":")
    ax.text(1.05, 1 / 35 + 0.015, "chance", color=TEXT2, ha="left", va="bottom", fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["~1\n(native)", "2", "3", "5", "10"])
    ax.minorticks_off()
    ax.set_xlabel("input length (s)")
    ax.set_ylabel("top-1 accuracy (full precision)")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=6, loc="lower left", bbox_to_anchor=(0.0, 0.12))
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_length_cliff.pdf")
    fig.savefig(OUT / "fig_length_cliff.png", dpi=200)


def fig_quant():
    conf = json.load(open(R / "phase8_confirm_summary.json"))
    mech = json.load(open(R / "phase8_mech_summary.json"))
    L = ["native", "2", "3", "5"]
    x = [1, 2, 3, 5]
    fig, ax = plt.subplots(figsize=(3.35, 2.3))
    style(ax)
    q8 = json.load(open(R / "phase8_step8_summary.json"))["quant_scratch"]
    # step 8 values are already in pp; rescale to fractions like the step 4/5 summaries
    scr = {l: {"excess": {"est": q8[l]["excess_static"]["est"] / 100,
                          "ci": [c / 100 for c in q8[l]["excess_static"]["ci"]]}} for l in L}
    series = [
        ("static per-tensor, paper ckpt. (3 calib. sets)", conf["primary"], "excess", C1, "o"),
        ("per-input scale everywhere", conf["dynamic"], "excess_vs_w8a16", C2, "s"),
        ("static, per-input scale at out_proj only", mech["recipes"]["fix_dynout"], "excess", C3, "D"),
        ("static per-tensor, AuM-B (scratch)", scr, "excess", C4, "^"),
    ]
    for i, (name, d, k, c, m) in enumerate(series):
        y = [d[l][k]["est"] * 100 for l in L]
        lo = [(d[l][k]["est"] - d[l][k]["ci"][0]) * 100 for l in L]
        hi = [(d[l][k]["ci"][1] - d[l][k]["est"]) * 100 for l in L]
        xx = [v * (1 + 0.03 * (i - 1.5)) for v in x]
        ax.errorbar(xx, y, yerr=[lo, hi], color=c, marker=m, markersize=4, linewidth=1.6, capsize=2,
                    elinewidth=0.8, label=name, markeredgecolor="white", markeredgewidth=0.6)
    ax.axhline(0, color=TEXT2, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["~1\n(native)", "2", "3", "5"])
    ax.minorticks_off()
    ax.set_xlabel("input length (s)")
    ax.set_ylabel("extra AuM drop vs AST (pp)")
    ax.set_ylim(-2.5, 12)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_quant_excess.pdf")
    fig.savefig(OUT / "fig_quant_excess.png", dpi=200)


def fig_localize():
    s8 = json.load(open(R / "phase8_step8_summary.json"))
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 2.3), sharey=True)
    for ax, (title, drop, patch, band, c) in zip(axes, [
        ("AuM-B (AS), paper ckpt.", s8["drop_base"]["L5"], s8["base_step7_10k"]["L5"], (16.5, 20.5), C1),
        ("AuM-B (scratch)", s8["scratch"]["L5"], s8["scratch"]["L5"], (2.5, 7.5), C4),
    ]):
        style(ax)
        ax.axvspan(*band, color=GRID, linewidth=0)
        dr = drop["drop"]["recovery"]
        ls = sorted(int(k) for k in dr)
        ax.plot(ls, [dr[str(l)] for l in ls], color=c, marker="o", markersize=2.5, linewidth=1.4,
                label="padding deleted after block", markeredgecolor="white", markeredgewidth=0.4)
        pr = patch["cls"]["recovery"]
        lp = sorted(int(k) for k in pr)
        ax.plot(lp, [pr[str(l)] for l in lp], color=TEXT, marker="s", markersize=2.5, linewidth=1.0,
                linestyle="--", label="class token restored after block", markeredgecolor="white",
                markeredgewidth=0.4)
        ax.set_title(title, fontsize=7, color=TEXT)
        ax.set_xticks([0, 8, 16, 23])
        ax.set_xlabel("block")
        ax.set_ylim(-0.1, 1.1)
    axes[0].set_ylabel("loss avoided (fraction)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=TEXT2, marker="o", markersize=2.5, linewidth=1.4),
         Line2D([], [], color=TEXT, marker="s", markersize=2.5, linewidth=1.0, linestyle="--")]
    fig.legend(h, ["padding deleted after block", "class token restored after block"],
               frameon=False, fontsize=5.6, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(pad=0.5, w_pad=0.6, rect=(0.02, 0.08, 1, 1))
    fig.savefig(OUT / "fig_localize.pdf")
    fig.savefig(OUT / "fig_localize.png", dpi=200)


def fig_fix():
    acc = json.load(open(R / "phase10_summary.json"))["accuracy"]
    L = ["native", "2", "3", "5", "10"]
    x = [1, 2, 3, 5, 10]
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 2.25), sharey=True)
    arms = [("released", "as released", C1, "o", "-"),
            ("native_arm", "fine-tuned, native length", C4, "D", "--"),
            ("mixed", "fine-tuned, mixed length", C3, "s", "-"),
            ("mixednoise", "fine-tuned, mixed length + noise", C2, "^", "-")]
    for ax, (cell, title) in zip(axes, [("fbankpad", "zero padding"), ("noise_held", "noise, held-out tracks")]):
        style(ax)
        for k, name, c, m, ls in arms:
            ax.plot(x, [acc[k][cell][l] / 100 for l in L], color=c, marker=m, markersize=3.5, linewidth=1.4,
                    linestyle=ls, label=name, markeredgecolor="white", markeredgewidth=0.5)
        ax.axvspan(5.5, 11, color=GRID, linewidth=0)
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(["~1", "2", "3", "5", "10"])
        ax.minorticks_off()
        ax.set_xlabel("input length (s)")
        ax.set_title(title, fontsize=7, color=TEXT)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("top-1 accuracy")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=5.6, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(pad=0.5, w_pad=0.6, rect=(0.02, 0.13, 1, 1))
    fig.savefig(OUT / "fig_fix.pdf")
    fig.savefig(OUT / "fig_fix.png", dpi=200)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_length()
    fig_quant()
    fig_localize()
    fig_fix()
    print("wrote", OUT)
