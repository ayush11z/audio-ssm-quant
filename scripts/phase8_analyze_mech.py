#!/usr/bin/env python
"""Phase 8 step 5 analysis (pre-registered in DECISIONS.md 2026-12-25 step 5).

Inputs: results/phase8_mech_*.jsonl[.gz] (this step) and
        results/phase8_confirm_*.jsonl.gz (step 4: AuM fp/w8a16/only_out_proj, AST).
Output: results/phase8_mech_summary.json

Same statistics as step 4: per source clip average its items, 95%
percentile CI from 10,000 paired bootstrap resamples of the 700 clips.
"""
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
B = 10000
LENGTHS = ["native", "2", "3", "5"]


def load(name):
    p = R / f"{name}.jsonl"
    f = open(p) if p.exists() else gzip.open(str(p) + ".gz", "rt")
    return [json.loads(l) for l in f]


def acc_by_clip(rs):
    d = defaultdict(lambda: defaultdict(list))
    for r in rs:
        d[str(r["length_sec"])][r["source_clip"]].append(int(r["correct"]))
    return {L: {c: np.mean(v) for c, v in cs.items()} for L, cs in d.items()}


def key(r):
    return (r["source_clip"], str(r["length_sec"]), r["padding"], r["position"])


def main():
    rng = np.random.default_rng(0)
    raw = {
        ("aum", "fp"): load("phase8_confirm_aum_fp"),
        ("aum", "w8a16"): load("phase8_confirm_aum_w8a16"),
        ("aum", "only_out_s0"): load("phase8_confirm_aum_only_out_proj"),
        ("ast", "fp"): load("phase8_confirm_ast_fp"),
        ("ast", "pt"): sum((load(f"phase8_confirm_ast_pt_s{s}") for s in (0, 1, 2)), []),
        ("ast", "pt_s0"): load("phase8_confirm_ast_pt_s0"),
        ("aum", "pt"): sum((load(f"phase8_confirm_aum_pt_s{s}") for s in (0, 1, 2)), []),
        ("aum", "pt_s0"): load("phase8_confirm_aum_pt_s0"),
    }
    mech = {s: load(f"phase8_mech_aum_mech_s{s}") for s in (0, 1, 2)}
    raw[("aum", "mech_s0")] = mech[0]
    raw[("aum", "lenmatched")] = load("phase8_mech_aum_mech_lenmatched")
    for p in ("p999", "p9999"):
        raw[("aum", f"only_out_{p}")] = load(f"phase8_mech_aum_mech_{p}")
        raw[("aum", f"fix_{p}out_s0")] = load(f"phase8_mech_aum_fix_{p}out_s0")
    raw[("aum", "fix_dynout")] = sum((load(f"phase8_mech_aum_fix_dynout_s{s}") for s in (0, 1, 2)), [])
    A = {k: acc_by_clip(v) for k, v in raw.items()}
    clips = sorted(A[("aum", "fp")]["native"])
    assert len(clips) == 700
    for k, d in A.items():
        for L in LENGTHS:
            assert sorted(d[L]) == clips, (k, L)
    idx = rng.integers(0, len(clips), size=(B, len(clips)))

    def vec(m, c, L):
        return np.array([A[(m, c)][L][x] for x in clips])

    def est(x):
        bs = x[idx].mean(1)
        return {"est": round(float(x.mean()), 4),
                "ci": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}

    def fmt(e):
        return f"{e['est']:+.3f} [{e['ci'][0]:+.3f},{e['ci'][1]:+.3f}]"

    out = {"accuracy": {}, "repro_only_out_s0": {}, "static_fixes": {}, "recipes": {}, "layers": {}}
    print("== AuM accuracy ==")
    for (m, c), d in sorted(A.items()):
        out["accuracy"][f"{m}|{c}"] = {L: round(float(np.mean(list(d[L].values()))), 4) for L in LENGTHS}
        print(f" {m} {c:16} " + "  ".join(f"{L}:{out['accuracy'][f'{m}|{c}'][L]:.3f}" for L in LENGTHS))

    # Reproducibility: step 5's only_out_proj seed 0 vs step 4's (same config, new container).
    print("\n== reproducibility: only_out_proj seed 0, step 5 minus step 4 accuracy ==")
    for L in LENGTHS:
        out["repro_only_out_s0"][L] = est(vec("aum", "mech_s0", L) - vec("aum", "only_out_s0", L))
        print(f" {L:>6}: {fmt(out['repro_only_out_s0'][L])}")

    print("\n== (b) static fixes, out_proj only quantized: AuM drop vs W8A16, and gain vs max-calibrated (step 4) ==")
    for c in ("only_out_s0", "lenmatched", "only_out_p999", "only_out_p9999"):
        out["static_fixes"][c] = {}
        for L in LENGTHS:
            d = {"drop": est(vec("aum", "w8a16", L) - vec("aum", c, L))}
            if c != "only_out_s0":
                d["gain_vs_max_cal"] = est(vec("aum", c, L) - vec("aum", "only_out_s0", L))
            out["static_fixes"][c][L] = d
        print(f" {c:15} drop " + "  ".join(f"{L}:{fmt(out['static_fixes'][c][L]['drop'])}" for L in LENGTHS))
        if c != "only_out_s0":
            print(f" {'':15} gain " + "  ".join(
                f"{L}:{fmt(out['static_fixes'][c][L]['gain_vs_max_cal'])}" for L in LENGTHS))

    print("\n== (c) deployable recipes, all activations quantized: excess drop (AuM - AST) vs FP ==")
    for c, ast_ref, aum_ref in (("pt", "pt", None), ("fix_dynout", "pt", "pt"),
                                ("pt_s0", "pt_s0", None), ("fix_p999out_s0", "pt_s0", "pt_s0"),
                                ("fix_p9999out_s0", "pt_s0", "pt_s0")):
        out["recipes"][c] = {}
        for L in LENGTHS:
            ex = (vec("aum", "fp", L) - vec("aum", c, L)) - (vec("ast", "fp", L) - vec("ast", ast_ref, L))
            d = {"excess": est(ex), "aum_drop": est(vec("aum", "fp", L) - vec("aum", c, L))}
            if aum_ref:
                d["aum_gain_vs_static"] = est(vec("aum", c, L) - vec("aum", aum_ref, L))
            out["recipes"][c][L] = d
        print(f" {c:16} excess " + "  ".join(f"{L}:{fmt(out['recipes'][c][L]['excess'])}" for L in LENGTHS))
        if aum_ref:
            print(f" {'':16} gain   " + "  ".join(
                f"{L}:{fmt(out['recipes'][c][L]['aum_gain_vs_static'])}" for L in LENGTHS))

    # (a) layer stats at out_proj
    print("\n== (a) out_proj per-layer range/error (only_out_proj static, max calibration) ==")
    fp_ok = {key(r): r["correct"] for r in raw[("aum", "fp")]}
    for s in (0, 1, 2):
        rs = mech[s]
        nblk = len(rs[0]["layers"]["out_proj"])
        o = {}
        for L in LENGTHS:
            g = [r for r in rs if str(r["length_sec"]) == L]
            ratio = np.array([[r["layers"]["out_proj"][str(b)][0] for b in range(nblk)] for r in g])
            es = np.array([[r["layers"]["out_proj"][str(b)][1] for b in range(nblk)] for r in g])
            ed = np.array([[r["layers"]["out_proj"][str(b)][2] for b in range(nblk)] for r in g])
            # among FP-correct items: does excess static error predict a flip?
            gap = (es - ed).mean(1)
            ok = np.array([fp_ok[key(r)] for r in g], bool)
            flip = np.array([not r["correct"] for r in g])
            m_ok = ok
            fl, nf = gap[m_ok & flip], gap[m_ok & ~flip]
            auc = None
            if len(fl) and len(nf):
                # P(gap of a flipped item > gap of a non-flipped one)
                allv = np.concatenate([fl, nf])
                ranks = allv.argsort().argsort() + 1
                auc = float((ranks[: len(fl)].sum() - len(fl) * (len(fl) + 1) / 2) / (len(fl) * len(nf)))
            o[L] = {
                "median_ratio": round(float(np.median(ratio)), 4),
                "median_ratio_by_block": [round(float(x), 3) for x in np.median(ratio, 0)],
                "mean_err_static": round(float(es.mean()), 5),
                "mean_err_dynamic": round(float(ed.mean()), 5),
                "err_ratio": round(float(es.mean() / ed.mean()), 3),
                "err_ratio_by_block": [round(float(x), 2) for x in es.mean(0) / ed.mean(0)],
                "n_fp_correct": int(m_ok.sum()), "n_flipped": int((m_ok & flip).sum()),
                "gap_flipped": round(float(fl.mean()), 5) if len(fl) else None,
                "gap_not_flipped": round(float(nf.mean()), 5) if len(nf) else None,
                "auc_gap_predicts_flip": None if auc is None else round(auc, 3),
            }
        out["layers"][s] = o
        print(f" seed {s}:")
        for L in LENGTHS:
            x = o[L]
            print(f"  {L:>6}: median ratio {x['median_ratio']:.3f}  err static {x['mean_err_static']:.4f} "
                  f"dynamic {x['mean_err_dynamic']:.4f} (x{x['err_ratio']:.2f})  flips {x['n_flipped']}/"
                  f"{x['n_fp_correct']}  AUC(gap->flip) {x['auc_gap_predicts_flip']}")
        print("   median ratio by block, native vs 3s:")
        print("    nat " + " ".join(f"{v:.2f}" for v in o["native"]["median_ratio_by_block"]))
        print("    3s  " + " ".join(f"{v:.2f}" for v in o["3"]["median_ratio_by_block"]))
        print("   err ratio by block, native vs 3s:")
        print("    nat " + " ".join(f"{v:.1f}" for v in o["native"]["err_ratio_by_block"]))
        print("    3s  " + " ".join(f"{v:.1f}" for v in o["3"]["err_ratio_by_block"]))

    json.dump(out, open(R / "phase8_mech_summary.json", "w"), indent=1)
    print(f"\nwrote {R / 'phase8_mech_summary.json'}")


if __name__ == "__main__":
    main()
