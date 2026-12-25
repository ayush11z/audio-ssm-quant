#!/usr/bin/env python
"""Phase 8 step 4 analysis: pre-registered confirmation on 700 fresh clips
(DECISIONS.md 2026-12-25 -- the tests below are fixed there, before the run).

Inputs: results/phase8_confirm_<job>.jsonl (scripts/modal_phase8_app.py::confirm)
Output: results/phase8_confirm_summary.json

All statistics: per source clip, average the clip's items (3 positions x 2
paddings at each length; x 3 calibration seeds for the pooled static
condition); 95% percentile CI from 10,000 bootstrap resamples of the 700
source clips (paired: the same resample for every quantity in a contrast).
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
SLOTS = ("in_proj", "x_proj", "dt_proj", "out_proj", "head")
PT = "w8a8_per_tensor"


def load(job):
    p = R / f"phase8_confirm_{job}.jsonl"
    f = open(p) if p.exists() else gzip.open(str(p) + ".gz", "rt")  # committed gzipped (159 MB raw)
    return [json.loads(l) for l in f]


def acc_by_clip(rs):
    """{length: {clip: mean correct}}"""
    d = defaultdict(lambda: defaultdict(list))
    for r in rs:
        d[str(r["length_sec"])][r["source_clip"]].append(int(r["correct"]))
    return {L: {c: np.mean(v) for c, v in cs.items()} for L, cs in d.items()}


def main():
    rng = np.random.default_rng(0)
    A = {}  # (model, cond) -> {length: {clip: acc}}
    raw = {}
    for m in ("ast", "aum"):
        for c in ("fp", "w8a16", "dyn"):
            raw[(m, c)] = load(f"{m}_{c}")
        raw[(m, "pt")] = sum((load(f"{m}_pt_s{s}") for s in (0, 1, 2)), [])
        for s in (0, 1, 2):
            raw[(m, f"pt_s{s}")] = [r for r in raw[(m, "pt")] if r["calib_seed"] == s]
    for sl in SLOTS:
        raw[("aum", f"only_{sl}")] = load(f"aum_only_{sl}")
        raw[("aum", f"without_{sl}")] = load(f"aum_without_{sl}")
    for k, rs in raw.items():
        A[k] = acc_by_clip(rs)

    clips = sorted(A[("aum", "fp")]["native"])
    assert len(clips) == 700, len(clips)
    for k, d in A.items():
        for L in LENGTHS:
            assert sorted(d[L]) == clips, (k, L)
    idx = rng.integers(0, len(clips), size=(B, len(clips)))

    def vec(model, cond, L):
        return np.array([A[(model, cond)][L][c] for c in clips])

    def est(x):
        bs = x[idx].mean(1)
        return {"est": round(float(x.mean()), 4),
                "ci": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}

    def drop(model, ref, cond, L):
        return vec(model, ref, L) - vec(model, cond, L)

    def fmt(e):
        return f"{e['est']:+.3f} [{e['ci'][0]:+.3f},{e['ci'][1]:+.3f}]"

    out = {"n_clips": len(clips), "accuracy": {}, "primary": {}, "per_seed": {}, "vs_w8a16": {},
           "dynamic": {}, "slots": {}, "flip_rate": {}, "clipping_by_slot": {}}

    print("== accuracy (mean over clips) ==")
    for (m, c), d in sorted(A.items()):
        out["accuracy"][f"{m}|{c}"] = {L: round(float(np.mean(list(d[L].values()))), 4) for L in LENGTHS}
        print(f" {m:3} {c:18} " + "  ".join(f"{L}:{out['accuracy'][f'{m}|{c}'][L]:.3f}" for L in LENGTHS))

    # PRIMARY (pre-registered): excess drop vs FP, static per-tensor pooled over seeds.
    print("\n== PRIMARY: excess drop (AuM FP-PT) - (AST FP-PT), 3 seeds pooled ==")
    for L in LENGTHS:
        ex = drop("aum", "fp", "pt", L) - drop("ast", "fp", "pt", L)
        out["primary"][L] = {"excess": est(ex), "aum_drop": est(drop("aum", "fp", "pt", L)),
                             "ast_drop": est(drop("ast", "fp", "pt", L))}
        print(f" {L:>6}: excess {fmt(out['primary'][L]['excess'])}  "
              f"AuM drop {fmt(out['primary'][L]['aum_drop'])}  AST drop {fmt(out['primary'][L]['ast_drop'])}")
    rep = all(out["primary"][L]["excess"]["ci"][0] > 0 for L in ("2", "3"))
    out["replicated"] = rep
    print(f" REPLICATED (CI lower bound > 0 at both 2s and 3s): {rep}")

    for s in (0, 1, 2):
        out["per_seed"][s] = {L: est(drop("aum", "fp", f"pt_s{s}", L) - drop("ast", "fp", f"pt_s{s}", L))
                              for L in LENGTHS}
        print(f" seed {s}: " + "  ".join(f"{L}:{fmt(out['per_seed'][s][L])}" for L in LENGTHS))

    print("\n== secondary: same excess with W8A16 as the reference (isolates activation quantization) ==")
    for L in LENGTHS:
        out["vs_w8a16"][L] = est(drop("aum", "w8a16", "pt", L) - drop("ast", "w8a16", "pt", L))
        print(f" {L:>6}: {fmt(out['vs_w8a16'][L])}")

    print("\n== dynamic per-tensor (scale = each input's own abs-max) ==")
    for L in LENGTHS:
        d = {
            "excess_vs_w8a16": est(drop("aum", "w8a16", "dyn", L) - drop("ast", "w8a16", "dyn", L)),
            "aum_drop_vs_w8a16": est(drop("aum", "w8a16", "dyn", L)),
            # >0: static calibrated scale costs AuM more than its own dynamic scale
            "aum_static_minus_dynamic_drop": est(vec("aum", "dyn", L) - vec("aum", "pt", L)),
        }
        out["dynamic"][L] = d
        print(f" {L:>6}: excess {fmt(d['excess_vs_w8a16'])}  AuM drop {fmt(d['aum_drop_vs_w8a16'])}  "
              f"AuM static-dynamic {fmt(d['aum_static_minus_dynamic_drop'])}")

    print("\n== AuM per-slot (seed 0; drops vs W8A16) ==")
    for sl in SLOTS:
        out["slots"][sl] = {}
        for L in LENGTHS:
            only = drop("aum", "w8a16", f"only_{sl}", L)
            # >0: removing this slot's quantization recovers accuracy vs all-slot seed 0
            recov = vec("aum", f"without_{sl}", L) - vec("aum", "pt_s0", L)
            out["slots"][sl][L] = {"only_drop": est(only), "without_recovers": est(recov)}
        print(f" {sl:8} only-drop " + "  ".join(f"{L}:{fmt(out['slots'][sl][L]['only_drop'])}" for L in LENGTHS))
        print(f" {'':8} without-recovers " + "  ".join(
            f"{L}:{fmt(out['slots'][sl][L]['without_recovers'])}" for L in LENGTHS))

    print("\n== flip-to-wrong rate among items correct in FP (baseline-gap check) ==")
    fp_ok = {m: {(r["source_clip"], str(r["length_sec"]), r["padding"], r["position"]): r["correct"]
                 for r in raw[(m, "fp")]} for m in ("ast", "aum")}
    for m in ("ast", "aum"):
        for c in ("w8a16", "pt", "dyn"):
            g = defaultdict(lambda: [0, 0])
            for r in raw[(m, c)]:
                k = (r["source_clip"], str(r["length_sec"]), r["padding"], r["position"])
                if fp_ok[m][k]:
                    g[k[1]][0] += not r["correct"]
                    g[k[1]][1] += 1
            out["flip_rate"][f"{m}|{c}"] = {L: round(g[L][0] / max(g[L][1], 1), 4) for L in LENGTHS}
            print(f" {m:3} {c:6} " + "  ".join(f"{L}:{out['flip_rate'][f'{m}|{c}'][L]:.3f}" for L in LENGTHS))

    print("\n== AuM clipping by slot, seed 0 static (mean clipped fraction / median max ratio) ==")
    for L in LENGTHS:
        rs = [r for r in raw[("aum", "pt_s0")] if str(r["length_sec"]) == L]
        rec = {}
        for sl in SLOTS:
            v = [r["clip_by_slot"][sl] for r in rs if sl in r.get("clip_by_slot", {})]
            rec[sl] = {"frac": float(np.mean([x["frac"] for x in v])),
                       "median_max_ratio": float(np.median([x["max_ratio"] for x in v]))}
        out["clipping_by_slot"][L] = rec
        print(f" {L:>6}: " + "  ".join(f"{sl} {rec[sl]['frac']:.1e}/{rec[sl]['median_max_ratio']:.2f}" for sl in SLOTS))

    json.dump(out, open(R / "phase8_confirm_summary.json", "w"), indent=1)
    print(f"\nwrote {R / 'phase8_confirm_summary.json'}")


if __name__ == "__main__":
    main()
