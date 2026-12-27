#!/usr/bin/env python
"""Analyse Phase 9 (pre-registered in DECISIONS.md 2026-12-27). Writes
results/phase9_summary.json. Per arm, the two training seeds' per-clip
accuracies are averaged; paired cluster bootstrap over clips, 10,000."""
import gzip
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path(os.environ.get("P9_RESULTS", Path(__file__).resolve().parents[1] / "results"))
B = 10_000
L5 = ["native", "2", "3", "5", "10"]


def load(name):
    for ext in (".jsonl", ".jsonl.gz"):
        p = R / f"{name}{ext}"
        if p.exists():
            return [json.loads(l) for l in (gzip.open(p, "rt") if ext.endswith("gz") else open(p))]
    return []


def per_clip(rows, L, padding=None):
    d = defaultdict(list)
    for r in rows:
        if str(r["length_sec"]) == L and (padding is None or r["padding"] in (padding, None)):
            d[r["source_clip"]].append(r["correct"])
    return {c: float(np.mean(v)) for c, v in d.items()}


def arm(prefix, seeds=(0, 1)):
    """{(L, padding): {clip: acc averaged over seeds}}"""
    out = {}
    runs = [load(f"phase9_ft_{prefix}_s{s}") for s in seeds]
    runs = [r for r in runs if r]
    for L in L5:
        for pad in (None, "noise", "fbankpad"):
            ds = [per_clip(r, L, pad) for r in runs]
            clips = set.intersection(*(set(d) for d in ds)) if ds else set()
            out[(L, pad)] = {c: float(np.mean([d[c] for d in ds])) for c in clips}
    return out, len(runs)


def ci(a, b, rng):
    clips = sorted(set(a) & set(b))
    x = np.array([a[c] - b[c] for c in clips])
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return {"est": round(100 * x.mean(), 2), "ci": [round(100 * np.quantile(m, .025), 2),
                                                    round(100 * np.quantile(m, .975), 2)], "n": len(x)}


def acc(d):
    return round(100 * float(np.mean(list(d.values()))), 2) if d else None


def main():
    rng = np.random.default_rng(0)
    mixed, nm = arm("mixed")
    native, nn_ = arm("native")
    released = defaultdict(dict)
    rel_rows = load("phase8_pos_resample")
    rel_rows = [r for r in rel_rows if r.get("variant") == "resample"]
    out = {"n_seeds": {"mixed": nm, "native": nn_}, "accuracy": {}}
    for name, a in (("mixed", mixed), ("native_arm", native)):
        out["accuracy"][name] = {f"{L}|{p or 'pooled'}": acc(a[(L, p)]) for L in L5 for p in (None, "noise", "fbankpad")}
    out["accuracy"]["released"] = {f"{L}|{p or 'pooled'}": acc(per_clip(rel_rows, L, p))
                                   for L in L5 for p in (None, "noise", "fbankpad")}
    # per seed, for spread
    for k in ("mixed", "native"):
        for s in (0, 1):
            rows = load(f"phase9_ft_{k}_s{s}")
            if rows:
                out["accuracy"][f"{k}_s{s}"] = {f"{L}|{p or 'pooled'}": acc(per_clip(rows, L, p))
                                                for L in L5 for p in (None, "noise", "fbankpad")}
    if mixed[("native", None)] and native[("native", None)]:
        h = {}
        h["H9-1_mixed_minus_native_10s_fbankpad"] = ci(mixed[("10", "fbankpad")], native[("10", "fbankpad")], rng)
        h["H9-1_pass"] = h["H9-1_mixed_minus_native_10s_fbankpad"]["ci"][0] > 20
        h["H9-2_mixed_minus_native_3s_noise"] = ci(mixed[("3", "noise")], native[("3", "noise")], rng)
        h["H9-2_pass"] = h["H9-2_mixed_minus_native_3s_noise"]["ci"][0] > 10
        h["H9-3_mixed_minus_native_at_native"] = ci(mixed[("native", None)], native[("native", None)], rng)
        h["H9-3_pass"] = h["H9-3_mixed_minus_native_at_native"]["est"] >= -1.0
        h["H9-4_mixed_native_minus_5s_fbankpad"] = ci(mixed[("native", None)], mixed[("5", "fbankpad")], rng)
        h["H9-4_pass"] = h["H9-4_mixed_native_minus_5s_fbankpad"]["est"] <= 5
        h["H9-5_mixed_native_minus_10s_fbankpad"] = ci(mixed[("native", None)], mixed[("10", "fbankpad")], rng)
        h["H9-5_pass"] = h["H9-5_mixed_native_minus_10s_fbankpad"]["est"] <= 10
        rel = {L: per_clip(rel_rows, L) for L in L5}
        h["descr_native_arm_minus_released_pooled"] = {L: ci(native[(L, None)], rel[L], rng) for L in L5}
        h["descr_mixed_minus_released_noise"] = {L: ci(mixed[(L, "noise")], per_clip(rel_rows, L, "noise"), rng)
                                                 for L in L5}
        out["hypotheses"] = h
    # tie-backs
    tb = {}
    for k in ("mixed_s0", "native_s0"):
        rows = load(f"phase9_ft_drop_{k}_L5")
        if rows:
            w = np.array([r["true_word"] for r in rows])
            nat = np.mean(np.array([r["pred_native"] for r in rows]) == w)
            lon = np.mean(np.array([r["pred_long"] for r in rows]) == w)
            tb[f"drop_{k}"] = {"acc_native": round(100 * nat, 2), "acc_long": round(100 * lon, 2),
                               "wiring_m1": int(sum(r["dropped"]["drop@-1"] == r["pred_native"] for r in rows)),
                               "acc_drop": {l: round(100 * float(np.mean(np.array([r["dropped"][f"drop@{l}"] for r in rows]) == w)), 2)
                                            for l in range(-1, 24)}}
        q = load(f"phase9_ft_quant_{k}")
        if q:
            ast_fp = per_clip(load("phase8_confirm_ast_fp"), "3")
            ast_pt = per_clip(load("phase8_confirm_ast_pt_s0"), "3")
            fp = per_clip([r for r in q if r["condition"] == "fp"], "3")
            pt = per_clip([r for r in q if r["condition"] == "w8a8_per_tensor"], "3")
            ex = {c: (fp[c] - pt[c]) - (ast_fp[c] - ast_pt[c]) for c in fp}
            zero = {c: 0.0 for c in ex}
            tb[f"quant_{k}"] = {"excess_3s": ci(ex, zero, rng), "fp_3s": acc(fp), "pt_3s": acc(pt),
                                "acc": {L: {cnd: acc(per_clip([r for r in q if r["condition"] == cnd], L))
                                            for cnd in ("fp", "w8a8_per_tensor")} for L in ("native", "2", "3", "5")}}
    if "drop_mixed_s0" in tb:
        d = tb["drop_mixed_s0"]
        tb["H9-6_pass"] = d["acc_native"] - d["acc_long"] <= 3
    if "quant_mixed_s0" in tb and "quant_native_s0" in tb:
        tb["H9-7_pass"] = tb["quant_native_s0"]["excess_3s"]["est"] - tb["quant_mixed_s0"]["excess_3s"]["est"] >= 2
    out["tiebacks"] = tb
    json.dump(out, open(R / "phase9_summary.json", "w"), indent=1,
              default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print("wrote", R / "phase9_summary.json")


if __name__ == "__main__":
    main()
