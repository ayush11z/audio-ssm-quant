#!/usr/bin/env python
"""Analyse Phase 8 step 8 (pre-registered in DECISIONS.md 2026-12-27).

Reads results/phase8_s8_*.jsonl[.gz] (+ step 4 AST files and step 7 patching
files), writes results/phase8_step8_summary.json. Paired cluster bootstrap
over source clips, 10,000 resamples, seed 0.
"""
import gzip
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path(os.environ.get("S8_RESULTS", Path(__file__).resolve().parents[1] / "results"))
B = 10_000
PT = "w8a8_per_tensor"


def load(name):
    for ext in (".jsonl", ".jsonl.gz"):
        p = R / f"{name}{ext}"
        if p.exists():
            return [json.loads(l) for l in (gzip.open(p, "rt") if ext.endswith("gz") else open(p))]
    return []


def ci(x, rng):
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return {"est": round(100 * float(x.mean()), 2),
            "ci": [round(100 * float(np.quantile(m, .025)), 2), round(100 * float(np.quantile(m, .975)), 2)]}


def recovery(ok, nat, lon, rng):
    n = len(ok)
    idx = rng.integers(0, n, (B, n))
    with np.errstate(divide="ignore", invalid="ignore"):
        bs = (ok[idx].mean(1) - lon[idx].mean(1)) / (nat[idx].mean(1) - lon[idx].mean(1))
    return round(float((ok.mean() - lon.mean()) / (nat.mean() - lon.mean())), 3), \
        [round(float(np.nanquantile(bs, .025)), 3), round(float(np.nanquantile(bs, .975)), 3)]


def merged(prefix, stems):
    rs = {}
    for st in stems:
        for r in load(prefix + st):
            d = rs.setdefault(r["source_clip"], {**r, "patched": {}, "dropped": {}})
            d["patched"].update(r.get("patched", {}))
            d["dropped"].update(r.get("dropped", {}))
    return list(rs.values())


def analyse(rs, rng, kinds):
    w = np.array([r["true_word"] for r in rs])
    nat = np.array([r["pred_native"] for r in rs]) == w
    lon = np.array([r["pred_long"] for r in rs]) == w
    o = {"n_clips": len(rs), "acc_native": round(100 * nat.mean(), 2), "acc_long": round(100 * lon.mean(), 2)}
    for kind in kinds:
        src = "dropped" if kind == "drop" else "patched"
        ls = range(-1, 24) if kind == "drop" else range(24)
        acc, rec, rci = {}, {}, {}
        for l in ls:
            k = f"{kind}@{l}"
            if not rs or not all(k in r[src] for r in rs):
                continue
            ok = np.array([r[src][k] for r in rs]) == w
            acc[l] = round(100 * ok.mean(), 2)
            rec[l], rci[l] = recovery(ok.astype(float), nat.astype(float), lon.astype(float), rng)
        o[kind] = {"acc": acc, "recovery": rec, "recovery_ci": rci}
    has_drop = "drop" in kinds and bool(o["drop"]["acc"])
    if has_drop:
        o["drop_wiring_m1_equals_native"] = int(sum(r["dropped"]["drop@-1"] == r["pred_native"] for r in rs))
        for l in (12, 16, 17, 18, 19, 20):
            ok = (np.array([r["dropped"][f"drop@{l}"] for r in rs]) == w).astype(float)
            o["drop"][f"native_minus_drop{l}"] = ci(nat.astype(float) - ok, rng)
    if "both" in kinds and o["both"]["recovery"]:
        rb = o["both"]["recovery"]
        o["first_block_both_gt_0.8"] = next((l for l in sorted(rb) if rb[l] > 0.8), None)
        o["last_block_both_lt_0.2"] = max((l for l in rb if rb[l] < 0.2), default=None)
    if has_drop:
        # recovery of drop@l: 1 = drop after l still gives native accuracy (blocks <= l did no damage)
        rd = o["drop"]["recovery"]
        o["last_block_drop_gt_0.8"] = max((l for l in rd if rd[l] > 0.8 and all(rd[m] > 0.8 for m in rd if m <= l)),
                                          default=None)
    return o


def quant(rng):
    out = {}

    def by_clip(rs):
        d = defaultdict(lambda: defaultdict(list))
        for r in rs:
            d[str(r["length_sec"])][r["source_clip"]].append(int(r["correct"]))
        return {L: {c: np.mean(v) for c, v in cs.items()} for L, cs in d.items()}

    A = {}
    A["ast_fp"] = by_clip(load("phase8_confirm_ast_fp"))
    A["ast_pt"] = by_clip(sum((load(f"phase8_confirm_ast_pt_s{s}") for s in (0, 1, 2)), []))
    A["ast_pt_s0"] = by_clip(load("phase8_confirm_ast_pt_s0"))
    for k in ("fp", "w8a16", "only_out_proj", "dynout"):
        A[f"scr_{k}"] = by_clip(load(f"phase8_s8_scratch_{k}"))
    A["scr_pt"] = by_clip(sum((load(f"phase8_s8_scratch_pt_s{s}") for s in (0, 1, 2)), []))
    A["scr_pt_s0"] = by_clip(load("phase8_s8_scratch_pt_s0"))
    if not A["scr_fp"]:
        return out
    clips = sorted(A["scr_fp"]["native"])
    v = lambda k, L: np.array([A[k][L][c] for c in clips])
    out["accuracy"] = {k: {L: round(100 * float(np.mean(list(d[L].values()))), 2) for L in d} for k, d in A.items() if d}
    for L in ("native", "2", "3", "5"):
        ast_drop = v("ast_fp", L) - v("ast_pt", L)
        scr_drop = v("scr_fp", L) - v("scr_pt", L)
        o = {"excess_static": ci(scr_drop - ast_drop, rng), "scratch_drop_static": ci(scr_drop, rng),
             "ast_drop_static": ci(ast_drop, rng)}
        ast0 = v("ast_fp", L) - v("ast_pt_s0", L)
        o["excess_only_out_proj_s0"] = ci(v("scr_fp", L) - v("scr_only_out_proj", L) - ast0, rng)
        o["excess_dynout_s0"] = ci(v("scr_fp", L) - v("scr_dynout", L) - ast0, rng)
        o["excess_static_s0"] = ci(v("scr_fp", L) - v("scr_pt_s0", L) - ast0, rng)
        o["only_out_proj_share_of_static_drop_s0"] = round(
            float((v("scr_fp", L) - v("scr_only_out_proj", L)).mean() / max((v("scr_fp", L) - v("scr_pt_s0", L)).mean(), 1e-9)), 3)
        out[L] = o
    e3 = out["3"]
    out["H8c1_pass"] = e3["excess_static"]["ci"][0] > 0
    out["H8c2_pass"] = e3["only_out_proj_share_of_static_drop_s0"] >= 0.5
    out["H8c3_pass"] = e3["excess_dynout_s0"]["est"] <= 1 or e3["excess_dynout_s0"]["ci"][0] <= 0 <= e3["excess_dynout_s0"]["ci"][1]
    return out


def tenseconds():
    o = {}
    for m in ("ast", "aum"):
        rs = load(f"phase8_s8_{m}_fp10")
        d = defaultdict(list)
        for r in rs:
            d[str(r["length_sec"])].append(r["correct"])
        o[m] = {L: round(100 * float(np.mean(v)), 2) for L, v in d.items()}
    return o


def main():
    rng = np.random.default_rng(0)
    out = {"drop_base": {}, "scratch": {}, "base_step7_10k": {}}
    for L in (3, 5):
        out["drop_base"][f"L{L}"] = analyse(merged("phase8_s8_", [f"drop_base_L{L}"]), rng, ["drop"])
        out["scratch"][f"L{L}"] = analyse(
            merged("phase8_s8_", [f"drop_scratch_L{L}"] + [f"patch_scratch_L{L}_{i}" for i in range(4)]),
            rng, ["drop", "shared", "cls", "both"])
        out["base_step7_10k"][f"L{L}"] = analyse(
            merged("phase8_s7_", [f"patch_L{L}_{i}" for i in range(4)]), rng, ["shared", "cls", "both"])
    for L in (3, 5):
        d = out["drop_base"][f"L{L}"]
        if "drop_wiring_m1_equals_native" in d:
            e = d["drop"]["native_minus_drop16"]
            d["H8a1_pass"] = e["est"] <= 3
            d["H8a2_pass"] = d["drop"]["acc"][20] <= d["acc_long"] + 0.2 * (d["acc_native"] - d["acc_long"])
    out["quant_scratch"] = quant(rng)
    out["fp_10s_700"] = tenseconds()
    json.dump(out, open(R / "phase8_step8_summary.json", "w"), indent=1,
              default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print("wrote", R / "phase8_step8_summary.json")


if __name__ == "__main__":
    main()
