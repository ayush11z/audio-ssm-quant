#!/usr/bin/env python
"""Analyse Phase 8 step 7 (pre-registered in DECISIONS.md 2026-12-27).

Reads results/phase8_s7_*.jsonl[.gz], writes results/phase8_step7_summary.json.
Paired cluster bootstrap over source clips, 10,000 resamples, seed 0.
"""
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import os
R = Path(os.environ.get("S7_RESULTS", Path(__file__).resolve().parents[1] / "results"))
B, rng = 10_000, np.random.default_rng(0)


def rows(stem):
    for ext in (".jsonl", ".jsonl.gz"):
        p = R / f"phase8_s7_{stem}{ext}"
        if p.exists():
            op = gzip.open if ext.endswith("gz") else open
            return [json.loads(l) for l in op(p, "rt")]
    return []


def per_clip(rs, key):
    """clip -> mean correctness over the rows selected (cells pooled within clip)."""
    d = defaultdict(list)
    for r in rs:
        d[r["source_clip"]].append(r[key] if key != "correct" else r["correct"])
    return {c: float(np.mean(v)) for c, v in d.items()}


def boot_diff(a, b):
    """mean(a - b) over shared clips, with 95% CI (a, b: clip -> value)."""
    clips = sorted(set(a) & set(b))
    x = np.array([a[c] - b[c] for c in clips])
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return {"diff_pp": round(100 * x.mean(), 2), "ci_pp": [round(100 * np.quantile(m, .025), 2),
                                                          round(100 * np.quantile(m, .975), 2)], "n_clips": len(x)}


def acc(rs):
    return round(100 * float(np.mean([r["correct"] for r in rs])), 2) if rs else None


def other_ckpts(out):
    for ck in ("base-scratch_spc_v2", "small-imgnet_spc_v2"):
        rs = sum((rows(f"other_{ck}_{g}") for g in ("resample", "oracle", "chunk")), [])
        if not rs:
            continue
        sel = lambda v, L: [r for r in rs if r["variant"] == v and str(r["length_sec"]) == str(L)]
        o = {"acc": {v: {str(L): acc(sel(v, L)) for L in ("native", 2, 3, 5, 10)}
                     for v in ("resample", "oracle_tile", "chunk_max", "chunk_mean")}}
        nat = per_clip(sel("resample", "native"), "correct")
        o["H7b1_native_minus_3s"] = boot_diff(nat, per_clip(sel("resample", 3), "correct"))
        o["H7b1_pass"] = o["H7b1_native_minus_3s"]["ci_pp"][0] > 15
        o["H7b3_oracle_minus_resample_3s"] = boot_diff(per_clip(sel("oracle_tile", 3), "correct"),
                                                       per_clip(sel("resample", 3), "correct"))
        c = o["H7b3_oracle_minus_resample_3s"]["ci_pp"]
        o["H7b3_pass"] = -3 <= c[0] and c[1] <= 3
        o["H7b4_native_minus_chunkmax_10s"] = boot_diff(nat, per_clip(sel("chunk_max", 10), "correct"))
        o["H7b4_pass"] = o["H7b4_native_minus_chunkmax_10s"]["diff_pp"] <= 8
        # cleanest length-alone cell, as in the paper
        o["fbankpad_start"] = {str(L): acc([r for r in sel("resample", L) if r["padding"] in (None, "fbankpad")
                                            and r["position"] in (None, "start")]) for L in ("native", 2, 3, 5, 10)}
        out["other_checkpoints"][ck] = o


def cls_placement(out):
    rs = rows("cls")
    base = [json.loads(l) for l in gzip.open(R / "phase8_pos_resample.jsonl.gz", "rt")]
    if not rs:
        return
    o = {}
    for v in ("cls_content", "cls_center"):
        o[v] = {str(L): acc([r for r in rs if r["variant"] == v and str(r["length_sec"]) == str(L)])
                for L in ("native", 2, 3, 5, 10)}
    o["resample"] = {str(L): acc([r for r in base if r["variant"] == "resample" and str(r["length_sec"]) == str(L)])
                     for L in ("native", 2, 3, 5, 10)}
    a = per_clip([r for r in rs if r["variant"] == "cls_content" and r["length_sec"] == 3], "correct")
    b = per_clip([r for r in base if r["variant"] == "resample" and r["length_sec"] == 3], "correct")
    o["H7d_cls_content_minus_resample_3s"] = boot_diff(a, b)
    o["H7d_pass"] = o["H7d_cls_content_minus_resample_3s"]["diff_pp"] >= 5 and \
        o["H7d_cls_content_minus_resample_3s"]["ci_pp"][0] > 0
    for pos in ("start", "middle", "end"):
        o[f"by_position_3s_{pos}"] = {
            v: acc([r for r in (rs if v != "resample" else base) if r["variant"] == v and r["length_sec"] == 3
                    and r["position"] == pos]) for v in ("resample", "cls_content", "cls_center")}
    out["cls_placement"] = o


def patching(out):
    for L in (3, 5):
        rs = {}
        for i in range(4):
            for r in rows(f"patch_L{L}_{i}"):
                rs.setdefault(r["source_clip"], {**r, "patched": {}})["patched"].update(r["patched"])
        if not rs:
            continue
        rs = list(rs.values())
        n = len(rs)
        a_nat = np.mean([r["pred_native"] == r["true_word"] for r in rs])
        a_long = np.mean([r["pred_long"] == r["true_word"] for r in rs])
        o = {"n_clips": n, "acc_native": round(100 * a_nat, 2), "acc_long": round(100 * a_long, 2),
             "wiring_check_cls23_equals_native": int(sum(r["patched"].get("cls@23") == r["pred_native"] for r in rs)),
             "recovery": {}, "acc_patched": {}, "recovery_ci": {}}
        clips = [r["source_clip"] for r in rs]
        for kind in ("shared", "cls", "both"):
            o["recovery"][kind], o["acc_patched"][kind], o["recovery_ci"][kind] = [], [], []
            for l in range(24):
                k = f"{kind}@{l}"
                if not all(k in r["patched"] for r in rs):
                    o["acc_patched"][kind].append(None)
                    o["recovery"][kind].append(None)
                    o["recovery_ci"][kind].append(None)
                    continue
                ok = np.array([r["patched"][k] == r["true_word"] for r in rs], float)
                nat = np.array([r["pred_native"] == r["true_word"] for r in rs], float)
                lon = np.array([r["pred_long"] == r["true_word"] for r in rs], float)
                rec = (ok.mean() - lon.mean()) / (nat.mean() - lon.mean())
                idx = rng.integers(0, n, (2000, n))
                bs = (ok[idx].mean(1) - lon[idx].mean(1)) / (nat[idx].mean(1) - lon[idx].mean(1))
                o["acc_patched"][kind].append(round(100 * ok.mean(), 2))
                o["recovery"][kind].append(round(float(rec), 3))
                o["recovery_ci"][kind].append([round(float(np.quantile(bs, .025)), 3),
                                               round(float(np.quantile(bs, .975)), 3)])
        o["cos_shared_mean"] = np.round(np.mean([r["cos_shared"] for r in rs], 0), 4).tolist()
        o["cos_cls_mean"] = np.round(np.mean([r["cos_cls"] for r in rs], 0), 4).tolist()
        both = o["recovery"]["both"]
        o["H7c1_first_block_both_below_0.5"] = next((l for l, v in enumerate(both) if v is not None and v < 0.5), None)
        o["H7c1_both_early_ge_0.8"] = both[0] is not None and both[0] >= 0.8
        o["H7c1prime_both_at_23"] = both[23]
        o["H7c1prime_last_block_both_lt_0.2"] = max((l for l, v in enumerate(both) if v is not None and v < 0.2), default=None)
        o["H7c1prime_first_block_both_gt_0.8"] = next((l for l, v in enumerate(both) if v is not None and v > 0.8), None)
        cls = o["recovery"]["cls"]
        o["H7c2_cls_ge_0.8_blocks"] = [l for l, v in enumerate(cls) if v is not None and v >= 0.8]
        o["H7c2_shared_gt_cls_mid_blocks"] = [l for l in range(8, 20)
                                              if cls[l] is not None and o["recovery"]["shared"][l] > cls[l]]
        out["patching"][f"L{L}"] = o
        _ = clips


def main():
    out = {"other_checkpoints": {}, "patching": {}}
    other_ckpts(out)
    cls_placement(out)
    patching(out)
    json.dump(out, open(R / "phase8_step7_summary.json", "w"), indent=1,
              default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print(json.dumps(out, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))[:6000])


if __name__ == "__main__":
    main()
