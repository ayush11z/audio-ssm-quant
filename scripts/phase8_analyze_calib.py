#!/usr/bin/env python
"""Phase 8 step 3 analysis: is the per-tensor W8A8 length effect robust to
the calibration seed, is it caused by native-length calibration, and does
clipping track it?

Inputs: results/phase8_{aum,ast}_quant_length.jsonl (fp rows),
        results/phase8_{aum,ast}_calib_{seeds,lenmatched}.jsonl.
Output: results/phase8_calib_summary.json

Statistic as in step 2: excess drop = (AuM FP - AuM Q) - (AST FP - AST Q),
positions and paddings pooled per length, 95% CI over the 140 source clips.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
B = 10000
rng = np.random.default_rng(0)


def rows(path):
    return [json.loads(l) for l in open(path)]


def per_clip(rs, key_fn):
    """{group_key: {clip: [correct,...]}}"""
    d = defaultdict(lambda: defaultdict(list))
    for r in rs:
        k = key_fn(r)
        if k is not None:
            d[k][r["source_clip"]].append(int(r["correct"]))
    return d


def L(r):
    return str(r["length_sec"])


def main():
    fp = {m: per_clip([r for r in rows(R / f"phase8_{m}_quant_length.jsonl") if r["condition"] == "fp"], L)
          for m in ("aum", "ast")}
    seeds = {m: rows(R / f"phase8_{m}_calib_seeds.jsonl") for m in ("aum", "ast")}
    lenm = {m: rows(R / f"phase8_{m}_calib_lenmatched.jsonl") for m in ("aum", "ast")}
    clips = sorted(fp["aum"]["native"])
    idx = rng.integers(0, len(clips), size=(B, len(clips)))
    lengths = ["native", "2", "3", "5"]

    def excess(qa, qt, length):
        def v(d):
            return np.array([np.mean(d[length][c]) for c in clips])
        da = v(fp["aum"]) - v(qa)
        dt = v(fp["ast"]) - v(qt)
        ex = da - dt
        bs = ex[idx].mean(1)
        return {"aum_drop": round(float(da.mean()), 4), "ast_drop": round(float(dt.mean()), 4),
                "excess": round(float(ex.mean()), 4),
                "ci": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}

    out = {"seeds": {}, "seed_mean": {}, "length_matched": {}, "clipping": {}}

    # (a) per seed, and the mean over seeds (per clip, then bootstrapped)
    print("== native-length calibration, per seed ==")
    q_by_seed = {}
    for s in (0, 1, 2):
        qa = per_clip([r for r in seeds["aum"] if r["calib_seed"] == s], L)
        qt = per_clip([r for r in seeds["ast"] if r["calib_seed"] == s], L)
        q_by_seed[s] = (qa, qt)
        out["seeds"][s] = {l: excess(qa, qt, l) for l in lengths}
        print(f" seed {s}: " + "  ".join(f"{l}:{out['seeds'][s][l]['excess']:+.3f}{out['seeds'][s][l]['ci']}" for l in lengths))
    qa_all = per_clip(seeds["aum"], L)
    qt_all = per_clip(seeds["ast"], L)
    out["seed_mean"] = {l: excess(qa_all, qt_all, l) for l in lengths}
    print(" pooled over seeds: " + "  ".join(
        f"{l}:{out['seed_mean'][l]['excess']:+.3f}{out['seed_mean'][l]['ci']}" for l in lengths))

    # (b) length-matched calibration (seed 0) vs native calibration (seed 0)
    qa = per_clip(lenm["aum"], L)
    qt = per_clip(lenm["ast"], L)
    out["length_matched"] = {l: excess(qa, qt, l) for l in lengths}
    print("== length-matched calibration (seed 0) vs native calibration (seed 0) ==")
    for l in lengths:
        a, b = out["seeds"][0][l], out["length_matched"][l]
        print(f" {l:>6}: native-cal excess {a['excess']:+.3f}{a['ci']} (AuM drop {a['aum_drop']:+.3f}) | "
              f"length-matched excess {b['excess']:+.3f}{b['ci']} (AuM drop {b['aum_drop']:+.3f}, AST {b['ast_drop']:+.3f})")

    # (c) clipping under native calibration, seed 0
    print("== clipping, native calibration seed 0 (mean over items) ==")
    for m in ("aum", "ast"):
        g = defaultdict(list)
        for r in seeds[m]:
            if r["calib_seed"] == 0:
                g[(L(r), r["padding"])].append(r)
        for k in sorted(g, key=lambda k: (k[0] != "native", k[0], str(k[1]))):
            rs = g[k]
            rec = {
                "clip_frac": float(np.mean([r["clip_frac"] for r in rs])),
                "items_with_any_clipping": float(np.mean([r["calls_clipping_frac"] > 0 for r in rs])),
                "layers_clipping_frac": float(np.mean([r["calls_clipping_frac"] for r in rs])),
                "median_max_ratio": float(np.median([r["max_ratio"] for r in rs])),
            }
            out["clipping"][f"{m}|{k[0]}|{k[1]}"] = rec
            print(f" {m} {k[0]:>6} {str(k[1]):9} items clipping {rec['items_with_any_clipping']:.2f}  "
                  f"layers clipping {rec['layers_clipping_frac']:.4f}  elems {rec['clip_frac']:.2e}  "
                  f"median max/range {rec['median_max_ratio']:.3f}")

    # (d) does clipping predict AuM's flips? among items AuM gets right in FP,
    # P(wrong under seed-0 W8A8) split by whether any clipping occurred.
    fp_items = {(r["source_clip"], L(r), r["padding"], r["position"]): r["correct"]
                for r in rows(R / "phase8_aum_quant_length.jsonl") if r["condition"] == "fp"}
    flips = defaultdict(lambda: [0, 0])
    for r in seeds["aum"]:
        if r["calib_seed"] != 0 or L(r) == "native":
            continue
        if not fp_items[(r["source_clip"], L(r), r["padding"], r["position"])]:
            continue
        k = r["calls_clipping_frac"] > 0
        flips[k][0] += int(not r["correct"])
        flips[k][1] += 1
    out["aum_flip_rate_given_clipping"] = {str(k): {"flips": v[0], "n": v[1], "rate": v[0] / max(v[1], 1)}
                                          for k, v in flips.items()}
    print("== AuM: P(FP-correct item flips to wrong) by clipping, lengths 2-5s ==")
    for k, v in sorted(flips.items()):
        print(f" clipping={k}: {v[0]}/{v[1]} = {v[0] / max(v[1], 1):.3f}")

    json.dump(out, open(R / "phase8_calib_summary.json", "w"), indent=1, default=str)
    print("wrote results/phase8_calib_summary.json")


if __name__ == "__main__":
    main()
