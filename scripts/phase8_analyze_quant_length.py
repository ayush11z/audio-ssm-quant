#!/usr/bin/env python
"""Phase 8 step 2 analysis: the pre-registered test (DECISIONS.md 2026-12-21).

For each length L and quantized condition Q:
    drop_M   = acc(M, fp) - acc(M, Q)                   for M in {AuM, AST}
    excess   = drop_AuM - drop_AST                      (> 0: PTQ hurts AuM more)
Paired on identical inputs; 95% CI from a bootstrap that resamples the 140
source clips (each clip carries all its positions/paddings with it).
Reported per padding and pooled over both paddings; positions pooled.

    python scripts/phase8_analyze_quant_length.py  # -> results/phase8_quant_length_summary.json
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
B = 10000
SEED = 0


def load(model):
    rows = [json.loads(l) for l in open(ROOT / "results" / f"phase8_{model}_quant_length.jsonl")]
    # correct[(cond, L, pad)][clip] -> list over positions, ordered by position
    d = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        d[(r["condition"], str(r["length_sec"]), r["padding"])][r["source_clip"]][r["position"]] = int(r["correct"])
    return d


def matrix(d, cond, L, pads, clips):
    """(n_clips, n_items) 0/1 matrix, items = (padding, position) in a fixed order."""
    cols = []
    for p in pads:
        g = d[(cond, L, p)]
        for pos in sorted(next(iter(g.values())).keys(), key=str):
            cols.append([g[c][pos] for c in clips])
    return np.array(cols, dtype=float).T


def main():
    aum, ast = load("aum"), load("ast")
    clips = sorted({c for k in aum for c in aum[k]})
    assert len(clips) == 140, len(clips)
    conds = sorted({k[0] for k in aum} - {"fp"})
    lengths = sorted({k[1] for k in aum if k[1] != "native"}, key=float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(clips), size=(B, len(clips)))

    out = []
    for L, pad_sets in [("native", [[None]])] + [(L, [["noise"], ["fbankpad"], ["noise", "fbankpad"]]) for L in lengths]:
        for pads in pad_sets:
            fa, ft = matrix(aum, "fp", L, pads, clips), matrix(ast, "fp", L, pads, clips)
            for q in conds:
                qa, qt = matrix(aum, q, L, pads, clips), matrix(ast, q, L, pads, clips)
                per_clip = {
                    "aum_fp": fa.mean(1), "aum_q": qa.mean(1), "ast_fp": ft.mean(1), "ast_q": qt.mean(1),
                }
                da = per_clip["aum_fp"] - per_clip["aum_q"]
                dt = per_clip["ast_fp"] - per_clip["ast_q"]
                ex = da - dt

                def ci(v):
                    bs = v[idx].mean(1)
                    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]

                rec = {
                    "length_sec": L, "padding": "+".join(str(p) for p in pads), "condition": q,
                    "aum_fp": round(float(fa.mean()), 4), "aum_q": round(float(qa.mean()), 4),
                    "ast_fp": round(float(ft.mean()), 4), "ast_q": round(float(qt.mean()), 4),
                    "aum_drop": round(float(da.mean()), 4), "aum_drop_ci": ci(da),
                    "ast_drop": round(float(dt.mean()), 4), "ast_drop_ci": ci(dt),
                    "excess_drop": round(float(ex.mean()), 4), "excess_drop_ci": ci(ex),
                }
                out.append(rec)
                print(f"{L:>6} {rec['padding']:15} {q:16} AuM {rec['aum_fp']:.3f}->{rec['aum_q']:.3f} "
                      f"drop {rec['aum_drop']:+.3f} {rec['aum_drop_ci']} | AST {rec['ast_fp']:.3f}->{rec['ast_q']:.3f} "
                      f"drop {rec['ast_drop']:+.3f} {rec['ast_drop_ci']} | excess {rec['excess_drop']:+.3f} "
                      f"{rec['excess_drop_ci']}")
    path = ROOT / "results" / "phase8_quant_length_summary.json"
    json.dump({"bootstrap_resamples": B, "unit": "source clip (n=140)", "rows": out}, open(path, "w"), indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
