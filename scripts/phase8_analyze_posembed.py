#!/usr/bin/env python
"""Phase 8 step 6 analysis (pre-registered in DECISIONS.md 2026-12-25 step 6).

Inputs: results/phase8_pos_{resample,tile,oracle_tile,timemean,chunk}.jsonl[.gz]
Output: results/phase8_posembed_summary.json
Per-clip averages over paddings x positions; paired 95% CI over the 700
clips (10,000 bootstrap resamples).
"""
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
LENGTHS = ["native", "2", "3", "5", "10"]
VARIANTS = ["resample", "tile", "oracle_tile", "timemean", "chunk_max", "chunk_mean"]


def load(name):
    p = R / f"{name}.jsonl"
    f = open(p) if p.exists() else gzip.open(str(p) + ".gz", "rt")
    return [json.loads(l) for l in f]


def main():
    rows = sum((load(f"phase8_pos_{k}") for k in ("resample", "tile", "oracle_tile", "timemean", "chunk")), [])
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # v -> L -> clip -> [correct]
    accp = defaultdict(list)  # (v, L, padding) -> [correct]
    for r in rows:
        L = str(r["length_sec"])
        acc[r["variant"]][L][r["source_clip"]].append(int(r["correct"]))
        accp[(r["variant"], L, r["padding"])].append(int(r["correct"]))
    clips = sorted(acc["resample"]["native"])
    assert len(clips) == 700, len(clips)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(clips), size=(10000, len(clips)))

    def vec(v, L):
        assert sorted(acc[v][L]) == clips, (v, L)
        return np.array([np.mean(acc[v][L][c]) for c in clips])

    def est(x):
        bs = x[idx].mean(1)
        return {"est": round(float(x.mean()), 4),
                "ci": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}

    out = {"accuracy": {}, "by_padding": {}, "vs_resample": {}}
    print("== accuracy, pooled over paddings/positions ==")
    print(" " * 13 + "  ".join(f"{L:>7}" for L in LENGTHS))
    for v in VARIANTS:
        out["accuracy"][v] = {L: round(float(vec(v, L).mean()), 4) for L in LENGTHS}
        print(f" {v:11} " + "  ".join(f"{out['accuracy'][v][L]:7.3f}" for L in LENGTHS))
    print("\n== by padding (noise / fbankpad) ==")
    for v in VARIANTS:
        out["by_padding"][v] = {f"{L}|{p}": round(float(np.mean(accp[(v, L, p)])), 4)
                                for L in LENGTHS[1:] for p in ("noise", "fbankpad")}
        print(f" {v:11} " + "  ".join(
            f"{L}:{out['by_padding'][v][f'{L}|noise']:.3f}/{out['by_padding'][v][f'{L}|fbankpad']:.3f}"
            for L in LENGTHS[1:]))
    print("\n== variant minus resample (paired, CI over clips) ==")
    for v in VARIANTS[1:]:
        out["vs_resample"][v] = {L: est(vec(v, L) - vec("resample", L)) for L in LENGTHS}
        print(f" {v:11} " + "  ".join(
            f"{L}:{e['est']:+.3f}[{e['ci'][0]:+.3f},{e['ci'][1]:+.3f}]" for L, e in out["vs_resample"][v].items()))

    nat, a3, o3 = out["accuracy"]["resample"]["native"], out["accuracy"]["resample"]["3"], out["accuracy"]["oracle_tile"]["3"]
    d = out["vs_resample"]["oracle_tile"]["3"]
    half = (nat + a3) / 2
    if o3 >= half and d["ci"][0] > 0:
        verdict = "position-embedding artifact (substantial)"
    elif abs(d["est"]) <= 0.05:
        verdict = "not the position embeddings (within 5pp)"
    else:
        verdict = "partial"
    out["primary"] = {"native": nat, "resample_3s": a3, "oracle_tile_3s": o3, "half_gap_threshold": round(half, 4),
                      "oracle_minus_resample_3s": d, "verdict": verdict}
    print(f"\nPRIMARY (3s): resample {a3:.3f}, oracle_tile {o3:.3f}, threshold {half:.3f}; "
          f"diff {d['est']:+.3f} {d['ci']} -> {verdict}")
    json.dump(out, open(R / "phase8_posembed_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
