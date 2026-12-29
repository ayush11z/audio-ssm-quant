#!/usr/bin/env python
"""Analyse Phase 10 (DECISIONS.md 2026-12-28 pre-registration). Writes
results/phase10_summary.json.

Noise items are split by the background track the eval used, recomputed from
the eval's own seed: noise_waveform's first draw is
default_rng(item_seed(clip, L, position)).integers(6) over the sorted track
list; index 4, 5 = running_tap, white_noise = held out from mixednoise training.
"""
import gzip
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ssmquant.data.length_variants import item_seed  # noqa: E402

R = Path(os.environ.get("P10_RESULTS", ROOT / "results"))
B = 10_000
TRACKS = ["doing_the_dishes", "dude_miaowing", "exercise_bike", "pink_noise", "running_tap", "white_noise"]
HELD = {4, 5}
LS = ["native", "2", "3", "5", "10"]


def load(name):
    for ext in (".jsonl", ".jsonl.gz"):
        p = R / f"{name}{ext}"
        if p.exists():
            return [json.loads(l) for l in (gzip.open(p, "rt") if ext.endswith("gz") else open(p))]
    return []


def track(r):
    L = int(r["length_sec"]) if float(r["length_sec"]).is_integer() else r["length_sec"]
    return int(np.random.default_rng(item_seed(r["source_clip"], L, r["position"])).integers(6))


def subset(r, cell):
    """cell in: pooled, fbankpad, noise, noise_held, noise_seen"""
    if r["length_sec"] == "native":
        return True
    if cell == "pooled":
        return True
    if cell == "fbankpad":
        return r["padding"] == "fbankpad"
    if r["padding"] != "noise":
        return False
    if cell == "noise":
        return True
    t = track(r)
    return (t in HELD) == (cell == "noise_held")


def per_clip(runs, L, cell):
    ds = []
    for rows in runs:
        d = defaultdict(list)
        for r in rows:
            if str(r["length_sec"]) == L and subset(r, cell):
                d[r["source_clip"]].append(r["correct"])
        ds.append({c: float(np.mean(v)) for c, v in d.items()})
    if not ds:
        return {}
    clips = set.intersection(*(set(d) for d in ds))
    return {c: float(np.mean([d[c] for d in ds])) for c in clips}


def ci(a, b, rng):
    clips = sorted(set(a) & set(b))
    x = np.array([a[c] - b[c] for c in clips])
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return {"est": round(100 * x.mean(), 2), "ci": [round(100 * np.quantile(m, .025), 2),
                                                    round(100 * np.quantile(m, .975), 2)], "n": len(x)}


def main():
    rng = np.random.default_rng(0)
    arms = {
        "released": [[r for r in load("phase8_pos_resample") if r.get("variant") == "resample"]],
        "native_arm": [load(f"phase9_ft_native_s{s}") for s in (0, 1)],
        "mixed": [load(f"phase9_ft_mixed_s{s}") for s in (0, 1)],
        "mixednoise": [x for x in (load(f"phase10_ft_mixednoise_s{s}") for s in (0, 1)) if x],
    }
    out = {"n_runs": {k: len(v) for k, v in arms.items()}, "accuracy": {}}
    # sanity: share of noise items per track
    rows = arms["mixed"][0]
    cnt = defaultdict(int)
    for r in rows:
        if r["padding"] == "noise":
            cnt[TRACKS[track(r)]] += 1
    out["noise_items_per_track"] = dict(cnt)
    P = {}
    for k, runs in arms.items():
        for L in LS:
            for cell in ("pooled", "fbankpad", "noise", "noise_held", "noise_seen"):
                P[(k, L, cell)] = per_clip(runs, L, cell)
        out["accuracy"][k] = {cell: {L: round(100 * float(np.mean(list(P[(k, L, cell)].values()))), 2)
                                     for L in LS} for cell in ("pooled", "fbankpad", "noise", "noise_held", "noise_seen")}
    if arms["mixednoise"]:
        h = {}
        h["H10-1_mixednoise_minus_mixed_10s_noise_held"] = ci(P[("mixednoise", "10", "noise_held")],
                                                             P[("mixed", "10", "noise_held")], rng)
        h["H10-1_pass"] = h["H10-1_mixednoise_minus_mixed_10s_noise_held"]["ci"][0] > 20
        h["H10-2_native_minus_10s_noise_held"] = ci(P[("mixednoise", "native", "pooled")],
                                                   P[("mixednoise", "10", "noise_held")], rng)
        h["H10-2_pass"] = h["H10-2_native_minus_10s_noise_held"]["est"] <= 10
        h["H10-3_mixednoise_minus_native_arm_at_native"] = ci(P[("mixednoise", "native", "pooled")],
                                                             P[("native_arm", "native", "pooled")], rng)
        h["H10-3_pass"] = h["H10-3_mixednoise_minus_native_arm_at_native"]["est"] >= -1.0
        h["H10-4_mixednoise_minus_mixed_10s_fbankpad"] = ci(P[("mixednoise", "10", "fbankpad")],
                                                           P[("mixed", "10", "fbankpad")], rng)
        h["H10-4_pass"] = h["H10-4_mixednoise_minus_mixed_10s_fbankpad"]["est"] >= -3
        h["descr_held_minus_seen_mixednoise"] = {
            L: ci(P[("mixednoise", L, "noise_held")], P[("mixednoise", L, "noise_seen")], rng) for L in LS[1:]}
        out["hypotheses"] = h
    json.dump(out, open(R / "phase10_summary.json", "w"), indent=1,
              default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print("wrote", R / "phase10_summary.json")


if __name__ == "__main__":
    main()
