#!/usr/bin/env python
"""Phase 8 step 7a: survey every released AuM checkpoint for the dead-parameter
pattern found in aum-base_audioset-spc_v2 (DECISIONS.md 2026-12-27), and for
the SSM's memory length.

Per checkpoint and Mamba block (forward and, for Bi-Bi, backward parameter
sets): abs-max of x_proj's Δ rows and B/C rows, dt_proj.weight, in_proj,
out_proj, A_log; whether Δ is input-independent (both Δ maps < 1e-30); and
memory length 1/(softplus(dt_bias) * |A|) of each channel's slowest state, in
tokens (Δ at its input-independent value).

    python scripts/phase8_ckpt_survey.py --ckpt-dir DIR --out results/phase8_ckpt_survey.json
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

DEAD = 1e-30


def amax(t):
    return float(t.float().abs().max())


def survey(path):
    sd = torch.load(path, map_location="cpu")
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    blocks = defaultdict(dict)
    for k, v in sd.items():
        m = re.search(r"layers\.(\d+)\.mixer\.(.+)$", k)
        if m and torch.is_tensor(v):
            blocks[int(m.group(1))][m.group(2)] = v
    out = []
    for i in sorted(blocks):
        b = blocks[i]
        rank = b["dt_proj.weight"].shape[1]
        nstate = b["A_log"].shape[1]
        rec = {"block": i}
        for sfx in ("", "_b"):
            if f"x_proj{sfx}.weight" not in b:
                continue  # Fo-Bi shares x_proj/dt_proj between directions
            xp = b[f"x_proj{sfx}.weight"]
            dtw, dtb = b[f"dt_proj{sfx}.weight"], b[f"dt_proj{sfx}.bias"]
            r = {
                "x_proj_delta_rows": amax(xp[:rank]), "x_proj_BC_rows": amax(xp[rank:rank + 2 * nstate]),
                "dt_proj_weight": amax(dtw), "dt_proj_bias": amax(dtb),
            }
            r["delta_input_independent"] = r["x_proj_delta_rows"] < DEAD or r["dt_proj_weight"] < DEAD
            rec[f"dir{sfx or '_f'}"] = r
        for nm in ("A_log", "A_b_log"):
            if nm in b:
                A = -torch.exp(b[nm].float())
                dt = F.softplus(b["dt_proj.bias" if nm == "A_log" or "dt_proj_b.bias" not in b
                                  else "dt_proj_b.bias"].float())
                slow = (1 / (dt[:, None] * A.abs())).max(1).values
                rec[nm] = {"amax": amax(b[nm]), "mem_median": float(slow.median()),
                           "mem_p90": float(slow.quantile(0.9)), "mem_max": float(slow.max())}
        rec["in_proj"] = amax(b["in_proj.weight"])
        rec["out_proj"] = amax(b["out_proj.weight"])
        rec["near_dead_block"] = rec["in_proj"] < 1e-3 and rec["out_proj"] < 1e-3
        out.append(rec)
    n_dead_delta = sum(all(v["delta_input_independent"] for k, v in r.items() if k.startswith("dir")) for r in out)
    return {"n_blocks": len(out), "n_delta_input_independent": n_dead_delta,
            "n_near_dead_blocks": sum(r["near_dead_block"] for r in out),
            "n_A_log_zero": sum(r["A_log"]["amax"] < DEAD for r in out),
            "blocks": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = {}
    for p in sorted(Path(args.ckpt_dir).glob("*.pth")):
        try:
            res[p.stem] = survey(p)
            r = res[p.stem]
            print(f"{p.stem:40} blocks={r['n_blocks']} Δ-input-independent={r['n_delta_input_independent']} "
                  f"near-dead={r['n_near_dead_blocks']} A_log=0:{r['n_A_log_zero']}", flush=True)
        except Exception as e:  # report, keep going
            res[p.stem] = {"error": repr(e)}
            print(f"{p.stem}: ERROR {e!r}", flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
