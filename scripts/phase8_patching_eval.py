#!/usr/bin/env python
"""Phase 8 step 7c: where inside AuM do extra tokens break the prediction?
(Pre-registered in DECISIONS.md 2026-12-27, step 7.)

Controlled pair per clip: NATIVE = the word's fbank padded to 128 frames, as
AuM was fine-tuned; LONG = the same fbank followed by zero frames to L seconds
(fbank-pad, word at start), with *tiled* position embeddings. Then the first 8
time columns of LONG are bit-identical to NATIVE, embeddings included; the
only difference is T-8 extra zero-padding columns per frequency row. Tokens are
frequency-major (index f*T + t) with the class token inserted at 4T (native: 32).

Measured per clip, at every block l (0..23), on the residual stream
(block hidden output + residual):
  - cosine similarity LONG vs NATIVE at the 64 shared tokens and at the class token
Patching (LONG forward pass, at the output of block l, overwrite the stream with
NATIVE's values at):
  - shared: the 64 shared (word-region) tokens
  - cls:    the class token
  - both:   shared + class token
and record the prediction. --layers picks which l to patch (parallel jobs).

    python scripts/phase8_patching_eval.py --length 3 --layers 0 4 8 --out ...
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8_length_cliff_eval import AuM, NATIVE_FRAMES, PROJECT_ROOT, RAW, SR, pad_or_crop, raw_fbank  # noqa: E402
from ssmquant.data.length_variants import fbank_pad, frames_for_seconds  # noqa: E402

NF = 8


class Patchable(AuM):
    def __init__(self, device):
        super().__init__(device)
        super().set_frames(NATIVE_FRAMES)
        self.native = self.model
        pe = self.native.pos_embed.pos_embed.detach().clone()
        self.prefix, self.grid = pe[:, :1], pe[0, 1:].reshape(NF, 8, -1)
        self.long = None
        self.T = None
        self.capture = None   # dict l -> stream (when capturing)
        self.patch = None     # (l, idx tensor, values (len(idx), C)) when patching
        self.hooks = []

    def build_long(self, frames):
        super().set_frames(frames)  # sets self.model to a fresh model at `frames`
        self.long = self.model
        T = (self.long.pos_embed.pos_embed.shape[1] - 1) // NF
        idx = torch.tensor([t % 8 for t in range(T)])
        self.long.pos_embed.pos_embed.data.copy_(
            torch.cat([self.prefix, self.grid[:, idx].reshape(1, -1, self.grid.shape[-1])], 1))
        self.T = T
        for m in (self.native, self.long):
            for l, blk in enumerate(m.layers):
                self.hooks.append(blk.register_forward_hook(self._hook(l)))

    def _hook(self, l):
        def hook(mod, inp, out):
            hs, res = out
            if self.capture is not None:
                self.capture[l] = (hs + res).detach().clone()
            if self.patch is not None and self.patch[0] == l:
                _, idx, val = self.patch
                # set stream = val at idx: keep residual, adjust hidden so their sum equals val
                hs = hs.clone()
                hs[0, idx] = val - res[0, idx]
                return hs, res
            return out
        return hook

    def maps(self):
        """sequence indices of the 64 shared tokens + class token, in native and long."""
        T = self.T
        nat = [f * 8 + t for f in range(NF) for t in range(8)]
        lon = [f * T + t for f in range(NF) for t in range(8)]
        nat = [i + (i >= 32) for i in nat]
        lon = [i + (i >= 4 * T) for i in lon]
        return torch.tensor(nat), torch.tensor(lon), 32, 4 * T

    def x(self, fb):
        return ((fb - self.MEAN) / (self.STD * 2)).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def run(self, model, fb):
        return self.idx2word[int(model(self.x(fb)).argmax(-1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="aum")
    ap.add_argument("--manifest", default="results/phase8_confirm_manifest.json")
    ap.add_argument("--length", type=float, required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=list(range(24)))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    L = int(args.length) if float(args.length).is_integer() else args.length
    if os.environ.get("PHASE8_DETERMINISTIC"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    man = PROJECT_ROOT / args.manifest
    clips = [m for m in json.load(open(man))["data"] if m["length_sec"] == "native"]
    clips = clips[:args.limit] if args.limit else clips
    device = "cuda" if torch.cuda.is_available() else "cpu"
    P = Patchable(device)
    P.build_long(frames_for_seconds(L))
    nat_idx, lon_idx, nat_cls, lon_cls = P.maps()
    out = Path(args.out)
    out = out if out.is_absolute() else PROJECT_ROOT / out
    t0 = time.time()
    tally = {}
    with open(out, "w") as f:
        for k, m in enumerate(clips):
            a, sr = sf.read(RAW / m["source_clip"], dtype="float32")
            fbn = raw_fbank(a)
            fb_nat = pad_or_crop(fbn, NATIVE_FRAMES)
            fb_long = fbank_pad(fbn, frames_for_seconds(L), "start")
            assert torch.equal(fb_long[:NATIVE_FRAMES], fb_nat)
            P.capture = {}
            pred_nat = P.run(P.native, fb_nat)
            nat_stream = P.capture
            P.capture = {}
            pred_long = P.run(P.long, fb_long)
            long_stream = P.capture
            P.capture = None
            cos_shared, cos_cls = [], []
            for l in range(len(nat_stream)):
                a_, b_ = nat_stream[l][0], long_stream[l][0]
                cos_shared.append(round(float(torch.nn.functional.cosine_similarity(
                    a_[nat_idx], b_[lon_idx], dim=-1).mean()), 5))
                cos_cls.append(round(float(torch.nn.functional.cosine_similarity(
                    a_[nat_cls], b_[lon_cls], dim=0)), 5))
            row = {"source_clip": m["source_clip"], "true_word": m["word"], "length_sec": L,
                   "pred_native": pred_nat, "pred_long": pred_long,
                   "cos_shared": cos_shared, "cos_cls": cos_cls, "patched": {}}
            for l in args.layers:
                ns = nat_stream[l][0]
                for kind in ("shared", "cls", "both"):
                    if kind == "shared":
                        idx, val = lon_idx, ns[nat_idx]
                    elif kind == "cls":
                        idx, val = torch.tensor([lon_cls]), ns[[nat_cls]]
                    else:
                        idx = torch.cat([lon_idx, torch.tensor([lon_cls])])
                        val = torch.cat([ns[nat_idx], ns[[nat_cls]]])
                    P.patch = (l, idx.to(device), val)
                    pred = P.run(P.long, fb_long)
                    P.patch = None
                    row["patched"][f"{kind}@{l}"] = pred
                    key = f"{kind}@{l}"
                    tally.setdefault(key, [0, 0])
                    tally[key][0] += pred == m["word"]
                    tally[key][1] += 1
            f.write(json.dumps(row) + "\n")
            f.flush()
            if (k + 1) % 100 == 0:
                print(f"{k + 1} clips ({time.time() - t0:.0f}s) " + " ".join(
                    f"{kk}:{c / n:.3f}" for kk, (c, n) in sorted(tally.items())[:6]), flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
