#!/usr/bin/env python
"""Phase 8 step 6: is AuM's full-precision length cliff caused by stretching
its position embeddings, or by the longer sequence itself?
(Pre-registered in DECISIONS.md 2026-12-25 step 6.)

AuM tokens are frequency-major (index f*T + t, F=8 bands, T=time patches)
and its checkpoint has an 8x8 grid of position embeddings (+ one for the
middle class token). For T > 8, AuM bilinearly (antialiased) stretches that grid in
time (FlexiPosEmbed/resample_abs_pos_embed). Variants, all full precision,
same inputs as steps 4-5 (700 fresh clips; native, 2/3/5/10s x noise/fbankpad
x start/middle/end):

  resample     AuM as released (stretched grid). Sanity: matches step 4's fp.
  tile         grid[f, t] = native[f, t mod 8]: every token gets a trained
               (never interpolated) embedding, periodic in time.
  oracle_tile  as tile, but anchored at the word's first patch, so the
               word's tokens get exactly the embeddings they had at native
               length (uses the known content offset: an upper bound).
  timemean     grid[f, t] = mean over the 8 native time positions of row f:
               frequency position kept, time position removed (also at native).
  chunk_max /  no long sequence at all: 128-frame (native) windows, hop 64,
  chunk_mean   native model; class of max softmax prob over windows /
               of mean logits over windows.

    python scripts/phase8_posembed_eval.py --out results/phase8_posembed.jsonl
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
from phase8_length_cliff_eval import (  # noqa: E402
    AuM, NATIVE_FRAMES, PROJECT_ROOT, RAW, SR, load_bg_tracks, pad_or_crop, raw_fbank,
)
from ssmquant.data.length_variants import (  # noqa: E402
    PADDINGS, POSITIONS, fbank_pad, frames_for_seconds, item_seed, noise_waveform, offset_for,
)

VARIANTS = ("resample", "tile", "oracle_tile", "timemean", "chunk_max", "chunk_mean",
            # step 7 (DECISIONS.md 2026-12-27): class-token placement, embeddings as released
            "cls_content", "cls_center")
ARCHS = {"base_v1": (768, "v1"), "small_v2": (384, "v2")}


class _RandShim:
    """AuM picks the class-token slot via random.randint when
    if_random_cls_token_position=True; this returns the slot we choose."""
    pos = None

    def randint(self, a, b):
        assert a <= self.pos <= b, (a, self.pos, b)
        return self.pos


SHIM = _RandShim()
PATCH = 16
NF = 8  # frequency patches (128 mel / 16)


class AuMPos(AuM):
    def __init__(self, device, ckpt=None, arch="base_v1"):
        self.ckpt, (self.embed_dim, self.bimamba) = ckpt, ARCHS[arch]
        super().__init__(device)
        sys.modules["src.models.mamba_models"].random = SHIM
        self.set_frames_raw(NATIVE_FRAMES)
        pe = self.model.pos_embed.pos_embed.detach().clone()  # (1, 1 + 64, C), class token first
        assert pe.shape[1] == 1 + NF * 8, pe.shape
        self.native_model, self.native_pe = self.model, pe
        self.prefix, self.grid = pe[:, :1], pe[0, 1:].reshape(NF, 8, -1)  # (F, T=8, C), f-major
        self._frames = None
        self.model = None
        self.base_pe = None

    def set_frames_raw(self, n):
        if self.ckpt is None:
            return AuM.set_frames(self, n)  # the released base checkpoint, exactly as before
        self.model = None
        torch.cuda.empty_cache()
        self.model = self._models.AudioMamba(
            spectrogram_size=(128, n), patch_size=(16, 16), strides=(16, 16),
            embed_dim=self.embed_dim, num_classes=len(self.idx2word), imagenet_pretrain=False,
            imagenet_pretrain_path=None, aum_pretrain=True, aum_pretrain_path=self.ckpt,
            bimamba_type=self.bimamba,
        ).to(self.device).eval()
        self._frames = n

    def set_frames(self, n):
        if n == self._frames:
            return
        if n == NATIVE_FRAMES:
            self.model, self._frames = self.native_model, n
            self.base_pe = self.native_pe  # never a variant-modified copy
        else:
            self.set_frames_raw(n)
            self.base_pe = self.model.pos_embed.pos_embed.detach().clone()

    def _set_grid(self, grid):
        self.model.pos_embed.pos_embed.data.copy_(torch.cat([self.prefix, grid.reshape(1, -1, grid.shape[-1])], 1))

    def _norm(self, fb):
        return ((fb - self.MEAN) / (self.STD * 2)).to(self.device)

    @torch.no_grad()
    def predict(self, fb, variant, t0=0):
        if variant.startswith("chunk"):
            n = fb.shape[0]
            starts = list(range(0, max(n - NATIVE_FRAMES, 0) + 1, NATIVE_FRAMES // 2))
            if starts[-1] + NATIVE_FRAMES < n:
                starts.append(n - NATIVE_FRAMES)
            xs = torch.stack([self._norm(pad_or_crop(fb[s:s + NATIVE_FRAMES], NATIVE_FRAMES)) for s in starts])
            # native model directly: don't evict the long model built for this length
            self.native_model.pos_embed.pos_embed.data.copy_(self.native_pe)
            logits = self.native_model(xs)  # (W, classes)
            if variant == "chunk_max":
                p = logits.softmax(-1)
                return self.idx2word[int(p.max(0).values.argmax())]
            return self.idx2word[int(logits.mean(0).argmax())]
        self.set_frames(fb.shape[0])
        T = (self.base_pe.shape[1] - 1) // NF
        assert NF * T + 1 == self.base_pe.shape[1]
        if variant in ("cls_content", "cls_center"):
            # class token placed in frequency row 4 at the word's first (or central) time patch,
            # instead of at N//2 = 4T (row 4, time 0). Embeddings as released.
            self.model.pos_embed.pos_embed.data.copy_(self.base_pe)
            SHIM.pos = NF // 2 * T + min(t0 + (3 if variant == "cls_center" else 0), T - 1)
            x = self._norm(fb).unsqueeze(0)
            return self.idx2word[int(self.model(x, if_random_cls_token_position=True).argmax(-1))]
        if variant == "resample":
            self.model.pos_embed.pos_embed.data.copy_(self.base_pe)
        elif variant in ("tile", "oracle_tile"):
            a = t0 if variant == "oracle_tile" else 0
            idx = torch.tensor([(t - a) % 8 for t in range(T)])
            self._set_grid(self.grid[:, idx])
        elif variant == "timemean":
            self._set_grid(self.grid.mean(1, keepdim=True).expand(NF, T, -1))
        else:
            raise ValueError(variant)
        return self.idx2word[int(self.model(self._norm(fb).unsqueeze(0)).argmax(-1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["aum"], default="aum")  # passed by the shared Modal runner
    ap.add_argument("--ckpt", default=None, help="absolute path; default: the released base AudioSet SPC checkpoint")
    ap.add_argument("--arch", choices=list(ARCHS), default="base_v1")
    ap.add_argument("--manifest", default="results/phase8_confirm_manifest.json")
    ap.add_argument("--lengths", type=float, nargs="+", default=[2, 3, 5, 10])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lengths = [int(L) if float(L).is_integer() else L for L in args.lengths]
    if os.environ.get("PHASE8_DETERMINISTIC"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    out = Path(args.out)
    out = out if out.is_absolute() else PROJECT_ROOT / out
    man = Path(args.manifest)
    man = man if man.is_absolute() else PROJECT_ROOT / man
    native = [m for m in json.load(open(man))["data"] if m["length_sec"] == "native"]
    native = native[:args.limit] if args.limit else native
    done = set()
    if out.exists():
        for line in open(out):
            r = json.loads(line)
            done.add((r["variant"], r["source_clip"], str(r["length_sec"]), r["padding"], r["position"]))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bg = load_bg_tracks()
    clips = []
    for m in native:
        a, sr = sf.read(RAW / m["source_clip"], dtype="float32")
        assert sr == SR
        clips.append((m, a, raw_fbank(a)))
    model = AuMPos(device, args.ckpt, args.arch)

    groups = [("native", None, None)] + [(L, p, q) for L in lengths for p in PADDINGS for q in POSITIONS]
    with open(out, "a") as f:
        for L, pad, pos in groups:
            t_g = time.time()
            tally = {v: [0, 0] for v in args.variants}
            for m, audio, fbn in clips:
                if L == "native":
                    fb, start = pad_or_crop(fbn, NATIVE_FRAMES), 0
                elif pad == "noise":
                    fb = raw_fbank(noise_waveform(audio, L, pos, bg, item_seed(m["source_clip"], L, pos)))
                    start = offset_for(int(round(L * SR)), len(audio), pos) // 160
                else:
                    fb = fbank_pad(fbn, frames_for_seconds(L), pos)
                    start = offset_for(frames_for_seconds(L), fbn.shape[0], pos)
                t0 = start // PATCH
                for v in args.variants:
                    if (v, m["source_clip"], str(L), pad, pos) in done:
                        continue
                    pred = model.predict(fb, v, t0)
                    ok = pred == m["word"]
                    tally[v][0] += ok
                    tally[v][1] += 1
                    f.write(json.dumps({"model": "aum", "variant": v, "source_clip": m["source_clip"],
                                        "length_sec": L, "padding": pad, "position": pos, "content_token": t0,
                                        "true_word": m["word"], "pred_word": pred, "correct": bool(ok)}) + "\n")
                f.flush()
            print(f"L={L} pad={pad} pos={pos} " + "  ".join(
                f"{v}:{c / max(n, 1):.3f}" for v, (c, n) in tally.items()) + f" ({time.time() - t_g:.0f}s)", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
