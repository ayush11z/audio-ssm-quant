#!/usr/bin/env python
"""Phase 8, step 2: does standard Linear-layer PTQ hurt AuM more than AST
at the lengths where AuM still has accuracy (2/3/5s, picked by the rule
pre-registered in DECISIONS.md 2026-12-21 from step 1's results)?

Same 140 clips, same in-memory inputs as step 1 (scripts/
phase8_length_cliff_eval.py: noise vs fbankpad, start/middle/end, noise
seeded per item so inputs are bit-identical across runs), plus native.
Conditions = Phase 3's grid, re-run here so every condition, FP
included, has per-clip rows on identical inputs from one job:

  fp, w8a16, w4a16, w8a8_per_token, w8a8_per_tensor (calibration seed 0)

Quantization code paths are exactly Phase 3's (src/ssmquant/quant/apply.py
for AST and AuM's head; src/ssmquant/models/aum_quantized_mamba.py's
gate-validated custom forward for AuM's Mamba blocks), with per-tensor
scales calibrated once at native length and reused unchanged at every
length -- also as in Phase 3.

Pre-registered test (DECISIONS.md): per length, (AuM FP - AuM Q) -
(AST FP - AST Q), paired on clip, bootstrapped over source clips.

    python scripts/phase8_quant_length_eval.py --model ast
    python scripts/phase8_quant_length_eval.py --model aum
"""
import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8_length_cliff_eval import (  # noqa: E402
    AST, AuM, MANIFEST, NATIVE_FRAMES, PROJECT_ROOT, RAW, SR,
    load_bg_tracks, pad_or_crop, raw_fbank,
)
from ssmquant.data.length_variants import (  # noqa: E402
    PADDINGS, POSITIONS, fbank_pad, frames_for_seconds, item_seed, noise_waveform,
)
from ssmquant.quant import (  # noqa: E402
    ActivationFakeQuantHooks, calibrate_activation_scales, quantize_linear_weights_,
)

W8 = {"bits": 8, "granularity": "per_channel", "symmetric": True}
W4 = {"bits": 4, "granularity": "per_channel", "symmetric": True}
A8T = {"bits": 8, "granularity": "per_tensor", "symmetric": True}
A8K = {"bits": 8, "granularity": "per_token", "symmetric": True}
ANONE = {"bits": None}
CONDITIONS = {
    "fp": (None, ANONE),
    "w8a16": (W8, ANONE),
    "w4a16": (W4, ANONE),
    "w8a8_per_token": (W8, A8K),
    "w8a8_per_tensor": (W8, A8T),
}
CALIB_SEED = 0


def calibration_fbanks():
    recs = json.load(open(PROJECT_ROOT / "results" / f"phase3_calibration_seed{CALIB_SEED}.json"))
    out = []
    for r in recs:
        a, sr = sf.read(PROJECT_ROOT / r["wav"], dtype="float32")
        assert sr == SR
        out.append(pad_or_crop(raw_fbank(a), NATIVE_FRAMES))
    return out


class ASTQ(AST):
    def __init__(self, device, cond, calib):
        super().__init__(device)
        w, a = CONDITIONS[cond]
        self.hooks = None
        if w is None:
            return
        quantize_linear_weights_(self.model, w)
        scales = None
        if a.get("granularity") == "per_tensor":
            self.set_frames(NATIVE_FRAMES)
            xs = [((fb - self.mean) / (self.std * 2)).unsqueeze(0).to(device) for fb in calib]
            scales = calibrate_activation_scales(
                self.model, xs, bits=a["bits"],
                forward_fn=lambda m, x: m.classifier(m.audio_spectrogram_transformer(x).pooler_output))
        self.hooks = ActivationFakeQuantHooks(self.model, a, calibration_scales=scales).__enter__()


class AuMQ(AuM):
    def __init__(self, device, cond, calib):
        super().__init__(device)
        from ssmquant.models import (
            apply_bimamba_v1_scales_by_index, calibrate_bimamba_v1_scales_by_index,
            patch_model_for_quantized_forward, unpatch_model,
        )
        self._apply, self._patch, self._unpatch = (
            apply_bimamba_v1_scales_by_index, patch_model_for_quantized_forward, unpatch_model)
        self.w, self.a = CONDITIONS[cond]
        self.mamba_scales_by_index = self.head_scale = None
        self._patched = self._hooks = None
        if self.w is not None and self.a.get("granularity") == "per_tensor":
            # Calibrate once on a native-length model, as Phase 3 did.
            super().set_frames(NATIVE_FRAMES)
            quantize_linear_weights_(self.model, self.w)
            xs = [((fb - self.MEAN) / (self.STD * 2)).unsqueeze(0).to(device) for fb in calib]
            self.mamba_scales_by_index = calibrate_bimamba_v1_scales_by_index(self.model, xs, bits=self.a["bits"])
            head = calibrate_activation_scales(self.model, xs, bits=self.a["bits"])
            assert len(head) == 1, f"expected only the head as an nn.Linear, got {len(head)}"
            self.head_scale = next(iter(head.values()))
            self._frames = None  # force a fresh, un-quantized rebuild below

    def set_frames(self, n_frames):
        if n_frames == self._frames:
            return
        if self._hooks is not None:
            self._hooks.__exit__(None, None, None)
            self._unpatch(self._patched)
            self._hooks = self._patched = None
        super().set_frames(n_frames)
        if self.w is None:
            return  # fp: AuM's own fused forward, identical to step 1
        quantize_linear_weights_(self.model, self.w)
        ms = (self._apply(self.model, self.mamba_scales_by_index)
              if self.mamba_scales_by_index is not None else None)
        self._patched = self._patch(self.model, self.w, self.a, calibration_scales=ms)
        hs = {self.model.head: self.head_scale} if self.head_scale is not None else None
        self._hooks = ActivationFakeQuantHooks(self.model, self.a, calibration_scales=hs).__enter__()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ast", "aum"], required=True)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--lengths", type=float, nargs="+", default=[2, 3, 5])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    lengths = [int(L) if float(L).is_integer() else L for L in args.lengths]

    out = Path(args.out or PROJECT_ROOT / "results" / f"phase8_{args.model}_quant_length.jsonl")
    out = out if out.is_absolute() else PROJECT_ROOT / out
    native = [m for m in json.load(open(MANIFEST))["data"] if m["length_sec"] == "native"]
    assert len(native) == 140
    native = native[:args.limit] if args.limit else native

    done = set()
    if out.exists():
        for line in open(out):
            r = json.loads(line)
            done.add((r["condition"], r["source_clip"], r["length_sec"], r["padding"], r["position"]))
        print(f"resuming: {len(done)} rows already in {out}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bg = load_bg_tracks()
    calib = calibration_fbanks()
    clips = []
    for m in native:
        a, sr = sf.read(RAW / m["source_clip"], dtype="float32")
        clips.append((m, a, raw_fbank(a)))

    # Build every input once; identical across conditions.
    conds = [("native", None, None)] + [(L, p, pos) for L in lengths for p in PADDINGS for pos in POSITIONS]
    inputs = {}
    for L, pad, pos in conds:
        for m, audio, fbn in clips:
            if L == "native":
                fb = pad_or_crop(fbn, NATIVE_FRAMES)
            elif pad == "noise":
                fb = raw_fbank(noise_waveform(audio, L, pos, bg, item_seed(m["source_clip"], L, pos)))
            else:
                fb = fbank_pad(fbn, frames_for_seconds(L), pos)
            inputs[(m["source_clip"], L, pad, pos)] = fb
    print(f"built {len(inputs)} inputs", flush=True)

    Model = ASTQ if args.model == "ast" else AuMQ
    with open(out, "a") as f:
        for cond in args.conditions:
            t_c = time.time()
            model = Model(device, cond, calib)
            for L, pad, pos in conds:
                t0, correct, n = time.time(), 0, 0
                for m, _, _ in clips:
                    key = (m["source_clip"], L, pad, pos)
                    if (cond,) + key in done:
                        continue
                    pred = model.predict(inputs[key])
                    ok = pred == m["word"]
                    correct += ok
                    n += 1
                    f.write(json.dumps({
                        "model": args.model, "condition": cond, "calib_seed": CALIB_SEED,
                        "source_clip": m["source_clip"], "length_sec": L, "padding": pad,
                        "position": pos, "true_word": m["word"], "pred_word": pred, "correct": bool(ok),
                    }) + "\n")
                    f.flush()
                if n:
                    print(f"{args.model} {cond} L={L} pad={pad} pos={pos} n={n} acc={correct / n:.4f} "
                          f"({time.time() - t0:.1f}s)", flush=True)
            del model
            torch.cuda.empty_cache()
            print(f"=== {cond} done in {time.time() - t_c:.0f}s", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
