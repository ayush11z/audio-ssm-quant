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
import os
import sys
import time
from pathlib import Path

if os.environ.get("PHASE8_DETERMINISTIC"):
    # Must be set before CUDA initializes. See DECISIONS.md 2026-12-23:
    # AuM's quantized path was bit-stable within a process but not across.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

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
    # Step 4 (DECISIONS.md 2026-12-25). Same W8 weights + 8-bit per-tensor
    # activations, but:
    #  - _dynamic: each activation's scale is its own abs-max, computed per
    #    forward call (per input) instead of the calibrated static scale.
    #  - _only_<slot>: static calibrated per-tensor activation quantization
    #    at ONE of AuM's activation entry points; every other activation
    #    stays full precision. Slots: AuM's four Mamba-block entry points
    #    (src/ssmquant/models/aum_quantized_mamba.py SLOT_NAMES) + the head.
    "w8a8_per_tensor_dynamic": (W8, A8T),
}
SLOTS = ("in_proj", "x_proj", "dt_proj", "out_proj", "head")
for _s in SLOTS:
    CONDITIONS[f"w8a8_per_tensor_only_{_s}"] = (W8, A8T)
    CONDITIONS[f"w8a8_per_tensor_without_{_s}"] = (W8, A8T)  # leave-one-out
# Step 5 (DECISIONS.md 2026-12-25, mechanism + fix), AuM only:
#  - _only_out_proj_p999/_p9999: static out_proj-input scale from the 99.9th /
#    99.99th percentile of |x| over the calibration set instead of its max.
#  - _dynout: every activation static per-tensor except out_proj's input,
#    which gets a per-input (dynamic) per-tensor scale.
#  - _p999out/_p9999out: every activation static, out_proj's from the percentile.
for _c in ("only_out_proj_p999", "only_out_proj_p9999", "dynout", "p999out", "p9999out"):
    CONDITIONS[f"w8a8_per_tensor_{_c}"] = (W8, A8T)


def cond_mode(cond):
    """(dyn_slots, active_slots, oproj_percentile) for a condition.
    dyn_slots: slots whose static scale is replaced by a per-input one;
    active_slots None = all; oproj_percentile None = max calibration."""
    c = cond[len("w8a8_per_tensor_"):] if cond.startswith("w8a8_per_tensor_") else ""
    pct = None
    if c in ("p999out", "p9999out"):
        return set(), None, {"p999out": 99.9, "p9999out": 99.99}[c]
    for tag, p in (("_p9999", 99.99), ("_p999", 99.9)):
        if c.endswith(tag):
            pct, c = p, c[: -len(tag)]
            break
    if c == "dynamic":
        return set(SLOTS), None, None
    if c == "dynout":
        return {"out_proj"}, None, None
    if c.startswith("only_"):
        return set(), {c[len("only_"):]}, pct
    if c.startswith("without_"):
        return set(), set(SLOTS) - {c[len("without_"):]}, pct
    return set(), None, pct


def calibration_fbanks(seed=0, length=None, padding=None, bg=None):
    """Phase 3's 256-clip calibration set for `seed`. length=None: native
    (padded to 128 frames, as in Phase 3). Otherwise each clip is extended
    to `length` with `padding` exactly like the eval inputs, positions
    cycling start/middle/end -- the "length-matched calibration" variant."""
    recs = json.load(open(PROJECT_ROOT / "results" / f"phase3_calibration_seed{seed}.json"))
    out = []
    for i, r in enumerate(recs):
        a, sr = sf.read(PROJECT_ROOT / r["wav"], dtype="float32")
        assert sr == SR
        fbn = raw_fbank(a)
        if length is None:
            out.append(pad_or_crop(fbn, NATIVE_FRAMES))
            continue
        pos = POSITIONS[i % 3]
        if padding == "noise":
            out.append(raw_fbank(noise_waveform(a, length, pos, bg, item_seed("calib", r["wav"], length, pos))))
        else:
            out.append(fbank_pad(fbn, frames_for_seconds(length), pos))
    return out


# ---- clipping instrumentation: wraps the fake_quantize both quantization
# paths call, counting activation elements that fall outside a static
# per-tensor scale's range. Only active when STATS is not None.
import ssmquant.models.aum_quantized_mamba as _aqm  # noqa: E402
import ssmquant.quant.apply as _apply  # noqa: E402

STATS = None
DYN_SLOTS = set()      # step 4/5: slots whose calibrated scale is replaced by the tensor's own abs-max
ACTIVE_SLOTS = None    # step 4: None = quantize every activation; else only these slots
CUR_SLOT = None        # set while AuM's Mamba core is quantizing one of its four slots
CUR_LAYER = None       # step 5: index of the Mamba block being run (set by _slot_core)
LAYER_OF = {}          # id(mamba module) -> block index, refreshed whenever AuM rebuilds
PCT_COLLECT = None     # step 5: {layer: [|x| subsamples]} for out_proj during calibration
MAMBA_SLOTS = ("in_proj", "x_proj", "dt_proj", "out_proj")
_orig_fq = _apply.fake_quantize
_orig_core = _aqm._bimamba_v1_forward_core


def _slot_core(mamba, hidden_states, q):
    # Tags each of the four Mamba-block activation entry points with its
    # slot name so _counting_fq knows which one it is quantizing. Any
    # activation fake_quantize call outside this (AuM's head hook, every
    # AST Linear) is "head" / unslotted.
    global CUR_LAYER
    CUR_LAYER = LAYER_OF.get(id(mamba))

    def q_tagged(x, dim, slot):
        global CUR_SLOT
        if PCT_COLLECT is not None and slot == "out_proj":
            a = x.detach().abs().flatten().float()
            PCT_COLLECT.setdefault(CUR_LAYER, []).append(a[:: max(1, a.numel() // 20000)].cpu())
        CUR_SLOT = slot
        try:
            return q(x, dim=dim, slot=slot)
        finally:
            CUR_SLOT = None
    return _orig_core(mamba, hidden_states, q_tagged)


def _counting_fq(x, bits, granularity="per_tensor", dim=0, symmetric=True, scale=None):
    # Only activation quantization comes through here: weights go through
    # fake_quant.fake_quantize via fake_quantize_from_spec, not this name.
    slot = CUR_SLOT or "head"
    if (STATS is not None and "layers" in STATS and bits and granularity == "per_tensor"
            and scale is not None and slot in MAMBA_SLOTS):
        # Step 5: per-layer range and error at this entry point, whether or
        # not it is quantized in this condition. ratio = this input's abs-max
        # over the calibrated range; err = ||Q(x) - x|| / ||x|| with the
        # calibrated scale vs with x's own (dynamic) scale.
        xd = x.detach().float()
        qmax = 2 ** (bits - 1) - 1
        sc = torch.as_tensor(scale, device=x.device).float()
        nx = xd.norm().clamp(min=1e-12)
        es = float((_orig_fq(xd, bits, scale=sc) - xd).norm() / nx)
        ed = float((_orig_fq(xd, bits) - xd).norm() / nx)
        ratio = float(xd.abs().max() / (sc * qmax))
        STATS["layers"].setdefault(slot, {})[CUR_LAYER] = [round(ratio, 4), round(es, 5), round(ed, 5)]
    if ACTIVE_SLOTS is not None and slot not in ACTIVE_SLOTS:
        return x
    if slot in DYN_SLOTS and granularity == "per_tensor":
        scale = None  # fake_quantize computes it from x itself
        if STATS is not None:
            STATS["calls"] += 1
            STATS["dyn_overrides"] += 1
            STATS["by_slot"].setdefault(slot, [0, 0, 0.0])[0] += x.numel()
    if STATS is not None and bits and granularity == "per_tensor" and scale is not None:
        qmax = 2 ** (bits - 1) - 1
        r = (x.detach().abs() / (torch.as_tensor(scale, device=x.device) * qmax)).float()
        clipped = (r > 1 + 0.5 / qmax)
        n, c = x.numel(), int(clipped.sum())
        STATS["n"] += n
        STATS["clipped"] += c
        STATS["calls"] += 1
        STATS["calls_clipping"] += int(c > 0)
        STATS["max_ratio"] = max(STATS["max_ratio"], float(r.max()))
        bs = STATS["by_slot"].setdefault(slot, [0, 0, 0.0])
        bs[0] += n
        bs[1] += c
        bs[2] = max(bs[2], float(r.max()))
    return _orig_fq(x, bits, granularity=granularity, dim=dim, symmetric=symmetric, scale=scale)


_apply.fake_quantize = _counting_fq
_aqm.fake_quantize = _counting_fq
_aqm._bimamba_v1_forward_core = _slot_core


def new_stats():
    return {"n": 0, "clipped": 0, "calls": 0, "calls_clipping": 0, "max_ratio": 0.0, "by_slot": {}, "dyn_overrides": 0}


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
            self.set_frames(calib[0].shape[0])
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
            # Calibrate on a model built at the calibration inputs' length
            # (native, as in Phase 3, unless length-matched calibration).
            global PCT_COLLECT, LAYER_OF
            super().set_frames(calib[0].shape[0])
            LAYER_OF = {id(m): i for i, m in enumerate(_aqm._iter_bimamba_v1_modules(self.model))}
            quantize_linear_weights_(self.model, self.w)
            xs = [((fb - self.MEAN) / (self.STD * 2)).unsqueeze(0).to(device) for fb in calib]
            pct = cond_mode(cond)[2]
            PCT_COLLECT = {} if pct is not None else None
            try:
                self.mamba_scales_by_index = calibrate_bimamba_v1_scales_by_index(
                    self.model, xs, bits=self.a["bits"])
                if pct is not None:
                    qmax = 2 ** (self.a["bits"] - 1) - 1
                    assert sorted(PCT_COLLECT) == list(range(len(self.mamba_scales_by_index)))
                    for i, d in enumerate(self.mamba_scales_by_index):
                        v = torch.quantile(torch.cat(PCT_COLLECT[i]), pct / 100)
                        d["out_proj"] = (v.clamp(min=1e-8) / qmax).to(d["out_proj"].device)
            finally:
                PCT_COLLECT = None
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
        global LAYER_OF
        super().set_frames(n_frames)
        LAYER_OF = {id(m): i for i, m in enumerate(_aqm._iter_bimamba_v1_modules(self.model))}
        if self.w is None:
            return  # fp: AuM's own fused forward, identical to step 1
        quantize_linear_weights_(self.model, self.w)
        ms = (self._apply(self.model, self.mamba_scales_by_index)
              if self.mamba_scales_by_index is not None else None)
        self._patched = self._patch(self.model, self.w, self.a, calibration_scales=ms)
        hs = {self.model.head: self.head_scale} if self.head_scale is not None else None
        self._hooks = ActivationFakeQuantHooks(self.model, self.a, calibration_scales=hs).__enter__()


def main():
    global STATS, DYN_SLOTS, ACTIVE_SLOTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ast", "aum"], required=True)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--lengths", type=float, nargs="+", default=[2, 3, 5])
    ap.add_argument("--calib-seeds", type=int, nargs="+", default=[0],
                    help="calibration seeds for per-tensor conditions")
    ap.add_argument("--length-matched-calib", action="store_true",
                    help="per-tensor conditions: calibrate separately at each (length, padding) "
                         "on calibration clips built the same way as the eval inputs")
    ap.add_argument("--clip-stats", action="store_true",
                    help="record per-item activation clipping stats for per-tensor conditions")
    ap.add_argument("--layer-stats", action="store_true",
                    help="step 5: record per-layer range ratio and static/dynamic quantization error "
                         "at every Mamba-block entry point (needs per-tensor calibrated scales)")
    ap.add_argument("--manifest", default=None,
                    help="eval clips (default: the 140 Phase 1 clips); step 4 uses results/phase8_confirm_manifest.json")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt", default=None,
                    help="step 8: absolute path of another Fo-Bi base AuM checkpoint (default: base AudioSet SPC)")
    args = ap.parse_args()
    if args.ckpt:
        AuM.CKPT = args.ckpt
    lengths = [int(L) if float(L).is_integer() else L for L in args.lengths]

    out = Path(args.out or PROJECT_ROOT / "results" / f"phase8_{args.model}_quant_length.jsonl")
    out = out if out.is_absolute() else PROJECT_ROOT / out
    manifest = Path(args.manifest) if args.manifest else MANIFEST
    manifest = manifest if manifest.is_absolute() else PROJECT_ROOT / manifest
    native = [m for m in json.load(open(manifest))["data"] if m["length_sec"] == "native"]
    assert len(native) == (140 if manifest == MANIFEST else len({m["source_clip"] for m in native}))
    if args.model == "ast":
        bad = [c for c in args.conditions if c.startswith(("w8a8_per_tensor_only_", "w8a8_per_tensor_without_"))]
        assert not bad, f"slot-isolation conditions are AuM-only: {bad}"
    native = native[:args.limit] if args.limit else native

    done = set()
    if out.exists():
        for line in open(out):
            r = json.loads(line)
            done.add((r["condition"], r.get("calib_seed"), r.get("calib_length"),
                      r["source_clip"], r["length_sec"], r["padding"], r["position"]))
        print(f"resuming: {len(done)} rows already in {out}")

    if os.environ.get("PHASE8_DETERMINISTIC"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        print("deterministic mode on", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bg = load_bg_tracks()
    clips = []
    for m in native:
        a, sr = sf.read(RAW / m["source_clip"], dtype="float32")
        clips.append((m, a, raw_fbank(a)))

    # Build every input once; identical across conditions (and to step 1).
    groups = [("native", None)] + [(L, p) for L in lengths for p in PADDINGS]
    inputs = {}
    for L, pad in groups:
        for pos in ([None] if L == "native" else POSITIONS):
            for m, audio, fbn in clips:
                if L == "native":
                    fb = pad_or_crop(fbn, NATIVE_FRAMES)
                elif pad == "noise":
                    fb = raw_fbank(noise_waveform(audio, L, pos, bg, item_seed(m["source_clip"], L, pos)))
                else:
                    fb = fbank_pad(fbn, frames_for_seconds(L), pos)
                inputs[(m["source_clip"], L, pad, pos)] = fb
    print(f"built {len(inputs)} inputs", flush=True)

    # A "run" = one model instance with one calibration, evaluated on some groups.
    runs = []
    for cond in args.conditions:
        per_tensor = CONDITIONS[cond][1].get("granularity") == "per_tensor"
        dynamic = cond_mode(cond)[0] == set(SLOTS)
        # dynamic never reads its calibrated scales (AuM's patched forward
        # still demands some; seed 0's are passed and ignored): one run, seed None.
        for seed in ([None] if dynamic else args.calib_seeds if per_tensor else [None]):
            if per_tensor and args.length_matched_calib:
                for L, pad in groups:
                    runs.append((cond, seed, (L, pad), [(L, pad)]))
            else:
                runs.append((cond, seed, ("native", None) if per_tensor else None, groups))

    Model = ASTQ if args.model == "ast" else AuMQ
    with open(out, "a") as f:
        for cond, seed, cal, run_groups in runs:
            calib_length = None if cal is None else ("native" if cal[0] == "native" else f"{cal[0]}_{cal[1]}")
            todo = [(L, pad) for L, pad in run_groups
                    if any((cond, seed, calib_length, m["source_clip"], L, pad, pos) not in done
                           for m, _, _ in clips for pos in ([None] if L == "native" else POSITIONS))]
            if not todo:
                continue
            t_c = time.time()
            calib = None
            if cal is not None:
                cs = 0 if seed is None else seed
                calib = (calibration_fbanks(cs) if cal[0] == "native"
                         else calibration_fbanks(cs, cal[0], cal[1], bg))
            DYN_SLOTS, ACTIVE_SLOTS = set(), None
            model = Model(device, cond, calib)
            DYN_SLOTS, ACTIVE_SLOTS, _ = cond_mode(cond)
            record_clip = (args.clip_stats or args.layer_stats) and cal is not None
            for L, pad in todo:
                for pos in ([None] if L == "native" else POSITIONS):
                    t0, correct, n = time.time(), 0, 0
                    for m, _, _ in clips:
                        key = (m["source_clip"], L, pad, pos)
                        if (cond, seed, calib_length) + key in done:
                            continue
                        STATS = new_stats() if record_clip else None
                        if STATS is not None and args.layer_stats:
                            STATS["layers"] = {}
                        pred = model.predict(inputs[key])
                        st, STATS = STATS, None
                        ok = pred == m["word"]
                        correct += ok
                        n += 1
                        row = {
                            "model": args.model, "condition": cond, "calib_seed": seed,
                            "calib_length": calib_length,
                            "source_clip": m["source_clip"], "length_sec": L, "padding": pad,
                            "position": pos, "true_word": m["word"], "pred_word": pred, "correct": bool(ok),
                        }
                        if st is not None:
                            row.update({
                                "clip_frac": st["clipped"] / max(st["n"], 1),
                                "calls_clipping_frac": st["calls_clipping"] / max(st["calls"], 1),
                                "max_ratio": st["max_ratio"], "n_quant_calls": st["calls"],
                                "n_dyn_overrides": st["dyn_overrides"],
                                **({"layers": st["layers"]} if "layers" in st else {}),
                                "clip_by_slot": {k: {"frac": v[1] / max(v[0], 1), "max_ratio": v[2]}
                                                 for k, v in st["by_slot"].items()},
                            })
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                    if n:
                        print(f"{args.model} {cond} seed={seed} cal={calib_length} L={L} pad={pad} pos={pos} "
                              f"n={n} acc={correct / n:.4f} ({time.time() - t0:.1f}s)", flush=True)
            del model
            torch.cuda.empty_cache()
            print(f"=== {cond} seed={seed} cal={calib_length} done in {time.time() - t_c:.0f}s", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
