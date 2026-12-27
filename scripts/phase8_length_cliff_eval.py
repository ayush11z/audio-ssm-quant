#!/usr/bin/env python
"""Phase 8, experiment 1: where does AuM's full-precision accuracy collapse
between 1s and 20s, and is it length or the noise padding?

Same 140 class-balanced native clips as Phase 4 (the native rows of
results/phase1_eval_manifest.json), at lengths 2/3/5/10/20s x positions
start/middle/end x paddings {noise, fbankpad} (see
src/ssmquant/data/length_variants.py), plus a native 128-frame row per
clip as the same-clip baseline. Full precision only -- this run decides
which lengths the quantization grid is worth running at.

Per-clip rows are appended + flushed as they are produced, so a dead box
loses at most the clip in flight (the 3pc full-precision rows were lost
once before; see DECISIONS.md 2026-10-07).

Usage (from the repo root, inside the AuM env for --model aum):
    python scripts/phase8_length_cliff_eval.py --model ast
    python scripts/phase8_length_cliff_eval.py --model aum
    # smoke test: --limit 4 --lengths 2 --out results/phase8_smoke_{model}.jsonl
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from ssmquant.data.length_variants import (  # noqa: E402
    PADDINGS, POSITIONS, SR, fbank_pad, frames_for_seconds, item_seed, noise_waveform,
)

AUM_DIR = PROJECT_ROOT / "third_party" / "Audio-Mamba-AuM"
RAW = PROJECT_ROOT / "data" / "raw" / "SpeechCommands" / "speech_commands_v0.02"
MANIFEST = PROJECT_ROOT / "results" / "phase1_eval_manifest.json"
LABEL_CSV = AUM_DIR / "exps" / "speechcommands" / "data" / "speechcommands_class_labels_indices.csv"
NUM_MEL_BINS = 128
NATIVE_FRAMES = 128
DEFAULT_LENGTHS = [2, 3, 5, 10, 20]


def raw_fbank(waveform: np.ndarray) -> torch.Tensor:
    """Un-normalized log-mel, identical settings to Phases 1/3/4."""
    import torchaudio
    w = torch.from_numpy(waveform).float().unsqueeze(0)
    w = w - w.mean()
    return torchaudio.compliance.kaldi.fbank(
        w, htk_compat=True, sample_frequency=SR, use_energy=False,
        window_type="hanning", num_mel_bins=NUM_MEL_BINS, dither=0.0, frame_shift=10,
    )


def pad_or_crop(fb: torch.Tensor, n: int) -> torch.Tensor:
    if fb.shape[0] < n:
        return F.pad(fb, (0, 0, 0, n - fb.shape[0]))
    return fb[:n]


def load_bg_tracks():
    tracks = []
    for p in sorted((RAW / "_background_noise_").glob("*.wav")):
        a, sr = sf.read(p, dtype="float32")
        assert sr == SR
        tracks.append(a)
    assert tracks
    return tracks


# ---------------------------------------------------------------- models
class AST:
    def __init__(self, device):
        from transformers import ASTFeatureExtractor, ASTForAudioClassification
        ckpt = "MIT/ast-finetuned-speech-commands-v2"
        self.model = ASTForAudioClassification.from_pretrained(ckpt).to(device).eval()
        ext = ASTFeatureExtractor.from_pretrained(ckpt)
        self.mean, self.std = ext.mean, ext.std
        c = self.model.config
        self.patch, self.fs, self.ts = c.patch_size, c.frequency_stride, c.time_stride
        self.freq_dim = (NUM_MEL_BINS - self.patch) // self.fs + 1
        self.base_time = (c.max_length - self.patch) // self.ts + 1
        self.base_pos = self.model.audio_spectrogram_transformer.embeddings.position_embeddings.data.clone()
        self.id2label = {int(k): v for k, v in c.id2label.items()}
        self.device = device
        self._frames = None

    def set_frames(self, n_frames):
        if n_frames == self._frames:
            return
        t = (n_frames - self.patch) // self.ts + 1
        pos = self.base_pos
        if t != self.base_time:  # same bicubic time-axis interpolation as Phase 1
            h = pos.shape[-1]
            grid = pos[:, 2:].reshape(1, self.freq_dim, self.base_time, h).permute(0, 3, 1, 2)
            grid = F.interpolate(grid, size=(self.freq_dim, t), mode="bicubic", align_corners=False)
            pos = torch.cat([pos[:, :2], grid.permute(0, 2, 3, 1).reshape(1, self.freq_dim * t, h)], 1)
        self.model.audio_spectrogram_transformer.embeddings.position_embeddings = torch.nn.Parameter(pos.to(self.device))
        self._frames = n_frames

    @torch.no_grad()
    def predict(self, fb):
        self.set_frames(fb.shape[0])
        x = ((fb - self.mean) / (self.std * 2)).unsqueeze(0).to(self.device)
        logits = self.model.classifier(self.model.audio_spectrogram_transformer(x).pooler_output)
        return self.id2label[int(logits.argmax(-1))]


class AuM:
    MEAN, STD = -6.845978, 5.5654526  # AuM's speechcommands eval stats (Phase 1)

    def __init__(self, device):
        os.chdir(AUM_DIR)  # AuM's code and checkpoint path are relative to its repo
        sys.path.insert(0, str(AUM_DIR))
        import src.models as aum_models
        self._models = aum_models
        with open(LABEL_CSV) as f:
            self.idx2word = {int(r["index"]): r["display_name"].strip('"') for r in csv.DictReader(f)}
        self.device = device
        self._frames, self.model = None, None

    def set_frames(self, n_frames):
        if n_frames == self._frames:
            return
        self.model = None
        torch.cuda.empty_cache()
        self.model = self._models.AudioMamba(
            spectrogram_size=(NUM_MEL_BINS, n_frames), patch_size=(16, 16), strides=(16, 16),
            embed_dim=768, num_classes=len(self.idx2word), imagenet_pretrain=False,
            imagenet_pretrain_path=None, aum_pretrain=True,
            aum_pretrain_path=getattr(self, "CKPT", None) or "exps/speechcommands/models/aum-base_audioset-spc_v2.pth",
            bimamba_type="v1",
        ).to(self.device).eval()
        self._frames = n_frames

    @torch.no_grad()
    def predict(self, fb):
        self.set_frames(fb.shape[0])
        x = ((fb - self.MEAN) / (self.STD * 2)).unsqueeze(0).to(self.device)
        return self.idx2word[int(self.model(x).argmax(-1))]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ast", "aum"], required=True)
    ap.add_argument("--lengths", type=float, nargs="+", default=DEFAULT_LENGTHS)
    ap.add_argument("--paddings", nargs="+", default=list(PADDINGS), choices=PADDINGS)
    ap.add_argument("--limit", type=int, default=None, help="first N clips only (smoke test)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = Path(args.out or PROJECT_ROOT / "results" / f"phase8_{args.model}_length_cliff_fp.jsonl")
    out = out if out.is_absolute() else PROJECT_ROOT / out
    native = [m for m in json.load(open(MANIFEST))["data"] if m["length_sec"] == "native"]
    assert len(native) == 140, f"expected Phase 4's 140 native clips, got {len(native)}"
    native = native[:args.limit] if args.limit else native

    done = set()
    if out.exists():  # resume: skip rows already written
        for line in open(out):
            r = json.loads(line)
            done.add((r["source_clip"], r["length_sec"], r["padding"], r["position"]))
        print(f"resuming: {len(done)} rows already in {out}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AST(device) if args.model == "ast" else AuM(device)
    bg = load_bg_tracks()

    clips = []
    for m in native:
        a, sr = sf.read(RAW / m["source_clip"], dtype="float32")
        assert sr == SR
        clips.append((m, a, raw_fbank(a)))

    # (length, padding, position) conditions; native first. Grouped by
    # length so AuM rebuilds its model once per frame count.
    conds = [("native", None, None)] + [
        (L, p, pos) for L in args.lengths for p in args.paddings for pos in POSITIONS]

    with open(out, "a") as f:
        for L, pad, pos in conds:
            t0, correct, n = time.time(), 0, 0
            for m, audio, fb_native in clips:
                key = (m["source_clip"], L, pad, pos)
                if key in done:
                    continue
                if L == "native":
                    fb = pad_or_crop(fb_native, NATIVE_FRAMES)
                elif pad == "noise":
                    wav = noise_waveform(audio, L, pos, bg, item_seed(m["source_clip"], L, pos))
                    fb = raw_fbank(wav)
                else:
                    fb = fbank_pad(fb_native, frames_for_seconds(L), pos)
                pred = model.predict(fb)
                ok = pred == m["word"]
                correct += ok
                n += 1
                f.write(json.dumps({
                    "model": args.model, "condition": "fp", "source_clip": m["source_clip"],
                    "length_sec": L, "padding": pad, "position": pos, "frames": int(fb.shape[0]),
                    "true_word": m["word"], "pred_word": pred, "correct": bool(ok),
                }) + "\n")
                f.flush()
            if n:
                print(f"{args.model} L={L} pad={pad} pos={pos} n={n} acc={correct / n:.4f} "
                      f"({time.time() - t0:.1f}s)", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
