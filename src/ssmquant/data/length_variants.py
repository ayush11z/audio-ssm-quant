"""Phase 8: build length-extended inputs in memory, two ways.

Phase 1 only ever extended a clip by splicing it into the dataset's
background noise, so "longer" and "noisier" were confounded: every
extended clip is ~95%+ noise, while every native clip has none. Phase 8
separates them with two padding modes at the same total length:

  - "noise":    waveform-domain splice into Speech Commands' own
                _background_noise_ tracks, same recipe as
                scripts/phase1_build_length_extended_dataset.py.
  - "fbankpad": the native clip's own log-mel frames placed inside a block
                of zero frames (pre-normalization), i.e. the exact padding
                both checkpoints saw during training (each pads ~98 native
                frames to 128 with zeros in the fbank domain). Longer, but
                with no new acoustic content at all.

Everything here is pure numpy/torch (no torchaudio), so it is unit-tested
locally; the fbank itself is computed by the eval script on the GPU box.
Noise is drawn from a per-item seeded RNG (crc32 of the item key), so a
re-run reproduces the same waveform without shipping any new .wav files.
"""
from __future__ import annotations

import zlib

import numpy as np
import torch

SR = 16000
BACKGROUND_SCALE = 0.1  # same as Phase 1
POSITIONS = ("start", "middle", "end")
PADDINGS = ("noise", "fbankpad")

# torchaudio.compliance.kaldi.fbank defaults used throughout this project:
# 25ms window (400 samples), 10ms shift (160 samples), snip_edges=True.
_WIN = 400
_HOP = 160


def frames_for_samples(n_samples: int) -> int:
    """Frame count kaldi.fbank produces for a waveform of n_samples."""
    if n_samples < _WIN:
        return 0
    return 1 + (n_samples - _WIN) // _HOP


def frames_for_seconds(length_sec: float) -> int:
    return frames_for_samples(int(round(length_sec * SR)))


def offset_for(total: int, inner: int, position: str) -> int:
    """Where an `inner`-long segment starts inside a `total`-long one.
    Same start/middle/end rule as Phase 1's builder."""
    if inner > total:
        raise ValueError(f"inner length {inner} exceeds total {total}")
    if position == "start":
        return 0
    if position == "end":
        return total - inner
    if position == "middle":
        return (total - inner) // 2
    raise ValueError(position)


def item_seed(*key) -> int:
    return zlib.crc32("|".join(str(k) for k in key).encode())


def noise_waveform(clip: np.ndarray, length_sec: float, position: str,
                   bg_tracks: list[np.ndarray], seed: int) -> np.ndarray:
    """Splice `clip` into background noise; mirrors Phase 1's embed_clip
    (random track, random crop/tile, 0.1 scale, ~10ms crossfade, clip at
    native energy, not additively mixed)."""
    rng = np.random.default_rng(seed)
    total_n = int(round(length_sec * SR))
    clip_n = len(clip)

    track = bg_tracks[rng.integers(len(bg_tracks))]
    if len(track) < total_n:
        track = np.tile(track, total_n // len(track) + 1)
    start = int(rng.integers(len(track) - total_n + 1))
    out = (track[start:start + total_n] * BACKGROUND_SCALE).astype(np.float32)

    offset = offset_for(total_n, clip_n, position)
    segment = clip.astype(np.float32).copy()
    fade_n = min(160, clip_n // 4)
    if fade_n > 0:
        fi = np.linspace(0, 1, fade_n, dtype=np.float32)
        fo = fi[::-1]
        segment[:fade_n] = segment[:fade_n] * fi + out[offset:offset + fade_n] * (1 - fi)
        segment[-fade_n:] = segment[-fade_n:] * fo + out[offset + clip_n - fade_n:offset + clip_n] * (1 - fo)
    out[offset:offset + clip_n] = segment
    return out


def fbank_pad(native_fbank: torch.Tensor, total_frames: int, position: str) -> torch.Tensor:
    """Place an un-normalized (n_frames, n_mels) fbank inside zero frames.
    Zero is the value both training pipelines pad with before mean/std
    normalization, so the padded region is in-distribution padding."""
    n, m = native_fbank.shape
    out = native_fbank.new_zeros(total_frames, m)
    off = offset_for(total_frames, n, position)
    out[off:off + n] = native_fbank
    return out
