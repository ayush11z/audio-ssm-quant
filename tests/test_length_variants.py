"""Phase 8 gate: in-memory length variants (src/ssmquant/data/length_variants.py)."""
import numpy as np
import pytest
import torch

from ssmquant.data.length_variants import (
    SR, fbank_pad, frames_for_seconds, item_seed, noise_waveform, offset_for,
)


def test_frame_count_matches_phase1_logs():
    # Phase 1's AST log: 20s -> 1998 frames, 160s -> 15998 frames.
    assert frames_for_seconds(20) == 1998
    assert frames_for_seconds(160) == 15998
    assert frames_for_seconds(1) == 98  # native ~1s clips


@pytest.mark.parametrize("pos,expected", [("start", 0), ("middle", 45), ("end", 90)])
def test_offsets(pos, expected):
    assert offset_for(100, 10, pos) == expected


def test_offset_rejects_too_long():
    with pytest.raises(ValueError):
        offset_for(5, 10, "start")


def _tracks():
    rng = np.random.default_rng(0)
    return [rng.standard_normal(SR * 3).astype(np.float32),
            rng.standard_normal(SR // 2).astype(np.float32)]  # one shorter than target -> tiled


@pytest.mark.parametrize("pos", ["start", "middle", "end"])
def test_noise_waveform_length_and_clip_placement(pos):
    clip = np.full(SR, 0.5, dtype=np.float32)
    out = noise_waveform(clip, 5, pos, _tracks(), seed=1)
    assert out.shape == (5 * SR,) and out.dtype == np.float32
    off = offset_for(5 * SR, SR, pos)
    # interior of the spliced clip (past the 160-sample crossfades) is the clip itself
    assert np.allclose(out[off + 160:off + SR - 160], 0.5)


def test_noise_is_deterministic_per_seed():
    clip = np.zeros(SR, dtype=np.float32)
    a = noise_waveform(clip, 3, "start", _tracks(), seed=item_seed("x", 3, "start"))
    b = noise_waveform(clip, 3, "start", _tracks(), seed=item_seed("x", 3, "start"))
    c = noise_waveform(clip, 3, "start", _tracks(), seed=item_seed("y", 3, "start"))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@pytest.mark.parametrize("pos", ["start", "middle", "end"])
def test_fbank_pad(pos):
    fb = torch.randn(98, 128)
    out = fbank_pad(fb, 498, pos)
    off = offset_for(498, 98, pos)
    assert out.shape == (498, 128)
    assert torch.equal(out[off:off + 98], fb)
    assert out.abs().sum() == fb.abs().sum()  # everything else is exactly zero
