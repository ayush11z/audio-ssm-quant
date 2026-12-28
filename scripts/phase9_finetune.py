#!/usr/bin/env python
"""Phase 9: training-time fix for AuM's length cliff (DECISIONS.md, step 9
pre-registration).

Continue fine-tuning the released AuM-B (AudioSet -> SPC) checkpoint on the
Speech Commands *training* list (validation and testing lists excluded) with
AuM's own SPC recipe (waveform mixup p=0.6 with Beta(10,10), SpecAugment
freqm=48 / timem=48, BCE, Adam betas (0.95, 0.999), wd 5e-7, "noise"
augmentation = small uniform noise + time roll after normalization), at a 10x
lower learning rate. Two arms, identical except for input length:

  --arm native : every clip zero-padded to 128 frames, word at the start
                 (exactly AuM's own training input)
  --arm mixed  : per batch a length L ~ U{1.28, 2, 3, 4, 5} s; each clip is
                 placed at a uniformly random offset inside L s of zero frames.
                 10 s and background-noise padding are never seen (held out).

The model is built once at 128 frames; for longer batches its position
embedding is resampled on the fly with the same function and settings
(bilinear, antialiased) that AuM's loader uses when a model is built at that
length, so the saved checkpoint (native 8x8 grid) evaluates through the
unchanged eval path. --check verifies this and the save/load round trip.

    python scripts/phase9_finetune.py --arm mixed --seed 0 --out-dir /vol/ft/mixed_s0
    python scripts/phase9_finetune.py --check
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase8_length_cliff_eval import AuM, AUM_DIR, LABEL_CSV, NATIVE_FRAMES, RAW, SR  # noqa: E402

MEAN, STD = AuM.MEAN, AuM.STD
BASE_CKPT = AUM_DIR / "exps" / "speechcommands" / "models" / "aum-base_audioset-spc_v2.pth"
MIXED_SECONDS = (1.28, 2, 3, 4, 5)
# Phase 10 (arm mixednoise): background-noise tracks used in training; running_tap and
# white_noise are held out for evaluation (DECISIONS.md phase 10 pre-registration).
TRAIN_TRACKS = ("doing_the_dishes", "dude_miaowing", "exercise_bike", "pink_noise")
HELDOUT_TRACKS = ("running_tap", "white_noise")


def frames(sec):
    return NATIVE_FRAMES if sec == 1.28 else int(round(sec * 100))


def train_list():
    excl = set()
    for f in ("validation_list.txt", "testing_list.txt"):
        excl |= set(open(RAW / f).read().split())
    out = []
    for d in sorted(p for p in RAW.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for w in sorted(d.glob("*.wav")):
            rel = f"{d.name}/{w.name}"
            if rel not in excl:
                out.append(rel)
    return out


def fbank(wave):
    import torchaudio
    w = torch.from_numpy(wave).float().unsqueeze(0)
    w = w - w.mean()
    return torchaudio.compliance.kaldi.fbank(
        w, htk_compat=True, sample_frequency=SR, use_energy=False,
        window_type="hanning", num_mel_bins=128, dither=0.0, frame_shift=10)


class Data(torch.utils.data.Dataset):
    """Returns the un-padded fbank of one (possibly mixed-up) clip and its soft label."""

    def __init__(self, files, word2idx, mixup=0.6):
        self.files, self.w2i, self.mixup = files, word2idx, mixup

    def __len__(self):
        return len(self.files)

    def _wave(self, rel):
        a, sr = sf.read(RAW / rel, dtype="float32")
        assert sr == SR
        return a

    def __getitem__(self, i):
        rel = self.files[i]
        y = torch.zeros(len(self.w2i))
        a = self._wave(rel)
        if random.random() < self.mixup:
            rel2 = self.files[random.randrange(len(self.files))]
            b = self._wave(rel2)
            b = np.pad(b, (0, max(0, len(a) - len(b))))[:len(a)]  # AuM: pad or cut to the first clip
            lam = np.random.beta(10, 10)
            a = lam * a + (1 - lam) * b
            a = a - a.mean()
            y[self.w2i[rel.split("/")[0]]] += lam
            y[self.w2i[rel2.split("/")[0]]] += 1 - lam
        else:
            y[self.w2i[rel.split("/")[0]]] = 1.0
        fb = fbank(a)[:NATIVE_FRAMES]
        return fb, y


def collate_for(n_frames, random_offset):
    """Pad/augment a list of (fbank, label) to n_frames. Runs in the main process: one
    DataLoader feeds every length (a loader per length exhausted the container's threads)."""
    import torchaudio
    fm, tm = torchaudio.transforms.FrequencyMasking(48), torchaudio.transforms.TimeMasking(48)

    def collate(batch):
        xs, ys = [], []
        for fb, y in batch:
            x = fb.new_zeros(n_frames, 128)
            off = random.randint(0, n_frames - fb.shape[0]) if random_offset else 0
            x[off:off + fb.shape[0]] = fb
            x = tm(fm(x.t().unsqueeze(0))).squeeze(0).t()          # SpecAugment, as AuM
            x = (x - MEAN) / (STD * 2)
            x = x + torch.rand_like(x) * np.random.rand() / 10      # AuM "noise" augmentation
            x = torch.roll(x, np.random.randint(-10, 10), 0)
            xs.append(x)
            ys.append(y)
        return torch.stack(xs), torch.stack(ys)
    return collate


class PlanSampler(torch.utils.data.Sampler):
    """mixednoise arm: yields batches of (index, seconds, padding, offset fraction, item seed);
    one length and one padding type per batch, each chosen uniformly."""

    def __init__(self, n, batch, seed):
        self.n, self.batch, self.seed, self.epoch = n, batch, seed, 0

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        self.epoch += 1
        perm = rng.permutation(self.n)
        for b in range(self.n // self.batch):
            sec = float(rng.choice(MIXED_SECONDS))
            pad = "noise" if rng.random() < 0.5 else "zero"
            yield [(int(i), sec, pad, float(rng.random()), int(rng.integers(2**31)))
                   for i in perm[b * self.batch:(b + 1) * self.batch]]

    def __len__(self):
        return self.n // self.batch


class PlannedData(Data):
    """Builds the full-length input in the worker: zero frames (as the mixed arm) or the clip
    spliced into a training-track background (same recipe as the eval's noise_waveform, but at
    a uniformly random offset, and only from TRAIN_TRACKS)."""

    def __init__(self, files, word2idx, mixup=0.6):
        super().__init__(files, word2idx, mixup)
        self.tracks = None

    def __getitem__(self, key):
        i, sec, pad, u, seed = key
        rng = np.random.default_rng(seed)
        random.seed(seed)
        np.random.seed(seed % (2**32))
        rel = self.files[i]
        y = torch.zeros(len(self.w2i))
        a = self._wave(rel)
        if random.random() < self.mixup:
            rel2 = self.files[random.randrange(len(self.files))]
            b = self._wave(rel2)
            b = np.pad(b, (0, max(0, len(a) - len(b))))[:len(a)]
            lam = np.random.beta(10, 10)
            a = lam * a + (1 - lam) * b
            a = a - a.mean()
            y[self.w2i[rel.split("/")[0]]] += lam
            y[self.w2i[rel2.split("/")[0]]] += 1 - lam
        else:
            y[self.w2i[rel.split("/")[0]]] = 1.0
        if pad == "zero":
            fb = fbank(a)[:NATIVE_FRAMES]
            n = frames(sec)
            x = fb.new_zeros(n, 128)
            off = int(u * (n - fb.shape[0]))
            x[off:off + fb.shape[0]] = fb
            return x, y
        if self.tracks is None:
            self.tracks = [sf.read(RAW / "_background_noise_" / f"{t}.wav", dtype="float32")[0] for t in TRAIN_TRACKS]
        total = int(round(sec * SR))
        track = self.tracks[rng.integers(len(self.tracks))]
        if len(track) < total:
            track = np.tile(track, total // len(track) + 1)
        st = int(rng.integers(len(track) - total + 1))
        out = (track[st:st + total] * 0.1).astype(np.float32)
        a = a[:total].astype(np.float32).copy()
        off = int(u * (total - len(a)))
        fade = min(160, len(a) // 4)
        if fade > 0:
            fi = np.linspace(0, 1, fade, dtype=np.float32)
            a[:fade] = a[:fade] * fi + out[off:off + fade] * (1 - fi)
            a[-fade:] = a[-fade:] * fi[::-1] + out[off + len(a) - fade:off + len(a)] * fi
        out[off:off + len(a)] = a
        return fbank(out), y


def augment_batch(batch):
    """SpecAugment + normalization + noise/roll, exactly as collate_for, on already-padded inputs."""
    import torchaudio
    fm, tm = torchaudio.transforms.FrequencyMasking(48), torchaudio.transforms.TimeMasking(48)
    xs, ys = [], []
    for x, y in batch:
        x = tm(fm(x.t().unsqueeze(0))).squeeze(0).t()
        x = (x - MEAN) / (STD * 2)
        x = x + torch.rand_like(x) * np.random.rand() / 10
        x = torch.roll(x, np.random.randint(-10, 10), 0)
        xs.append(x)
        ys.append(y)
    return torch.stack(xs), torch.stack(ys)


def build(models, ckpt, n_frames=NATIVE_FRAMES):
    n_cls = sum(1 for _ in open(LABEL_CSV)) - 1
    return models.AudioMamba(
        spectrogram_size=(128, n_frames), patch_size=(16, 16), strides=(16, 16), embed_dim=768,
        num_classes=n_cls, imagenet_pretrain=False, imagenet_pretrain_path=None,
        aum_pretrain=True, aum_pretrain_path=str(ckpt), bimamba_type="v1")


def make_flexible(model):
    """Let a native-built AuM take any length: resample pos_embed per call, exactly as the
    loader does when a model is built at that length."""
    from src.utilities.tokenization import FlexiPosEmbed, resample_abs_pos_embed
    pe = model.pos_embed
    grid = tuple(pe.pos_grid_size)

    def forward(x, patch_size=None, strides=None, token_position=None):
        if token_position is not None:
            x = FlexiPosEmbed.insert_to_prefix(x, from_poses=token_position)
        n_tok = x.shape[1] - pe.n_prefix_tokens
        new = (grid[0], n_tok // grid[0])
        p = pe.pos_embed if new == grid else resample_abs_pos_embed(
            pe.pos_embed, new_size=new, old_size=grid, num_prefix_tokens=pe.n_prefix_tokens,
            pos_embed_prefix=pe.pos_embed_prefix)
        x = x + p
        if token_position is not None:
            x = FlexiPosEmbed.insert_from_prefix(x, to_poses=token_position)
        return x
    pe.forward = forward
    assert pe.pos_embed_prefix, "flexible forward assumes the prefix layout of the released checkpoint"
    return model


def check(models, device, files):
    """(1) flexible native model == model built at L, for L in 3, 5 s; (2) save/load round trip."""
    torch.manual_seed(0)
    m = make_flexible(build(models, BASE_CKPT).to(device).eval())
    xs = [fbank(sf.read(RAW / f, dtype="float32")[0])[:NATIVE_FRAMES] for f in files[:4]]
    out = {}
    for sec in (3, 5):
        n = frames(sec)
        ref = build(models, BASE_CKPT, n).to(device).eval()
        x = torch.stack([F.pad(fb, (0, 0, 0, n - fb.shape[0])) for fb in xs])
        x = ((x - MEAN) / (STD * 2)).to(device)
        with torch.no_grad():
            d = (m(x) - ref(x)).abs().max().item()
        out[f"flexible_vs_built_{sec}s_maxabs"] = d
        del ref
    p = Path("/tmp/roundtrip.pth")
    torch.save({k: v.cpu() for k, v in m.state_dict().items()}, p)
    m2 = build(models, p).to(device).eval()
    x = torch.stack([F.pad(fb, (0, 0, 0, NATIVE_FRAMES - fb.shape[0])) for fb in xs])
    x = ((x - MEAN) / (STD * 2)).to(device)
    with torch.no_grad():
        out["roundtrip_maxabs"] = (m(x) - m2(x)).abs().max().item()
    print(json.dumps(out), flush=True)
    assert out["roundtrip_maxabs"] < 1e-4 and max(out[k] for k in out if k.startswith("flex")) < 1e-3, out
    print("CHECK PASSED", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["native", "mixed", "mixednoise"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=None, help="smoke runs")
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    cwd = os.getcwd()
    os.chdir(AUM_DIR)
    sys.path.insert(0, str(AUM_DIR))
    import src.models as models
    os.chdir(cwd)
    device = "cuda"
    with open(LABEL_CSV) as f:
        w2i = {r["display_name"].strip('"'): int(r["index"]) for r in csv.DictReader(f)}
    files = train_list()
    print(f"train clips: {len(files)}", flush=True)
    if args.check:
        return check(models, device, files)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = make_flexible(build(models, BASE_CKPT).to(device))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], args.lr,
                           betas=(0.95, 0.999), eps=1e-8, weight_decay=5e-7)
    steps_per_epoch = len(files) // args.batch
    total = args.max_steps or int(args.epochs * steps_per_epoch)
    step = 0
    state_p = out / "state.pt"
    if state_p.exists():  # resume
        st = torch.load(state_p, map_location="cpu")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step = st["step"]
        random.setstate(st["py_rng"])
        np.random.set_state(st["np_rng"])
        torch.set_rng_state(st["torch_rng"])
        print(f"resumed at step {step}", flush=True)
    if args.arm == "mixednoise":
        sampler = PlanSampler(len(files), args.batch, args.seed)
        sampler.epoch = step // len(sampler)
        pit = {"it": None}

        def planned():
            if pit["it"] is None:
                pit["it"] = iter(torch.utils.data.DataLoader(
                    PlannedData(files, w2i), batch_sampler=sampler, num_workers=args.workers, collate_fn=list))
            try:
                return next(pit["it"])
            except StopIteration:
                pit["it"] = None
                return planned()
    ds = Data(files, w2i)
    collates = {sec: collate_for(frames(sec), random_offset=(args.arm == "mixed")) for sec in MIXED_SECONDS}
    it = {"epoch": 0, "iter": None}

    def raw_batches():
        g = torch.Generator()
        g.manual_seed(args.seed * 1000 + it["epoch"] + step)
        it["epoch"] += 1
        return iter(torch.utils.data.DataLoader(
            ds, batch_size=args.batch, shuffle=True, drop_last=True, num_workers=args.workers,
            collate_fn=list, generator=g,
            worker_init_fn=lambda w: (random.seed(args.seed * 97 + w + step),
                                      np.random.seed(args.seed * 97 + w + step))))

    def loader(sec):
        if it["iter"] is None:
            it["iter"] = raw_batches()
        try:
            b = next(it["iter"])
        except StopIteration:
            it["iter"] = raw_batches()
            b = next(it["iter"])
        return collates[sec](b)

    loss_fn = torch.nn.BCEWithLogitsLoss()
    log = open(out / "train_log.jsonl", "a")
    model.train()
    t0, run = time.time(), []
    while step < total:
        if args.arm == "mixednoise":
            x, y = augment_batch(planned())
        else:
            sec = random.choice(MIXED_SECONDS) if args.arm == "mixed" else 1.28
            x, y = loader(sec)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = loss_fn(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        run.append(loss.item())
        if step % 50 == 0 or step == total:
            rec = {"step": step, "loss": float(np.mean(run)), "sec_per_step": (time.time() - t0) / len(run)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
            t0, run = time.time(), []
        if step % args.ckpt_every == 0 or step == total:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "py_rng": random.getstate(), "np_rng": np.random.get_state(),
                        "torch_rng": torch.get_rng_state()}, state_p)
            if os.environ.get("MODAL_COMMIT"):
                os.system("sync")
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "final.pth")
    print("saved", out / "final.pth", flush=True)


if __name__ == "__main__":
    main()
