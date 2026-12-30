# Decisions log

Every design choice and deviation from the project brief, with the reason. Newest entries at the top.

## 2026-12-30 — Phase 11 PRE-REGISTRATION: the same fix for AST, and quantization on the fixed AuM (written before any run)

Motivation. The paper compares an AuM that was given mixed-length fine-tuning with
an AST that was not, which is not a fair architecture comparison. Separately, H9-7
failed on the zero-padding-only model, whose noise accuracy was still degraded; the
mixed + noise model (phase 10) restores both paddings, so it is the right model to
retest the sensitivity account of §7 on.

### Part A: AST with the phase 10 recipe

**Training** (`phase9_finetune.py --model ast`). Start: `MIT/ast-finetuned-speech-commands-v2`
(AudioSet-pretrained, fine-tuned on SPC by AST's authors). AuM's SPC training script is
AST's (same mixup, SpecAugment, BCE, Adam betas, wd, noise/roll), and AST's feature
extractor uses the same dataset stats (mean −6.845978, std 5.5654526, read from its
`preprocessor_config.json`), so the phase 10 recipe applies unchanged: lr 2.5e-5, batch 64, 2 epochs
(2,651 steps), bf16 autocast, same data, same lengths (U{1.28, 2, 3, 4, 5} s), same
zero/noise mix (p 0.5), same 4 training noise recordings. Label order: AST's `label2id`
equals AuM's label CSV for all 35 classes (checked locally). Position embeddings: for longer batches,
the native 12×12 grid is resampled in time with the eval's bicubic interpolation,
inside the forward pass so it trains; the saved checkpoint keeps the native grid.
Arms, **one seed each (seed 0)**, to save credit (the two AuM mixednoise seeds differed by at
most 1.2 pp in any length × padding cell): `ast_native` (control, every clip at 128 frames) and `ast_mixednoise`.
If batch 64 does not fit at 5 s, 2 × 32 with gradient accumulation (same effective
batch); logged if used.

Wiring checks (must pass before the full run): flexible AST vs the eval's AST at 3 s and
5 s, max |Δlogit| < 1e-3; save/load round trip < 1e-4; the released AST's argmax equals the
training target index on ≥ 95% of 300 un-mixed training clips (catches any label
mismatch between the training targets and AST's head).

**Evaluation:** the 700 fresh clips, native / 2 / 3 / 5 / 10 s, noise and fbank-pad ×
start / middle / end, full precision (`phase8_quant_length_eval.py --model ast --ast-ckpt`,
the same path that produced AST's released numbers). Paired cluster bootstrap over clips
(10,000).
- H11-A1: ast_mixednoise − ast_native at 10 s, pooled over the 6 placements, CI lower bound > 5 pp.
- H11-A2: ast_mixednoise native ≥ ast_native native − 1.0 pp (point estimate).
- **H11-A3 (the architecture comparison).** Residual length cost after the same fix,
  D = [AuM mixednoise_s0 (native − 10 s)] − [ast_mixednoise (native − 10 s)], pooled over
  placements, paired by clip. Reading, fixed now:
  CI inside [−3, +3] pp → equal after the fix (the cliff is a training-length effect, not
  an extrapolation limit of the architecture); CI lower bound > +3 → AuM keeps a deficit;
  CI upper bound < −3 → AuM extrapolates better after the fix; otherwise inconclusive.
  AuM seed 1 reported alongside, not tested. Precision check from existing data: the
  same D between the two AuM seeds is +1.2 [−0.2, +2.5], so a ±3 margin is reachable.
  Contingent rule, fixed now: if the CI crosses −3 or +3, train `ast_mixednoise` seed 1
  (≈ $1), average the two AST seeds per clip, compare against the mean of AuM seeds 0
  and 1, and that result is final.
- Descriptive: the same D at 2, 3, 5 s; held-out vs seen noise recordings for AST;
  whether native-length fine-tuning alone changes AST.

### Part B: static W8A8 on the fixed AuM

`phase8_quant_length_eval.py --model aum --ckpt ft/mixednoise_s0/final.pth`, lengths native
/ 2 / 3 / 5 s, 700 clips: fp; static per-tensor W8A8 with calibration seeds 0, 1, 2;
per-input scale at out_proj only (dynout, seed 0). Excess = AuM drop − AST drop (released AST,
existing step 4 runs, same calibration seeds).
H9-7 stays reported as failed; B1 is a retest of the same criterion on a different
(fully fixed) model, not a rerun.
- H11-B1 (same criterion as H9-7): excess at 3 s, seed 0, pooled placements, is smaller for
  mixednoise_s0 than for the native-arm control (+3.5) by ≥ 2 pp (point estimates).
- H11-B2 (is the length interaction gone?): for mixednoise_s0, 3 seeds pooled,
  excess(3 s) − excess(native), paired by clip. Three outcomes, fixed now: CI includes 0
  → the interaction is gone; CI above 0 with upper bound < 2 pp → reduced, not gone;
  otherwise it persists. (Released model: about +4.) Whichever it is goes into the paper.
- Descriptive: dynout residual; excess at 2 and 5 s; flip rates.

### Cost controls (December's runs used the full $30)
Where December's money went (per-app billing): about $20 on evaluation jobs and $7 on
training (of which $1.3 was the crashed run). Training jobs asked for 8 CPUs / 32 GB, and
CPU + memory were ~46% of their cost.
- Training: memory 16 GB. CPU count chosen by measurement: the smoke runs 30 steps at 4
  and at 8 CPUs and logs s/step, data-wait time and peak RSS; the full run uses whichever
  costs less per step. Projected cost (s/step × 2,651 × hourly rate) is written down
  before launch.
- Evaluation: Part B evaluates 5 conditions, not the earlier 20-plus; AST evaluations
  are full precision only.
- Timeouts: 3 h for training, 2 h for evaluation, so a hang cannot run for long.
- One seed per AST arm; no other new training. Part C (fix on a second checkpoint) is
  deferred.
- Smoke first: 30 training steps per AST arm (including a forced 5 s batch, to test memory),
  and `--limit 4` evals; full runs only after the smokes pass.
- Estimated total ≈ $5–7. Spend is checked with `modal billing report` after each stage;
  if Phase 11 passes $10, stop and report.

## 2026-12-29 — Paper §6 corrections from review, and two checks

- Held-out-track recomputation verified: with six constant-valued sentinel
  tracks, `noise_waveform` with the eval's seed splices the recomputed track on
  300/300 randomly sampled noise items.
- Class-token cosine to its native-run value, controlled pair 5 s, seed 0:
  native arm 0.911 / 0.729 / 0.525 / 0.607 / 0.607 at blocks 17 / 18 / 19 / 20 / 21;
  mixed arm 0.937 / 0.910 / 0.926 / 0.949 / 0.948. The fix keeps the class token on
  its native trajectory in the band (descriptive, one seed).
- Corrections: "native-length fine-tuning changes nothing" → leaves the cliff in place
  (pooled ≤ 1.7 pp; fbank-pad 5 s +2.3; controlled pair 5 s 44.6 vs 31.9);
  "every test pre-registered" → phase 10 was designed after phase 9's results;
  zero-pad arm noise 10 s = 14.6% (all tracks are unseen for it), not the
  held-out-track 19.9%; the band result is attributed to the zero-padded mixed arm
  (not mixed+noise), and its flat deletion curve is noted as nearly implied;
  held-out recordings are named (pink noise trained, white noise held out);
  exploratory quant excess on fbank-pad is +1.2–1.4, not 1.3–1.4.

## 2026-12-29 — Phase 10 RESULTS: mixed-length + noise training fixes both paddings, including on held-out noise tracks at the held-out 10 s

Data `results/phase10_ft_mixednoise_s{0,1}.jsonl.gz`, summary
`results/phase10_summary.json` (`scripts/phase10_analyze.py`). Note: the first
launch's eval step never ran (Modal app stopped after training); eval was
launched separately on the saved checkpoints, unchanged.

Accuracy (%), native / 2 / 3 / 5 / 10 s, 2 seeds averaged:

| arm | fbank-pad | noise, held-out tracks | noise, seen tracks |
|---|---|---|---|
| released | 94.4 / 90.3 / 77.3 / 33.5 / 9.1 | 94.4 / 81.7 / 46.2 / 16.2 / 8.8 | — |
| native arm | 94.2 / 89.3 / 77.6 / 35.8 / 9.3 | 94.2 / 81.5 / 48.7 / 15.3 / 10.1 | — |
| mixed (zero pad only) | 93.6 / 93.7 / 93.1 / 93.5 / 91.7 | 93.6 / 87.4 / 74.6 / 36.2 / 19.9 | — |
| mixed + noise | 94.0 / 93.4 / 93.2 / 92.8 / 91.2 | 94.0 / 92.6 / 92.1 / 92.0 / **89.5** | 94.0 / 92.3 / 92.3 / 91.6 / 89.9 |

Pooled over all six placements: 94.0 / 92.7 / 92.6 / 92.3 / 90.5. Seeds agree
(pooled 10 s 90.2 / 90.8; held-out noise 10 s 89.5 / 89.4).
- H10-1 **pass**: mixednoise − mixed at 10 s, held-out noise +69.5 [66.1, 73.0] (507 clips with
  a held-out-track item at 10 s).
- H10-2 **pass**: native − 10 s held-out noise 4.5 [2.6, 6.5].
- H10-3 **pass**: native cost vs control −0.2 [−1.2, +0.7].
- H10-4 **pass**: 10 s fbank-pad vs mixed −0.5 [−1.3, +0.2].
- Descriptive: held-out vs seen tracks within ±1 pp at every length (CIs span 0).
  Training on 4 noise types generalizes to the 2 others.
- Context, not a fair comparison: AST (no length training) is at 72.9% pooled at
  10 s; the fine-tuned AuM is at 90.5%. AST was not given the same fine-tuning.

## 2026-12-28 — Phase 10 PRE-REGISTRATION: does adding noise padding to mixed-length training fix the noise condition on unseen noise? (written before the run)

Motivation: phase 9's mixed arm fixes zero padding completely, but transfer to
noise padding is partial (10 s: 14.6%).

**Arm mixednoise** (`phase9_finetune.py --arm mixednoise`), seeds 0 and 1: phase 9's
mixed arm, except each batch is zero-padded (p 0.5) or spliced into background
noise (p 0.5), using the eval's splice recipe at a uniformly random offset, and only from 4
of the 6 tracks (doing_the_dishes, dude_miaowing, exercise_bike, pink_noise).
**Held out: running_tap and white_noise, and 10 s.** Same recipe, lr, steps.
Implementation differs from phase 9 only in where padding is built (in the
worker, via a batch-plan sampler); the native and mixed arms are not rerun.

**Evaluation:** as phase 9 (700 clips, resample, both paddings, native–10 s).
Noise items are split by the track the eval used (recomputed from the eval's
own item seed: `default_rng(item_seed(clip, L, position)).integers(6)` over the
sorted track list). Primary cells use **held-out tracks only**.
- H10-1: mixednoise − mixed at 10 s, noise, held-out tracks: CI lower bound > 20 pp.
- H10-2: mixednoise at 10 s, noise, held-out tracks within 10 pp of its native accuracy.
- H10-3: mixednoise native ≥ native-arm native − 1.0 pp.
- H10-4: mixednoise at 10 s fbank-pad within 3 pp of the mixed arm (no cost to
  the zero-padding fix).
- Descriptive: held-out vs seen tracks for all arms (does training on 4 tracks
  generalize to the other 2?).

## 2026-12-28 — Phase 9 RESULTS: mixed-length fine-tuning removes the cliff, including at the held-out 10 s, for zero padding; transfer to noise padding is partial

Data `results/phase9_*.jsonl.gz`, summary `results/phase9_summary.json`
(`scripts/phase9_analyze.py`). 700 fresh clips, as-released (resampled)
embeddings; per arm, 2 training seeds averaged per clip.

Accuracy (%), native / 2 / 3 / 5 / 10 s:

| model | fbank-pad | noise |
|---|---|---|
| released | 94.4 / 90.3 / 77.3 / 33.5 / 9.1 | 94.4 / 82.0 / 48.1 / 18.0 / 9.2 |
| native arm (control) | 94.2 / 89.3 / 77.6 / 35.8 / 9.3 | 94.2 / 81.6 / 50.1 / 19.1 / 9.6 |
| mixed arm | 93.6 / 93.7 / 93.1 / 93.5 / **91.7** | 93.6 / 87.3 / 73.7 / 35.4 / 14.6 |

Seeds agree (mixed fbank-pad 10 s: 91.3 / 92.1; native arm 9.4 / 9.1).
- H9-1 **pass**: mixed − control at 10 s fbank-pad +82.5 [80.2, 84.6] (10 s never trained on).
- H9-2 **pass**: mixed − control at 3 s noise +23.6 [21.7, 25.6] (noise never trained on).
- H9-3 **pass**: native cost −0.6 [−1.5, +0.3] (bound −1.0 on the point estimate).
- H9-4 **pass**: mixed native − 5 s fbank-pad +0.2 [−0.7, 1.1].
- H9-5 **pass**: mixed native − 10 s fbank-pad +1.9 [0.7, 3.2].
- Descriptive: the control arm leaves the cliff unchanged (within ±1.7 pp of
  released at every length): more fine-tuning at 1 s does nothing; length does.
- Not pre-registered, but central: **transfer to noise padding is partial and
  fades with length** (+5.3 / +25.6 / +17.4 / +5.4 pp over released at 2/3/5/10 s;
  10 s noise 14.6%). The trained-on padding type is fixed completely, an unseen
  one only partly. The fix teaches the model to ignore *this kind* of extra
  content, not long inputs in general.

**Tie-backs (seed 0).**
- H9-6 **pass**: token deletion on the mixed model at 5 s: LONG 93.6 vs NATIVE
  93.1; deleting after any block gives 93.0–93.9. No band left. Control arm:
  the band persists unchanged (drop@16 93.1, @17 81.9, @18 63.4, @19 52.0,
  @20 45.1, LONG 44.6).
- H9-7 **fail**: static W8A8 excess at 3 s, pooled: mixed +2.5 [1.6, 3.4] vs
  control +3.5 [2.4, 4.6]; shrinks by 1.0 pp < 2. Exploratory split by padding
  (not pre-registered): on fbank-pad, where the mixed model's FP accuracy is
  restored, its excess is +1.2–1.4 pp at 2/3/5 s vs the control's +4.0 / +4.3 at
  3 / 5 s; on noise, where FP is still degraded, the excess stays +2.1–3.5. So
  restoring FP accuracy removes most, not all, of the quantization interaction;
  §6's sensitivity account is supported in direction, not completely.

## 2026-12-28 — Phase 9 run 1 crashed (mixed arm only); all four runs restarted on fixed code

The mixed arm built one DataLoader per length (5 × 8 workers); both mixed runs
died at step ~100–150 with "LLVM ERROR: pthread_join failed" / DataLoader worker
aborted, before any checkpoint. The native runs (one loader) finished, but were
discarded and rerun so both arms use the identical code path: one loader of
un-padded clips; padding, SpecAugment, normalization and noise/roll per batch in
the main process. Recipe and hypotheses unchanged. No results from run 1 were
looked at beyond the training loss.

## 2026-12-27 — Phase 9 PRE-REGISTRATION: does mixed-length fine-tuning remove the cliff? (written before the full run)

**Training** (`scripts/phase9_finetune.py`). Start: released AuM-B (AS) SPC
checkpoint. Data: the SPC training list (84,843 clips; validation and testing
lists excluded; the 700 eval clips are from the testing list). Recipe = AuM's
SPC script (waveform mixup p 0.6, Beta(10,10); SpecAugment 48/48; BCE; Adam
betas (0.95, 0.999), wd 5e-7; uniform-noise + roll augmentation) at lr 2.5e-5
(10× lower), batch 64, 2 epochs (2,651 steps), bf16 autocast. Two arms, two
seeds each (0, 1), identical except input length:
- native: every clip zero-padded to 128 frames, word at start (AuM's own input).
- mixed: per batch L ~ U{1.28, 2, 3, 4, 5} s, clip at a uniform random offset in
  zero frames. **Held out: 10 s, and background-noise padding** (never seen).
Wiring (passed before this entry): flexible-length model vs model built at 3 s
/ 5 s, max |Δlogit| ≤ 4e-6; save/load round trip exact.

**Evaluation** (700 fresh clips; `phase8_posembed_eval.py --ckpt`, variant
resample = as-released behaviour; native, 2, 3, 5, 10 s; noise and fbank-pad ×
start/middle/end). Per arm, the two seeds' per-clip accuracies are averaged;
paired cluster bootstrap over clips (10,000).
- H9-1 (held-out length): mixed − native-arm at 10 s, fbank-pad, CI lower bound > 20 pp.
- H9-2 (held-out padding): mixed − native-arm at 3 s, noise, CI lower bound > 10 pp.
- H9-3 (no native cost): mixed native accuracy ≥ native-arm native − 1.0 pp (point estimate).
- H9-4 (fix, not shift): mixed at 5 s fbank-pad within 5 pp of its own native accuracy.
- H9-5 (the cliff is gone at 10 s, unseen): mixed at 10 s, fbank-pad, within 10 pp of native.
- Descriptive: whether the native arm alone changes the cliff (more fine-tuning at 1 s).

**Tie-backs** (mixed seed 0 vs native-arm seed 0, run after the above):
- H9-6 (localization): token deletion on the mixed model at 5 s: LONG accuracy within
  3 pp of NATIVE, i.e. no block band left to find (reported with the drop curve).
- H9-7 (sensitivity account of §6): static W8A8 excess over AST at 3 s (one
  calibration seed) is smaller for the mixed model than for the native arm, by
  ≥ 2 pp (point estimates). If the excess does not shrink when FP accuracy is
  restored, §6's "longer inputs make AuM more sensitive" explanation is weakened
  and the paper will say so.

## 2026-12-27 — Paper revision after steps 7–8, and corrections from review before it shipped

The paper now covers three checkpoints, the causal localization and the
second-checkpoint quantization replication. Review of the first draft caught,
and the paper now fixes:
- Scratch localization overclaimed ("entire loss created in 3–7"): blocks 8–16
  add 10–14 pp when the class token is left wrong. The clean two-sided result
  is stated for base-AudioSet only.
- "Every checkpoint still loses 33–48 pp at 10 s with native embeddings": wrong;
  the losses are 85 / 89 / 48 pp.
- The −0.16 at 5 s, blocks 12–14, is the both-patch (word-only is −0.17 to −0.19).
- "Class-token-only gives nearly the same curve": not at blocks 17–18 (3 s, block
  17: −0.05 vs 0.42 for both); the word tokens carry part of the error there.
- Title "Why …" → "Where …" (we show where, not why). Title remains the user's call.
- Windows are 2–5 pp below native, not 2–4; "two initializations" → three;
  noise-ratio claim scoped (the +1.1 pp effects are only ≈ 2× run noise);
  H7c-2 failure now stated in the paper.
- Survey: constant-Δ blocks of the SPC / VGGSound / VoxCeleb fine-tunes are exactly the
  AudioSet-trained model's 16 plus block 14; EPIC-Sounds has 5 of those
  input-dependent again and 2 new ones.

## 2026-12-27 — Phase 8 step 8 RESULTS (8c, 8d): the quantization × length effect replicates on a second checkpoint; per-input out_proj scale removes most but not all of it there

**8c. Base scratch→SPC, 700 clips, pooled over padding × position (%):**

| | native | 2 s | 3 s | 5 s |
|---|---|---|---|---|
| FP | 93.4 | 83.9 | 56.9 | 19.1 |
| W8A16 | 93.4 | 83.9 | 56.9 | 19.1 |
| static W8A8 (3 seeds) | 93.3 | 82.6 | 52.8 | 16.5 |
| only out_proj quantized (s0) | 92.9 | 82.8 | 52.4 | 16.4 |
| dynout (s0) | 93.0 | 83.8 | 55.6 | 18.8 |

Excess drop over AST (static, seeds pooled): native +0.2 [−0.7, 1.1]; 2 s
+1.1 [0.4, 1.7]; 3 s **+3.9 [3.0, 4.8]**; 5 s +2.1 [1.2, 3.1].
- H8c-1 **pass**. Same shape as the paper checkpoint (+0.7 / +3.3 / +4.7 / +0.7),
  smaller at 2 s.
- H8c-2 **pass**: quantizing only out_proj's input gives ≥ the whole static drop
  (share 1.09 at 3 s; excess +4.3 [3.3, 5.3]).
- H8c-3 **fail, narrowly**: dynout excess at 3 s +1.1 [0.5, 1.9] (> 1 pp, CI
  excludes 0). It removes ≈ 71% of the excess at 3 s and all of it at 2 s
  (−0.1) and 5 s (−0.4). In the paper checkpoint it removed all of it. The
  paper must say "most" for this checkpoint.

**8d. FP at 10 s on the 700 fresh clips:** AST 72.9, AuM (base AudioSet) 9.1.
(140-clip numbers were 74.5 and 9.5.) The paper's 10 s numbers switch to these.

## 2026-12-27 — Phase 8 step 8 RESULTS (8a, 8b): the damage is created in a narrow band of blocks, a different band in each checkpoint, and it is written into the class token

Data `results/phase8_s8_{drop,patch}_*.jsonl.gz`, summary
`results/phase8_step8_summary.json` (`scripts/phase8_analyze_step8.py`,
10,000 resamples). fbank-pad, word at start, tiled embeddings, 700 clips.

**8a. Token-drop, base AudioSet→SPC.** Wiring: drop@−1 = NATIVE on 700/700 at
both lengths. Accuracy when padding is deleted after block l (NATIVE 94.4):

| l | −1…7 | 8–16 | 17 | 18 | 19 | 20 | 21–23 (= LONG) |
|---|---|---|---|---|---|---|---|
| 3 s | 94.4 | 94.0–94.7 | 92.0 | 86.0 | 83.9 | 76.6 | 75.9 |
| 5 s | 94.4 | 93.6–94.3 | 82.9 | 59.7 | 40.3 | 32.4 | 31.9 |

- H8a-1 **pass**: NATIVE − drop@16 = −0.1 [−1.0, 0.7] (3 s), +0.1 [−1.0, 1.3] (5 s).
  Blocks 0–16 seeing 2.25× / 3.9× as many tokens do no measurable damage.
- H8a-2 **pass**: drop@20 is within 0.7 / 0.6 pp of LONG; blocks 17–20 seeing the
  padding create the whole loss. Together with 7c (restoring the class token
  after block 19 restores the answer) the error is created in blocks 17–20 and
  carried by the class token. The step 7 hedge is lifted for this checkpoint.

**8b. Base scratch→SPC (Δ live in 24/24).** Wiring 700/700. NATIVE 93.4,
LONG 71.1 (3 s) / 31.0 (5 s).
- Patching both (and class token alone) at block 7 recovers 0.99 [0.95, 1.04] (3 s),
  1.00 [0.98, 1.01] (5 s); < 0.2 through block 2 (3 s) / 3 (5 s).
  Word-token-only patching never exceeds 0.39.
- Token-drop: drop@2 ≈ NATIVE (93.4 / 92.3); accuracy falls over blocks 3–7
  (5 s: 87.0, 78.6, 77.0, 75.3, 44.9) and keeps falling slowly after
  (drop@16 32.1, LONG 31.0). So in this checkpoint the error is created in
  blocks 3–7; once the class token is wrong, later blocks that still see the
  padding make it slightly worse (drop recovery 0.44 at 7 vs patching 0.99 at
  7: with a clean class token at 7, later exposure does no harm).
- H8b **pass** (directional): first block with both-recovery > 0.8 is 7 in
  base-scratch vs 19 in base-AudioSet. The late localisation in base-AudioSet is
  a property of that checkpoint, not of depth. It coincides with its 7 live-Δ
  blocks (12, 15, 17–21): correlational, not tested causally.

Common to both checkpoints: the error is created in a short band of blocks
(3–7 / 17–20), it is the class token that acquires it (class-token patching
alone recovers ≥ 0.96 at the end of the band in both: 0.968 / 0.995 at block 7 in base-scratch; 0.885 / 0.872 at block 19 and 1.0 from block 20 in base-AudioSet), and the word tokens'
own representations matter little (word-only recovery ≤ 0.44).

## 2026-12-27 — Phase 8 step 8 PRE-REGISTRATION: causal token-drop control, second-checkpoint patching, quantization on a second checkpoint (written before the run)

Prompted by review of step 7: output patching shows blocks 17–20 are
*sufficient* to re-create the error; it does not show the error is *created*
there, and everything mechanistic and all quantization results are on one
checkpoint.

**8a. Token-drop control (base AudioSet→SPC; `phase8_patching_eval.py
--drop-only`).** LONG pass as in 7c (fbank-pad, start, tiled embeddings,
3 s and 5 s, 700 clips). After block l ∈ {−1, 0, …, 23} delete all padding
tokens, keep the 64 word tokens + class token in native order, run the rest on
65 tokens. No native activations are transplanted.
- Wiring: drop@−1 reproduces the NATIVE prediction on ≥ 699/700 clips (float
  noise allowed for at most 1).
- H8a-1: acc(drop@16) within 3 pp of NATIVE at both lengths (paired bootstrap
  CI of NATIVE − drop@16 contains values ≤ 3 and its point estimate is ≤ 3) —
  i.e. letting blocks 0–16 see the padding does no damage by itself.
- H8a-2: acc(drop@20) ≤ acc(LONG) + 0.2·(acc(NATIVE) − acc(LONG)) — blocks
  17–20 seeing the padding account for ≥ 80% of the loss.
- If H8a-1 fails, "damage enters at 17–20" is withdrawn.

**8b. Same analysis on base scratch→SPC** (Fo-Bi, Δ live in 24/24). Patching
(shared/cls/both at all 24 blocks) and token-drop, 3 s and 5 s.
- H8b (weak, directional): the block where both-patching recovery first exceeds
  0.8 is earlier in base-scratch than in base-AudioSet (19), because base-scratch
  mixes tokens in every block. If it is ≥ 19 too, the late-block localisation
  is a depth property of AuM, not of the Δ collapse; reported either way.

**8c. Quantization on base scratch→SPC.** Same eval as step 4 (700 clips,
noise + fbank-pad × start/middle/end; native, 2, 3, 5 s): fp, w8a16, static
per-tensor W8A8 (calibration seeds 0, 1, 2), only_out_proj (seed 0), dynout
(seed 0). AST baseline: the existing step 4 files.
- H8c-1: AuM-scratch excess drop over AST (static W8A8, seeds pooled) at 3 s > 0
  with CI excluding 0.
- H8c-2: only_out_proj's drop at 3 s ≥ 50% of the full static drop.
- H8c-3: dynout's excess at 3 s ≤ 1 pp, or its CI contains 0.
If H8c-1 fails, every quantization claim in the paper is scoped to the one
checkpoint.

**8d. AST and AuM FP at 10 s on the 700 fresh clips** (`phase8_quant_length_eval.py
--conditions fp --lengths 10`), so 10 s numbers come from the same clip set as
the rest. Descriptive.

Bootstrap resamples raised to 10,000 for patching recovery CIs too (step 7 used
2,000; regenerated, conclusions unchanged unless noted).

## 2026-12-27 — Phase 8 step 7 RESULTS: the length cliff holds in all three released SPC checkpoints; Δ collapse is not its cause; damage enters at blocks 17–20

Data: `results/phase8_s7_*.jsonl.gz`, summary `results/phase8_step7_summary.json`
(`scripts/phase8_analyze_step7.py`). 700 fresh clips; FP; accuracy pooled over
noise/fbank-pad × start/middle/end.

**7b. Other checkpoints (resample, %):**

| checkpoint | Δ live | native | 2 s | 3 s | 5 s | 10 s | chunk_max 10 s |
|---|---|---|---|---|---|---|---|
| base AudioSet→SPC (paper) | 7/24 | 94.4 | 86.1 | 62.7 | 25.7 | 9.1 | ≈90 |
| base scratch SPC | 24/24 | 93.4 | 83.9 | 56.9 | 19.1 | 4.4 | 89.6 |
| small ImageNet→SPC (Bi-Bi) | 24/24 | 97.4 | 92.0 | 85.2 | 65.0 | 30.6 | 95.4 |

- H7b-1 (native − 3 s ≥ 15 pp, CI excludes 15): **pass** base-scratch (36.6
  [34.1, 38.9]); **fail** Small (12.2 [10.3, 14.2]): Small's cliff is later
  (−32 pp at 5 s, −67 at 10 s), not absent.
- H7b-2 (Δ collapse not the cause): **pass** — base-scratch has every Δ live and the
  steepest cliff of the three.
- H7b-3 (oracle_tile − resample within ±3 pp at 3 s): **fail, narrowly**:
  base-scratch +3.5 [2.5, 4.6], Small +3.0 [1.7, 4.3]. At 10 s, Small
  +18.9 (49.5 vs 30.6). So in these two checkpoints position-embedding
  resampling is a minority contributor (largest for Small at 10 s); with oracle
  embeddings both still lose 33 (scratch, 3 s) and 48 pp (Small, 10 s). The
  paper's "not the position embeddings" must be stated per checkpoint, not as a
  general claim.
- H7b-4 (chunk_max 10 s within 8 pp of native): **pass** both (3.8, 2.1 pp).

**7c. Patching (base AudioSet→SPC, fbank-pad, word at start, tiled embeddings).**
Wiring check passed: patching the class token at block 23 reproduces NATIVE on
700/700 at both lengths. acc NATIVE 94.4; LONG 75.9 (3 s), 31.9 (5 s).
Recovery R(l) (fraction of the lost accuracy restored):

| block l | ≤11 | 12–16 | 17 | 18 | 19 | 20–23 |
|---|---|---|---|---|---|---|
| both, 3 s | ≈0 | −0.02…0.15 | 0.42 | 0.77 | 0.93 | 1.0 |
| both, 5 s | ≈0 | −0.16…−0.06 | 0.20 | 0.47 | 0.90 | 1.0 |
| class token only, 3 s | ≈0 | ≈0 | −0.05 | 0.52 | 0.89 | 1.0 |
| class token only, 5 s | ≈0 | ≈0 | 0.03 | 0.31 | 0.87 | 1.0 |
| word tokens only, 3 s / 5 s (max) | | | 0.42 / 0.17 | 0.44 / 0.15 | | 0 |

Cosine LONG vs NATIVE at the word tokens: 1.000 through block 4, ≥ 0.99 through
11, ≈0.96 (3 s) / 0.92 (5 s) at 12–16, then 0.88→0.59 (3 s), 0.77→0.35 (5 s)
over 17–21.
- H7c-1 (original, mis-specified): **fail**, as the amendment predicted.
- H7c-1′: **split** (regraded after review). Reaches ≥ 0.8 by block 23: **pass**
  (1.0 from block 20; < 0.2 through block 16, > 0.8 from block 19, both lengths).
  Non-decreasing up to noise: **fail at 5 s** — both-patching at blocks 12–14 gives
  R = −0.15…−0.16 (CI ≈ [−0.21, −0.11]), ≈ −10 pp of accuracy; at 3 s it is
  within noise (CI spans 0). The extra tokens do their
  damage in blocks 17–19, which in this checkpoint are among the 7 blocks
  whose Δ is input-dependent (12, 15, 17–21). Block 12 (also live) is where the
  word-token cosine first drops (0.99→0.96/0.92), with no accuracy effect.
- H7c-2: **fail** (regraded after review). Its first half holds (class-token-only
  recovery ≥ 0.8 only at blocks ≥ 19 — the entry said "≥ 20"; it is 19). Its
  claim that the damage is carried by the word tokens does not: word-token-only
  beats class-token-only at 13–16 (3 s) by ≈ 0.02, within noise, and word-token
  recovery never exceeds 0.44 (3 s) / 0.17 (5 s). The data point the other way:
  the class token acquires the error in blocks 17–19.
  Word-token patching at 12–16 *hurts* at 5 s (R ≈ −0.17): native word
  representations are inconsistent with a long context.
- What output patching licenses: restoring the stream after block l is enough
  only if blocks > l do no further damage, so blocks 17–20 are *sufficient* to
  re-create the error from the (unpatched) padding tokens. It does not show the
  error is *created* there rather than that these are the only blocks in this
  checkpoint with memory beyond ~2 tokens. Wording until a causal control runs:
  "the class token acquires the error in blocks 17–20 in this checkpoint".
- Correlational only: the alignment of 17–19 with the live-Δ blocks is an
  observation about one checkpoint; base-scratch has live Δ everywhere and a
  cliff too, so live-vs-dead Δ is not by itself the mechanism.

**7d. Class-token placement:** **fail** (cls_content − resample at 3 s = −8.5
[−10.0, −7.0]); cls_center also costs 5 pp at native. Moving the class token is
out of distribution for a model fine-tuned with it at N/2, so this test cannot
tell whether readout distance matters. Sanity: at word-at-start cls_content is
the same position as resample and gives identical accuracy (59.21 both).

**Memory-length caveat.** `mem_*` in the survey uses Δ = softplus(bias); that
is exact only where Δ is input-independent. For live-Δ blocks it is a nominal
value and is not used for claims.

## 2026-12-27 — Phase 8 step 7 PRE-REGISTRATION: generality across checkpoints, and where in the network extra tokens break AuM (written before the full run)

Motivation: the paper's two weakest points are (i) one checkpoint and (ii) "the
cliff comes from processing a longer sequence" with no localisation.

**7a. Checkpoint survey (CPU, already run; no hypothesis, descriptive).** All 16
released AuM checkpoints (README tables), `scripts/phase8_ckpt_survey.py`,
`results/phase8_ckpt_survey.json`. Seen before this entry was written:
input-independent Δ in 17/24 blocks for base-AudioSet → {SPC, VGGSound,
VoxCeleb}, 13/24 → Epic; 16/24 in base-scratch-AudioSet; 11/24 in
base-scratch-VGGSound; 0/24 in the other 4 base-scratch and all 6 Small
(ImageNet-init, Bi-Bi). So the Δ collapse arises in AudioSet (pre)training of
Fo-Bi base models and is inherited by fine-tuning; it is not universal.

**7b. Is the FP length cliff specific to one checkpoint?** Same eval as step 6
(700 fresh clips, noise + fbank-pad × start/middle/end, 2/3/5/10 s) on the two
other released SPC checkpoints: base-scratch (Fo-Bi, Δ live in 24/24) and
Small-ImageNet (Bi-Bi, Δ live). Variants resample, oracle_tile, chunk_max,
chunk_mean.
- H7b-1 (generality): FP accuracy pooled over cells at 3 s is ≥ 15 pp below
  native for each checkpoint. Criterion: paired-bootstrap 95% CI of native − 3 s
  excludes 15.
- H7b-2 (Δ collapse is not the cause): base-scratch (live Δ) has a cliff too, by
  H7b-1. If base-scratch has no cliff while base-AudioSet does, the collapse
  stays a candidate cause and the paper says so.
- H7b-3 (position embeddings): oracle_tile − resample at 3 s within ±3 pp for each.
- H7b-4 (windowing): chunk_max at 10 s within 8 pp of native, for each.

**7c. Activation patching (base-AudioSet SPC).** `scripts/phase8_patching_eval.py`.
LONG = word fbank + zero frames to L s, word at start, tiled position
embeddings, so the first 8 time columns per frequency row (64 tokens) equal
NATIVE exactly, embeddings included. At the output of block l ∈ 0..23 we
overwrite LONG's residual stream with NATIVE's at {64 shared tokens, class
token, both}, L ∈ {3, 5} s, 700 clips. Plus cosine similarity LONG vs NATIVE
per block at shared tokens and the class token.
Wiring check (smoke, 6 clips; required to pass on all 700): patching the class
token at block 23 reproduces the NATIVE prediction exactly.
Primary quantity: accuracy recovery R(l, kind) = (acc_patched − acc_long) /
(acc_native − acc_long).
- H7c-1: patching both at block l recovers ≥ 80% for small l, and recovery
  falls as l grows; we report the earliest l where both-recovery < 50% as the
  layer range where extra tokens start to matter.
- H7c-2: class-token-only patching recovers ≥ 80% only at the last few
  blocks (≥ 20); shared-token-only patching at middle blocks recovers more
  than class-token-only, i.e. the damage is carried by the word's tokens, not
  only by the readout.
**Amendment (2026-12-27, after the 6-clip smoke and before any full-run
result): H7c-1 as written has the direction backwards.** Overwriting the stream
at the output of block l removes only damage done in blocks ≤ l; blocks > l
still read the padding tokens. So recovery should be ≈ 0 at small l and rise
with l (smoke: both@0 recovers 0 at 5 s). H7c-1 is replaced by: H7c-1′ —
recovery(both, l) is non-decreasing in l up to noise and reaches ≥ 0.8 by block
23; the blocks where it rises from < 0.2 to > 0.8 are where the extra tokens
damage the word/class representation. The original H7c-1 is recorded as
mis-specified and will be reported as failed, not dropped.
No numeric threshold is pre-specified for the l at which it changes;
those are descriptive. Smoke (6 clips) showed cosine similarity ≥ 0.99 through
block 8 and falling after block 12 — seen before writing; not a hypothesis.

**7d. Class-token placement (base-AudioSet SPC).** The class token sits at
N/2 = row 4, time 0; for word-at-start inputs it is adjacent to the word's row-4
tokens anyway, but for middle/end it is far. Variants cls_content (class token
at the word's first time patch of row 4) and cls_center (+3 patches).
- H7d: cls_content − resample at 3 s, pooled over padding × position, ≥ +5 pp
  (CI excludes 0) → readout distance is part of the cliff; otherwise not.

Analysis: `scripts/phase8_analyze_step7.py`, paired cluster bootstrap over clips,
10,000 resamples, as in steps 4–6.

## 2026-12-27 — Step 6 checks + corrections to the step 5 checkpoint finding and step 6 wording

**Step 6 checks (existing data).** Oracle wiring: tile and oracle_tile
predictions identical at position=start (5600/5600, anchor 0), differ at
middle (1453/5600) and end (761/5600); content tokens 0 / 6–8 / 12–16 at
3s. **Cleanest single test of "length alone"**: tile, fbankpad, start, so
the first 8 time patches are the native input with native embeddings and
only trailing zero-padding tokens are added: .944 / .910 / .759 / .319 /
.106 at native/2/3/5/10s.

**Wording corrections to step 6:** chunk_max does not "fully restore":
it is flat at ~.90 (noise .87, fbankpad .93), ~4pp under native; AST was
never chunked, so no comparison is made. The cliff is "not the position
embeddings; which component (bidirectional scans, frequency-major token
interleaving, middle class-token readout) is open"; do not attribute it
to the SSM scan specifically.

**Checkpoint finding, corrected** (raw .pth, abs-max per block, CPU):
- Δ is input-independent in 17/24 blocks (all but 12, 15, 17–21; block 16's Δ rows are also 2.4e-38 [corrected 12-27]): both the
  x_proj Δ rows and dt_proj.weight are 2.4e-38, so Δ = softplus(dt_proj.bias).
  B/C rows (x_proj rows 48–79) stay nonzero in most of these blocks, so
  the scan is still input-dependent through B and C; "selective in only 7
  layers" overstated it.
- Blocks 2 and 3 are effectively dead whole blocks: in_proj ≤1.1e-4,
  out_proj ≤2.6e-5, conv1d ≤1e-7, B/C ~0, D ≤3e-3. They pass the residual
  stream through almost unchanged. This (tiny real activations, scales at
  the clamp) is the likely reason for their degenerate step 5 stats, not a
  bug. Blocks 22–23: B/C ~1e-5, in_proj ~3e-3 (nearly dead).
- A_log ≈ 0 (A = −1 for every state) in blocks 2, 3, 4, 7, 22, 23.
- Pattern consistent with weight decay driving unused parameters to the
  float32 floor during fine-tuning. Scope: this checkpoint
  (aum-base_audioset-spc_v2); literature not yet searched, so not claimed
  as new.

## 2026-12-27 — Phase 8 step 6 RESULTS: the FP length cliff is NOT a position-embedding artifact; it comes from processing a longer sequence; 1.28s windowed inference removes it

`results/phase8_pos_*.jsonl.gz`; `scripts/phase8_analyze_posembed.py` ->
`results/phase8_posembed_summary.json`. 700 fresh clips, AuM FP.

| variant | native | 2s | 3s | 5s | 10s |
|---|---|---|---|---|---|
| resample (as released) | .944 | .861 | .627 | .257 | .091 |
| tile | .944 | .850 | .625 | .240 | .093 |
| oracle_tile | .944 | .863 | .627 | .243 | .095 |
| timemean (no time position) | .946 | .864 | .643 | .273 | .111 |
| chunk_max (1.28s windows) | .944 | .909 | .901 | .902 | .898 |
| chunk_mean | .944 | .860 | .850 | .773 | .587 |

**Primary (pre-registered): "not the position embeddings."** oracle_tile
minus resample at 3s: +.001 [−.010,.011] (threshold for "artifact" was
≥.786 with CI > 0). Giving the word's tokens exactly their native
embeddings changes nothing at any length (|diff| ≤ .014).

**Secondary.**
- AuM barely uses time position at all: removing it (timemean) costs
  nothing at native (+.001 [−.007,.010]) and slightly *helps* at 3–10s
  (+.015 to +.020, CIs > 0).
- **Windowed inference avoids the cliff entirely:** chunk_max holds
  .90 from 2s to 10s (vs .091 at 10s as released), on both paddings
  (noise .867–.883, fbankpad .929–.935). Mean-logit aggregation is worse
  at long lengths (.587 at 10s: empty windows dilute the average).
  Caveat: chunking with max-softmax is a keyword-spotting decision rule
  that suits this task (one word per clip); it is a workaround, not a
  property of the model.
- So the same weights classify the word correctly when they see it in a
  native-length sequence, and fail when the same word sits in a longer
  sequence. The cause is in how AuM processes the longer token sequence
  (the bidirectional scans and the middle class token's aggregation over
  more tokens; with frequency-major order the distance between frequency
  bands of the same frame also grows with T). Which of these is open.

**What the paper can now claim.** AuM's length cliff is a property of
sequence processing, not of position-embedding interpolation (the
obvious alternative, now ruled out by a pre-registered test). AuM is
trained on ~1s and does not extrapolate in sequence length, though it
barely uses absolute time position. Windowed inference at the training
length fully restores ~90% accuracy out to 10s.

## 2026-12-25 — Phase 8 step 6 PRE-REGISTRATION: is AuM's FP length cliff a position-embedding artifact? (written before the run)

**Why.** The paper's headline is AuM's full-precision collapse with length
(fresh clips: 94.4% native, 86.1% 2s, 62.7% 3s, 25.7% 5s). AuM stretches its
8x8 trained position grid bicubically in time for longer inputs, so the
collapse could come from interpolated embeddings rather than from the
longer sequence. Untested so far; the obvious reviewer objection.

**Design** (`scripts/phase8_posembed_eval.py`, `modal_phase8_app.py::pos`):
AuM only, full precision, the 700 fresh clips, native + 2/3/5/10s x {noise,
fbankpad} x {start, middle, end}. Variants: *resample* (as released; smoke:
0/42 mismatches vs step 4 FP), *tile* (trained embeddings repeated every 8
time patches), *oracle_tile* (tile anchored at the word's first patch, so
the word's tokens get exactly their native embeddings), *timemean* (time
position removed, frequency kept; also at native), *chunk_max* /
*chunk_mean* (1.28s native windows, hop 0.64s, no long sequence;
max-softmax / mean-logit aggregation). Tokens are frequency-major (index
f*T + t), so a longer input also puts more tokens between frequency bands
of the same time frame.

**Primary comparison:** accuracy at 3s, pooled over paddings and
positions, oracle_tile vs resample, paired CI over clips.
- If oracle_tile at 3s recovers at least half the native-to-3s gap
  (i.e. ≥ (94.4+62.7)/2 ≈ 78.5%) and its CI vs resample excludes 0: the
  cliff is **substantially a position-embedding artifact**; the paper must
  say so and cannot attribute it to the SSM.
- If oracle_tile stays within 5pp of resample at 3s: embedding
  interpolation **is not the cause**; the cliff comes from sequence length
  itself (SSM processing / class-token aggregation over more tokens).
- In between: partial; report as such.
Secondary: tile (no oracle), timemean (how much AuM uses time position at
all: its native accuracy vs resample's), and chunking (a deployment
workaround: does windowed inference at native length avoid the cliff?
chunk_max is the primary chunking rule; chunk_mean reported alongside).
2s, 5s, 10s reported as secondary.

## 2026-12-25 — Phase 8 step 5 RESULTS: static/per-input error ratio is flat (~2x) across length; per-input scale at out_proj fixes it; 99.99th-pct static fix is partial

**Corrections applied after review (same day, before reporting):** the
first version of this entry overclaimed in three places; fixed inline
below and marked [corrected].

`results/phase8_mech_*.jsonl.gz`; `scripts/phase8_analyze_mech.py` ->
`results/phase8_mech_summary.json`. Same 700 fresh clips. Reproducibility:
only_out_proj seed 0 re-run here vs step 4 differs by 0.0–0.2pp.

**(a) Mechanism [corrected]: outlier-dominated scale; the static/per-input
error RATIO is flat with length (both absolute errors rise modestly);
AuM's sensitivity rises with length.** At out_proj's input (max calibration, only
out_proj quantized), per item and block:

| seed 0 | native | 2s | 3s | 5s |
|---|---|---|---|---|
| median input max / calibrated range | .464 | .434 | .421 | .411 |
| rel. L2 error, static scale | .108 | .116 | .123 | .131 |
| rel. L2 error, per-input scale | .054 | .056 | .059 | .064 |
| static / per-input | 2.02 | 2.06 | 2.08 | 2.07 |
| flips among FP-correct items | 14/661 (2.1%) | 188/3618 (5.2%) | 326/2632 (12.4%) | 255/1081 (23.6%) |

Seeds 1 and 2: same pattern (ratio .458/.469 at native, error ratio
2.05–2.19, flat with length). Against the pre-registered predictions:
the *range-mismatch* account predicted a falling ratio and a rising error
ratio; the ratio falls only slightly (.46 to .42) and the error ratio is
flat, so it is **not supported**. The *outlier-dominated* account
predicted a ratio well below 1 already at native (yes: typical inputs use
under half the calibrated range), a flat error ratio (yes), and seed
differences in static error tracking seed differences in drop (yes: seed 1
has the highest static error at every length, .114/.123/.130/.138 vs
.108–.110 at native, and the largest drop in both clip sets). **Supported.**
So the static max-calibrated scale is about 2x too coarse relative to a
per-input scale at every length, including native. The absolute static
error does rise with length (+14% native to 3s), so "length-invariant
error" would be wrong; the length effect is mostly sensitivity: flips
among FP-correct items go 2% -> 12% for a 14% larger error. Independent
evidence that sensitivity rises: step 4's *dynamic* (small-error) flip
rates also climb, .003/.016/.044/.092 at native/2/3/5s. The seed match
(seed 1 highest static error and largest drop) is ordinal on n=3:
consistent, not confirmation. Accuracy-matched check (exploratory): AST at
5s (FP .850) loses .005 to static W8A8; AuM at 2s (FP .861) loses .035, so
the extra sensitivity is not explained by baseline accuracy alone. The
per-item error gap predicts flips only weakly (AUC .55–.60 at 2–5s;
.65–.80 at native, few flips). Per block, typical inputs use 8–91% of the
range (blocks 1 and 20 lowest, about .1–.3); no single block stands out by
length. [corrected] Blocks 2 and 3: the logged ratio is 0 but static and dynamic
errors are equal and nonzero, which is inconsistent: a stats artifact
(probably denormal arithmetic, see below), not "exactly zero" inputs.
Excluding them changes nothing: ratio .49/.46/.44/.44, error ratio
2.03/2.08/2.10/2.10 at native/2/3/5s (seed 0).

**Checkpoint finding (CPU check on the raw .pth, no quantization):** in
17/24 blocks (all but 12, 15, 17–21; block 16's Δ rows are also 2.4e-38 [corrected 12-27]) the Δ rows of x_proj (first dt_rank=48
rows) have abs-max 2.4e-38, i.e. decayed to the float32 denormal floor.
So in those blocks Δ = softplus(dt_proj.bias): constant, input-
independent. B/C rows are also ~0 in blocks 2, 3, 4, 7 (and 1e-5 in 22,
23). AuM-Base's "selective" scan is input-dependent in only 7 of 24
blocks. This explains why quantizing dt_proj's input costs nothing, and it
matters for reading Phase 4's Δ result (Δ there is mostly a quantized
constant per channel). To be checked before the paper uses it: whether
the paper's Phase 4 Δ statements need rewording in this light.

**(b) Static fixes, out_proj only quantized** (AuM drop vs W8A16):
- Length-matched static calibration: 2s +.032, 3s +.033 [.022,.044]:
  **does not fix it** (consistent with step 3, and with (a): the range is
  not the problem).
- 99.9th-percentile calibration: **much worse** (3s +.126): clips too much.
- **99.99th-percentile calibration: fixes it.** 2s +.009 [.004,.015], 3s
  −.000 [−.008,.007], native +.003 (ns). Pre-registered criterion (3s CI
  includes 0) met.

**(c) Deployable recipes, all activations 8-bit** (excess drop AuM − AST vs FP):
- **dynout** (per-input scale at out_proj only; seeds pooled): 2s +.002
  [−.003,.007], 3s +.001 [−.005,.008]. **Recovers fully** (criterion met);
  AuM gain over full static: 2s +.031, 3s +.046.
- **p9999out** (fully static, 99.99th pct at out_proj; seed 0): 2s +.008
  [.002,.015], 3s −.004 [−.012,.004]. [corrected] **Fails the
  pre-registered criterion** (2s CI excludes 0), seed 0 only, and the
  neighbouring 99.9 setting is 3x worse than no fix: a partial,
  fragile static mitigation, not "the fix".
- p999out: worse than doing nothing (3s +.122).

**Caveats.** Percentile choice: two values tried on the evaluation clips
(both pre-registered); the result is sharply sensitive (99.9 hurts, 99.99
helps). A paper recommendation needs the percentile picked on held-out
data (or stated as 99.99, which is conventional), and p9999out was run on
calibration seed 0 only.

**What this gives the paper.** (1) A confirmed, localized failure: static
max-calibrated per-tensor W8A8 costs AuM 3–5pp more than AST past its
training length, entirely through the activation entering out_proj. (2) A
mechanism: the calibrated scale is outlier-dominated (inputs typically use
under half its range, so 8-bit error is 2x the per-input error) at every
length; length makes AuM more sensitive to that fixed-size error rather
than making the error larger. That is why length-matched calibration does
not help. (3) One fix that passed its pre-registered test: a per-input scale at
out_proj's input only (full recovery, 3 seeds). Fully static 99.99th-pct
calibration there is a partial mitigation (fails at 2s, one seed,
sensitive to the percentile).

## 2026-12-25 — Phase 8 step 5 PRE-REGISTRATION: why the static scale fails at out_proj, and a deployable fix (written before the run)

AuM only, the same 700 fresh clips and inputs as step 4 (AuM fp/w8a16 and
all AST rows are reused from step 4). Jobs: `modal_phase8_app.py::mech`.
Smoke-checked: layer stats present for all 24 blocks; percentile and
dynout conditions run. Side observation from the smoke: in 17/24 blocks
dt_proj's input is exactly zero (zero range, zero error), which is why
quantizing dt_proj costs nothing; not pursued here.

**(a) Mechanism: per-layer range and error at out_proj** (only_out_proj,
seeds 0/1/2, `--layer-stats`). Per item and block: ratio = input abs-max /
calibrated range; e_s, e_d = relative L2 quantization error with the
calibrated vs the input's own scale. Two candidate explanations, with the
prediction each makes, fixed now:
- *Range mismatch:* at 2–3s, out_proj inputs (in some blocks) fall well
  below the native-calibrated range. Predicts: median ratio decreases with
  length, e_s/e_d increases with length, and per item, a larger e_s − e_d
  predicts flipping to wrong (among FP-correct items).
- *Outlier-dominated scale:* the calibrated max is set by rare outliers at
  every length. Predicts: ratio well below 1 already at native and ~flat
  across length; e_s/e_d ~flat; and seed differences in e_s track the seed
  differences in accuracy drop (seed 1 largest).
Both can hold partly; we report the numbers either way.

**(b) Static fixes, out_proj only quantized:**
- *Length-matched static calibration* (seed 0, per length x padding):
  tests whether the right static range suffices.
- *Percentile calibration* (99.9th, 99.99th pct of |x| over the
  calibration set, native length, seed 0): the standard outlier remedy.
Criterion for "fixes it": the AuM drop vs W8A16 at 3s falls to CI
including 0 (step 4: only_out_proj static +.039 [.027,.050]).

**(c) Deployable recipe, all activations quantized** (excess drop vs AST
static per-tensor from step 4, seeds pooled where available):
- *dynout* (seeds 0/1/2): static per-tensor everywhere, per-input scale
  only at out_proj's input. "Recovers" iff excess at 2s and 3s has CI
  including 0 (step 4 full static: +.033, +.047).
- *p999out / p9999out* (seed 0): fully static, out_proj from percentile.
  Same criterion, seed 0 only (compared to step 4 seed 0: +.028, +.034).

## 2026-12-25 — Phase 8 step 4 RESULTS: replicated on fresh clips; the cause is the static scale at out_proj's input

`results/phase8_confirm_*.jsonl.gz` (22 jobs x 13,300 rows, gzipped);
`scripts/phase8_analyze_confirm.py` -> `results/phase8_confirm_summary.json`.
700 fresh clips, criteria as pre-registered in the entry below (commit
a08cae9, pushed before the run). FP on the fresh clips at native: AuM
94.4%, AST 97.9% (the 140 Phase 1 clips gave 97.1% / 99.3%).

**Primary: REPLICATED.** Excess drop (AuM − AST, vs FP, 3 seeds pooled):

| | native | 2s | 3s | 5s |
|---|---|---|---|---|
| excess | +.007 [−.003,.017] | **+.033 [.025,.041]** | **+.047 [.037,.058]** | +.007 [−.002,.017] |
| AuM drop | +.006 | +.035 | +.049 | +.012 |
| AST drop | −.001 | +.002 | +.002 | +.004 |

Per seed at 3s: +.034 / +.068 / +.039 (seed 1 is again the largest, as in
step 3). Smaller than the discovery estimate at 3s (+.067 on the 140 clips,
the usual shrinkage after selecting the largest cell); 2s identical
(+.033). 5s: not significant on fresh clips (it was borderline, +.027
[.002,.052], on the 140), but this is a floor effect, not a
disappearance: AuM is at 25.7% FP there, and its flip-to-wrong rate among
FP-correct items keeps rising with length (.060 / .145 / .260 at 2/3/5s). Against
W8A16 instead of FP: identical (2s +.033, 3s +.047), so the 8-bit weights
contribute nothing.

**Dynamic per-tensor: the pre-registered "fixed calibrated scale"
outcome.** Same 8-bit per-tensor granularity, scale from each input's own
abs-max: AuM excess vs W8A16 2s +.002 [−.003,.008], 3s +.004 [−.004,.011]
(CI includes 0); AuM static-minus-dynamic accuracy 2s +.032 [.024,.040],
3s +.043 [.034,.053] (CI > 0). Verified: every dynamic row overrode all
its activation calls (n_dyn_overrides = n_quant_calls = 97 AuM / 73 AST on
all 13,300 rows). So the coarse per-tensor granularity is not the problem;
a scale fixed across inputs is, versus one computed per input. This does
NOT show that the *native-length* choice is the problem: step 3's
length-matched static calibration recovered only 30–40%, and the
pre-registered gloss "range set at native length does not fit long
inputs" was not tested here. Note also the static-minus-dynamic gap is
already nonzero at native (+.012 [.003,.021]; AuM static flip rate .018 vs
AST .000): small at native, amplified by length.

**Per-slot: out_proj carries it, alone.** out_proj only (seed 0, drop vs
W8A16): 2s +.028 [.020,.037], 3s +.039 [.027,.050]; quantizing everything
except out_proj recovers 2s +.028 [.020,.037], 3s +.036 [.025,.047]. That is
essentially the whole seed-0 all-slot drop (2s .029, 3s .036). in_proj,
x_proj, dt_proj and the head each: only-drop and recovery ~0 (|est| ≤ .009,
most CIs include 0). By the pre-registered rule only out_proj qualifies.
**dt_proj does not**, so there is no link from this effect to Phase 4's Δ
fragility; the paper must not draw one.

**Not clipping.** At out_proj the clipped fraction is ~1e-7 and the
median per-item max/range ratio is 0.93 at 2–3s: long inputs do not
overflow the native scale there. (dt_proj clips most, 6e-5 at 3s, and
quantizing it alone costs nothing.) Open: the likely story is a
resolution mismatch (some layers' out_proj inputs at long lengths sit far
below the native-calibrated range, so 8 bits resolve them coarsely, while
a per-input scale tracks them). An equally consistent alternative: the
max-abs calibrated scale is outlier-dominated at every length and the
length-degraded AuM is just more sensitive to the coarser resolution
(seed 1 being ~2x seeds 0/2 on both clip sets hints at calibration-set
outliers). Per-layer ranges were not recorded; the mechanism at out_proj
is open. Separating run (not yet approved): per-layer out_proj abs-max per
input vs calibrated range, by length and seed, plus only_out_proj with
length-matched calibration on the fresh clips.

**Baseline-gap check.** Flip-to-wrong rate among items correct in FP at
3s: AuM W8A16 .001 vs AST .001; AuM dynamic .044 vs AST .005; AuM static
.145 vs AST .006. AuM's weaker FP baseline does not make it fragile to
weight quantization, and per-input scaling cuts its flips by 70%: the
static-scale effect is not just a degraded model failing at random.
(Caveat: AuM's dynamic flips are still ~9x AST's at 3s, small in net
accuracy because flips both ways roughly cancel.)

**What the paper can now claim.** Past its ~1s training length, AuM
loses 3–5pp more than AST under standard static per-tensor W8A8
(calibrated at native length), on pre-registered fresh clips; the gap
is small at native and grows with length until AuM hits floor. It comes
from a single site, the activation entering out_proj. Computing the scale
per input instead of fixing it removes it. Why the static scale fails
there is open. AuM's native FP on these clips (94.4%) should be checked
against the checkpoint's published test accuracy before the paper cites
it (paired contrasts are unaffected). The cost is modest next to AuM's
full-precision length cliff (94% native to 63% at 3s), which remains the
larger finding.

## 2026-12-25 — Phase 8 step 4 PRE-REGISTRATION: confirmation on 700 fresh clips (written and committed before the run)

**Why.** The per-tensor W8A8 length effect was found by looking across 12
(condition x length) cells on the same 140 clips. This run tests it once,
on clips never used before, with the hypothesis and analysis fixed here.

**Data.** `results/phase8_confirm_manifest.json`
(`scripts/phase8_build_confirm_manifest.py`, seed 8): 20 clips/class x 35 =
700 from Speech Commands V2 `testing_list.txt`, excluding all 140 Phase 1
source clips; disjoint from the training-split calibration sets. Inputs
built exactly as in steps 1–3: native, and 2/3/5s x {noise, fbankpad} x
{start, middle, end}. Deterministic mode (PHASE8_DETERMINISTIC=1,
PYTHONHASHSEED=0) for every job.

**Conditions** (`scripts/modal_phase8_app.py::confirm`, one container per job):
fp, w8a16 (both models); w8a8_per_tensor, native calibration, seeds 0/1/2
(both); w8a8_per_tensor_dynamic (both); AuM only: w8a8_per_tensor_only_<slot>
and _without_<slot> for slot in {in_proj, x_proj, dt_proj, out_proj, head}
(seed 0). Slot/dynamic code: `scripts/phase8_quant_length_eval.py`
(`cond_mode`, `_slot_core`, `_counting_fq`).

**Regression check and a correction to 2026-12-23** (`regress_check`,
`scripts/_regress_old_quant_eval.py` = the 8002abd script). AuM W8A8
per-tensor seed 0, 140 clips, 3s, deterministic mode, prediction mismatches:
`det_d1` (old container) vs old script in a new container 27/980; old vs
new script in the same new container 34/980; every native-length
prediction identical in all runs. So the 12-23 "fix" only made a given
script reproducible within one container; quantized AuM predictions still
depend on process/memory layout. The scale-to-layer mapping is by fixed
`model.modules()` order (no id- or set-ordering), so the likely cause is
float rounding-order differences flipping 8-bit rounding at boundaries:
~3% of items flip, net accuracy per 140-item group moves 0–1.4pp, both
signs. Consequence for this run: each job's quantized predictions carry
this unsigned jitter (noise, not bias); the pooled 3-seed primary absorbs
it. The step-4 instrumentation is checked mechanically instead (smoke:
only_<slot> quantizes exactly that slot, 24 calls = one per block, 1 for
the head; all-slot = 97; without_<slot> = 73/96).

**Primary test (the only one that decides "replicated").** Excess drop =
(AuM FP − AuM W8A8-per-tensor) − (AST FP − AST W8A8-per-tensor), each
clip's items averaged over 3 positions x 2 paddings x 3 calibration seeds,
95% percentile CI from 10,000 bootstrap resamples of the 700 source clips.
**Replicated iff the CI lower bound is > 0 at both 2s and 3s.** Native and
5s are secondary (AuM is near floor at 5s FP: 34%/20% fbankpad/noise on the 140 clips). If not replicated,
the paper does not claim an AuM-specific per-tensor length effect.

**Secondary, interpretation fixed in advance** (no multiplicity correction;
reported as exploratory mechanism evidence):
- *Excess vs W8A16* instead of FP: isolates activation quantization from
  the 8-bit weights all quantized conditions share.
- *Dynamic per-tensor* (scale = each input's own abs-max, same granularity).
  If AuM's dynamic excess vs W8A16 at 3s has CI including 0 AND AuM's
  static-minus-dynamic accuracy gap has CI > 0: the problem is the fixed
  calibrated scale (range set at native length does not fit long inputs).
  If the dynamic excess stays > 0 and comparable to static: the problem is
  the coarse per-tensor granularity itself over long sequences, not
  calibration. Anything else: inconclusive.
- *Per-slot.* A slot "carries" the effect at a length if its only-drop vs
  W8A16 has CI > 0 AND its without-condition recovers accuracy vs all-slot
  seed 0 with CI > 0. Zero, one or several slots may qualify; if none does,
  the effect is distributed (or interaction-only) and we say so. dt_proj
  qualifying would link to Phase 4's Δ fragility; that link is not
  presumed.
- *Baseline-gap check* (analysis only): flip-to-wrong rate among items each
  model gets right in FP, per length, for w8a16 / per-tensor / dynamic. AuM
  is much weaker than AST at 3s FP, so "a degraded model is fragile to any
  perturbation" is the competing explanation; its control is that W4A16
  and per-token W8A8 (steps 2–3) showed no AuM-specific effect, and here
  that W8A16's AuM flip rate stays near AST's.

Analysis: `scripts/phase8_analyze_confirm.py` (committed with this entry)
-> `results/phase8_confirm_summary.json`.

## 2026-12-23 — Correction to step 3: AuM's quantized path was nondeterministic across processes (fixed); mechanism is open

**Nondeterminism found and fixed.** Seed-0 W8A8 per-tensor predictions
in step 3 differed from step 2's on 168/2660 AuM items (0 at native, more
at longer lengths; AST and all FP rows matched exactly). Diagnosis
(`determinism_check*` in scripts/modal_phase8_app.py, AuM, 3s/5s):
- two runs in one process: 0/1680 differ
- two processes, same container: 114/1680 differ
- two processes with deterministic CUDA flags only: 38/980 differ
- deterministic flags + PYTHONHASHSEED=0: **0/980 differ**

So something in AuM's quantized path depended on per-process hash
ordering. All future runs set PHASE8_DETERMINISTIC=1 and PYTHONHASHSEED=0.
Effect on results so far: per-item predictions jitter, but net accuracy
across 4 independent processes at 3s was 56.9–57.6% and at 5s 24.9–25.6%,
so run-to-run noise in the aggregate is about ±0.4pp. The 3–7pp AuM-specific
per-tensor drops are far above that, but the per-seed differences in step 3
(e.g. seed 1 vs seed 0) are partly this noise, not calibration-set effects.

**Overclaims in the step 3 entry, corrected:**
- Length-matched calibration: the paired AuM gain (length-matched minus
  native, seed 0, CI over clips) is 2s +.007 [−.007,.023], 3s +.024
  [.002,.046], 5s +.027 [.002,.054]. That is a 30–40% reduction at 3s, not
  "halves", and the CIs do not include the ±0.4pp process noise.
- "Rounding, not clipping" is not supported: length-matched scales are at
  least as wide, so rounding error is not smaller; if their small benefit
  is real, clipping is part of it. The flip-rate split is confounded
  (clipping occurs on 98–100% of fbankpad items, so the no-clipping group
  is mostly short noise-padded items).
- **Mechanism: open.** What holds: FP cliff at 2–5s; a 3–7pp AuM-specific
  cost from static per-tensor W8A8 past training length, replicated on 3
  calibration sets and absent at native; nothing from weight-only or
  per-token.

**Before the paper's title claim is safe:** a confirmatory run on fresh
test clips (the effect was found among 12 cells on the same 140 clips),
deterministic, per-tensor W8A8 at 2s and 3s, plus dynamic per-tensor
(separates static-vs-dynamic from granularity) and per-slot isolation with
per-slot clip stats.

## 2026-12-22 — Phase 8 step 3 DONE (Modal L4): the per-tensor effect is robust to seed; native calibration explains part of it, clipping does not explain it

`results/phase8_{aum,ast}_calib_{seeds,lenmatched}.jsonl`; analysis
`scripts/phase8_analyze_calib.py` -> `results/phase8_calib_summary.json`.
W8A8 per-tensor only. The instrumented fake_quantize leaves predictions
unchanged (smoke: 0/56 mismatches vs step 2).

**(a) Three calibration seeds**, excess drop (AuM − AST), positions and paddings pooled:

| | native | 2s | 3s | 5s |
|---|---|---|---|---|
| seed 0 | −.007 | +.029 [.010,.049] | +.061 [.033,.089] | +.019 [−.011,.049] |
| seed 1 | −.014 | +.041 [.018,.064] | +.082 [.052,.113] | +.038 [.007,.068] |
| seed 2 | .000 | +.031 [.014,.049] | +.058 [.031,.087] | +.024 [−.002,.050] |
| pooled | −.007 [−.029,.010] | **+.033 [.016,.052]** | **+.067 [.043,.093]** | **+.027 [.002,.052]** |

Replicates on every seed; with seeds pooled it is significant at all
three lengths and absent at native.

**(b) Length-matched calibration** (seed 0; recalibrated on the 256
calibration clips extended to the eval length and padding): excess drop
2s +.029 -> +.020 [.001,.039], 3s +.061 -> +.037 [.010,.063], 5s +.019 ->
−.007. It shrinks the effect by roughly 40% at 2–3s but does not remove it.

**(c) Clipping under native calibration** (seed 0): AuM's clipping does
grow with length (share of items with any clipped layer: 43% native ->
98–100% at 2–5s with fbankpad), but AST's grows as much with noise padding
(26% -> 98% at 5s) and AST is unaffected; clipped elements stay ~1e-6 of
all activations. Among AuM items correct in FP, the flip rate is 13.4%
with any clipping vs 11.3% without. Clipping is therefore not the main
mechanism.

Current best reading (hypothesis, not yet tested): per-tensor scales
are too coarse for AuM's longer-sequence activations; rounding error,
not clipping, accumulates through the recurrence. This fits per-token
scaling removing the effect entirely and wider, length-matched scales
only partly helping. Next test: quantize AuM's four activation slots
(in_proj, x_proj, dt_proj, out_proj) one at a time to find which one
carries the effect. dt_proj feeds Δ, the tensor Phase 4 found fragile.

## 2026-12-22 — Phase 8 step 2 DONE (Modal L4): H1 holds, but only for static per-tensor activation quantization

`results/phase8_{aum,ast}_quant_length.jsonl` (13300 rows each: 5
conditions x 140 clips x [native + 3 lengths x 2 paddings x 3
positions]); analysis `scripts/phase8_analyze_quant_length.py` ->
`results/phase8_quant_length_summary.json`. FP rows reproduce step 1's
predictions exactly (checked on the smoke run: 0/56 mismatches).

Pre-registered statistic, excess drop = (AuM FP − AuM Q) − (AST FP − AST Q),
paddings and positions pooled, 95% CI over source clips:

| condition | native | 2s | 3s | 5s |
|---|---|---|---|---|
| W8A16 | 0.0 | 0.0 | 0.0 | 0.0 [−.006,.006] |
| W4A16 | +.007 [0,.021] | +.007 [−.005,.019] | −.002 [−.019,.014] | +.012 [−.008,.032] |
| W8A8 per-token | +.007 [0,.021] | −.001 [−.006,.004] | −.014 [−.024,−.007] | −.002 [−.012,.007] |
| W8A8 per-tensor | −.007 [−.036,.014] | **+.029 [.010,.048]** | **+.056 [.030,.083]** | +.014 [−.013,.043] |

Readings:
- Weight-only PTQ (8- and 4-bit) and dynamic per-token activation PTQ do
  not hurt AuM more than AST at any length tested.
- Static per-tensor W8A8, calibrated at native length (as in Phase 3),
  costs AuM nothing at native but 2.9pp at 2s and 5.6pp at 3s (7.9pp at
  3s/fbankpad alone) while AST is unaffected. Not significant at 5s, where
  AuM's FP accuracy is already down to 27%.
- Since dynamic per-token scaling removes the effect, the likely
  mechanism is that AuM's activation ranges grow with length beyond what
  native-length calibration covered (clipping), which AST's do not. Not
  yet measured directly.
- Caveats: one calibration seed (Phase 3 used 3); 12 condition x length
  cells, the two significant ones are the same condition at adjacent
  lengths, not scattered.

## 2026-12-22 — Phase 8 step 1 DONE (Modal L4): AuM's cliff is at 2–5s, and it is length, not noise

`results/phase8_{aum,ast}_length_cliff_fp.jsonl`, 4340 rows each (140
clips x [native + 5 lengths x 2 paddings x 3 positions]), full precision.
Accuracy pooled over positions, 95% CI from a bootstrap over the 140
source clips:

| length | AuM fbankpad | AuM noise | AST fbankpad | AST noise |
|---|---|---|---|---|
| native | .971 [.943,.993] | – | .993 [.979,1.0] | – |
| 2s | .895 [.855,.933] | .814 [.764,.862] | .979 | .979 |
| 3s | .776 [.721,.829] | .495 [.433,.555] | .948 | .936 |
| 5s | .340 [.286,.400] | .205 [.162,.250] | .881 | .871 |
| 10s | .100 [.064,.140] | .090 [.062,.121] | .762 | .729 |
| 20s | .057 [.026,.093] | .086 [.057,.119] | .669 | .560 |

Readings:
- AuM collapses between 2s and 10s **even with training-style zero
  padding**, i.e. with no new acoustic content at all. So the collapse is
  a length effect, not a noise effect. Noise makes it worse at 2–5s
  (3s: −28pp vs fbankpad) and stops mattering once both are near the floor.
- AST barely notices the padding type until 20s and keeps 76% at 10s.
- Consistency check: AuM 20s/noise = 8.6% here vs 8.9% in Phase 1's
  independent 3pc run.
- Still confounded: "length" here = longer sequence AND FlexiPosEmbed
  resampling AuM's 8 time positions to 12/18/31/62/125. AST also resamples
  (bicubic) and survives, but this run cannot separate the two for AuM.

Per the pre-registered rule, step 2 (quantization vs length) runs at the
lengths where AuM is clearly above chance: 2, 3, 5s.

## 2026-12-21 — Phase 8 planned: find AuM's length cliff and its cause; test whether h/Δ fragility is a quantizer artifact

Pre-submission review of the Phase 7 draft found claims the data does not
support. Checks run locally over committed results:

- **AuM's collapse is probably not state "forgetting".** AuM classifies
  from a *middle* class token, yet at 20s (W8A16, 3pc) words placed in the
  middle score worst (5.7%) vs start 10.5% / end 11.4%. A long-range
  memory failure would predict the opposite. Remaining suspects: noise
  padding (every extended clip is ~95% background noise, native clips have
  none) and position-embedding resampling (FlexiPosEmbed stretches ~8 time
  positions to ~125).
- **Δ is not intact at 6-bit.** Paired over the same 140 clips, Δ6 − A6 =
  −8.6pp [−13.6, −3.6]; Δ8 − A8 = −1.4pp [−4.3, +1.4].
- **The Δ quantizer may cause the cliff.** Δ is post-softplus (> 0) but
  fake_quantize is signed symmetric per-tensor: at 4-bit only 7 positive
  levels, and any Δ < amax/14 rounds to exactly 0 (Δ=0 => that step ignores
  its input). A = −exp(A_log) < 0, so exp(ΔA) ≤ 1: the draft's
  "exponentially amplified" explanation is wrong.
- **AST's W4A16 drop survives a clip-clustered paired test** (vs W8A16,
  resampling the 105 source clips): 20s −5.4pp [−9.5, −1.6], 40s −9.5pp
  [−14.0, −5.4], 80s −7.6pp [−11.4, −3.8], 160s −0.6pp [−3.2, +1.9].
- **Table 2 has no same-clip full-precision row** (the 1680 Phase 4 rows
  are 12 quantized conditions x 140 clips only).

**Plan, each step gating the next** (decided before seeing any new numbers):

1. *Length cliff, full precision* (`scripts/phase8_length_cliff_eval.py`):
   both models, the same 140 native clips, lengths 2/3/5/10/20s x
   start/middle/end x padding {noise, fbankpad}, plus a native row per
   clip. `fbankpad` places the native log-mel frames inside zero frames,
   the exact padding both checkpoints were trained with, so it extends
   length without adding any new acoustic content. Inputs are built in
   memory (`src/ssmquant/data/length_variants.py`, noise seeded per item),
   so no new .wav files ship. Rows are appended and flushed per clip.
2. *Quantization vs length*, only at lengths where AuM's full-precision
   accuracy is clearly above chance after step 1. Pre-registered test per
   length: (AuM FP − AuM Q) − (AST FP − AST Q), paired on clip,
   cluster-bootstrapped on source clip. FP rows are produced in the same
   job. If no such length exists, the cliff location itself is the H1
   result and this step is skipped.
3. *Δ/h quantizer variants, native length*: fraction of Δ rounding to
   exactly 0 at 8/6/4-bit; Δ with an unsigned quantizer and with
   percentile clipping; h with a per-channel scale; plus the missing FP
   row on the 140 clips.

Not decided yet: a position-embedding variant for AuM (no principled
"extrapolate" option exists for FlexiPosEmbed). Added only if step 1
shows the collapse survives fbankpad, i.e. is not about noise.

## 2026-10-19 — Phase 7: paper draft written and compiled (`paper/`)

Every number in the draft is pulled directly from the committed results
files (`results/phase1_*_3pc*`, `results/phase3_*_3pc.jsonl`,
`results/phase6_phase4_bootstrap.json`, `results/phase4_state_divergence_
native_summary.json`) -- none typed from memory. Structured around H1
(Table 1 / Figure 1, from the 2026-10-07 Phase 3 3pc entry) and H2
(Table 2 / Figure 2, from the 2026-10-19 Phase 4 + Phase 6 extension
entries above).

**Related work citations verified before writing, not assumed**: web
search confirmed exact arXiv IDs and author lists for all 7 references
(Mamba, AST, AuM, Speech Commands, GPTQ, MambaQuant, Quamba2) -- MambaQuant
and Quamba2 are a real, important find: both are 2025 PTQ *recipes*
specifically for the Mamba family, and Quamba2 already reports "massive
outliers" in the scan's state/activations and applies special handling to
$B,C$. This is complementary to, not scooped by, our result: those are
quantizer designs, not a tensor-isolated root-cause ablation, and neither
studies input length. The paper's related-work section says this
explicitly rather than ignoring the overlap.

**Compile toolchain**: no local LaTeX was installed; installed `tectonic`
(a self-contained, dependency-fetching LaTeX engine) via `brew install
tectonic` rather than a full MacTeX/BasicTeX distribution, specifically
so the draft could be verified to actually compile before calling it
"arXiv-ready" rather than trusting untested `.tex`.

**One real bug caught by actually rendering the output, not just
compiling it**: the first `twocolumn` draft came out to 6 pages (over the
brief's 1-3 page target) at `[11pt]` single-column -- fixed by switching
to `[10pt,twocolumn]` with tighter margins, landing at exactly 3 pages.
Separately, rendering Figure 2 (`figures/phase6_phase4_accuracy_vs_bits.pdf`)
to a PNG and inspecting it directly (not just trusting the LaTeX compiled
without error) revealed its own title was being clipped by matplotlib
at the source -- too long for the figure's canvas width, cut off mid-word
("95%)" missing) regardless of how it was scaled in LaTeX. Fixed at the
source (`scripts/phase6_phase4_bootstrap.py`'s title string shortened)
and regenerated, not patched around in the paper.

Output: `paper/main.tex`, `paper/refs.bib`, `paper/figures/` (self-
contained copies of the two cited figures), `paper/main.pdf` (committed
for convenience -- small, 92KB). Rebuild with `tectonic main.tex` from
`paper/`.

## 2026-10-19 — Phase 5 dropped: Mamba-based-HuBERT has no public checkpoint

Checked before writing any code (same discipline as every other phase --
verify checkpoint availability before building around it). The repo
(https://github.com/hckuo145/Mamba-based-HuBERT) and its paper ("An
Exploration of Mamba for Speech Self-Supervised Models," ACL 2026,
arXiv:2506.12606) provide only **training code**: a vendored fairseq
fork with `run_hubert_*.sh` pretraining scripts (MFCC k-means ->
iteration-1 HuBERT-Mamba pretrain on LibriSpeech -> feature extraction ->
k-means on those features -> iteration-2 pretrain) and an `s3prl-mamba`
fork for downstream fine-tuning/eval. No release, no tag, no checkpoint
file, no Hugging Face model card, no download link anywhere in the repo
tree or the paper itself -- confirmed via GitHub's API (0 releases, 0
tags) and a direct read of the arXiv abstract page, which states only
that "the codebase is available," not that checkpoints are.

Reproducing this would mean running HuBERT-style SSL pretraining from
scratch -- the original HuBERT paper's base model pretraining was a
32-GPU, multi-day job on LibriSpeech-960h. That's a different order of
magnitude from every other GPU job this project has run (all inference
or fine-tune-scale, completed on a single free/cheap GPU in minutes to a
few hours). Not attempted.

**Decision (user's call, offered three options: drop / substitute a
different Mamba speech-SSL model with a real public checkpoint / attempt
the pretraining anyway): drop Phase 5.** The brief already marked it a
stretch goal; this is now a documented, verified reason why, not a
silent skip. Phases 0-4 and 6 remain the project's full experimental
record for the brief's core H1/H2 hypotheses.

## 2026-10-19 — Phase 6 extended to cover Phase 4 (local, no GPU)

`scripts/phase6_bootstrap_slopes.py`'s own docstring flagged this: it only
covered Phase 1/3 since Phase 4 hadn't landed when it was written. New
script `scripts/phase6_phase4_bootstrap.py` runs a real nonparametric
bootstrap (not a Wilson fallback -- Phase 4's native-length re-run has
full per-clip rows for all 12 conditions, unlike Phase 1's lost-per-clip
3pc baseline) over `results/phase4_aum_ablation_native.jsonl`, and a new
`plot_accuracy_vs_bits` figure function in
`src/ssmquant/analysis/figures.py` (bit-width on the x-axis instead of
length -- Phase 4 is a single-length x 4-target x 3-bit-width grid, not a
length sweep, so the existing `plot_accuracy_vs_length` doesn't fit).

**95% bootstrap CIs confirm the point estimates aren't noise**: state h's
8-bit CI is [0.771, 0.893] -- doesn't overlap A's [0.943, 0.993] or B,C's
[0.929, 0.993] at the same bit-width, so h's degradation is already
real and significant at the mildest quantization tested, not within
sampling noise of the other three targets. Δ's 6-bit CI [0.829, 0.936]
vs. its own 4-bit CI [0.129, 0.257] -- no overlap, confirming the cliff
is real, not an artifact of n=140 being too small to see sampling
fluctuation. Output: `results/phase6_phase4_bootstrap.json`,
`figures/phase6_phase4_accuracy_vs_bits.pdf`. 38/38 unit tests still pass
(no changes needed to `bootstrap.py` itself, only a new figure function).

## 2026-10-19 — Phase 4 native-length RE-RUN (Modal, L4): h and Δ are both fragile, just at different bit-widths; A and B,C stay robust everywhere

The 2026-10-13 entry's own "not decided" section flagged the fix needed:
that run's n=5 sample covered only 2 distinct words per extended length,
so nothing there was a firm estimate. Extended lengths are already at
AuM's full-precision chance floor (Phase 1/3) and add no information
regardless of sample size, so this re-run is **native length only**, using
the full, already-built, class-balanced manifest (`results/phase1_eval_manifest.json`,
not the `_1pc`/`_3pc` budget-scoped variants) filtered to `length_sec ==
"native"`: 140 clips, exactly 4 per word across all 35 classes. State
divergence is logged for every clip (not a subset) since native clips are
cheap. Same 12 conditions, same calibration set, Linears still full
precision -- only the grid's sample composition changed.

**Getting a GPU for this took most of the elapsed time, not the eval
itself.** Thunder Compute (used for the first Phase 4 run before this one)
had its account deactivated over a billing issue and the user chose to
stop using it entirely rather than resolve it; DSMLP was ruled out after
its pod was destroyed twice mid-session when Claude Code's TUI was run
over nested SSH (see the 2026-10-07/08 entry). Checked next, in order:
Kaggle free tier (T4, compute 7.5 -- below AuM's mamba_ssm/causal_conv1d
Ampere+ requirement), Colab free tier (A100/L4 grayed out, only T4
offered, same 7.5 wall), Lightning AI (L4 available and affordable, but
requires a card on file and the user declined), Azure (has credits, but
quota registration ("Microsoft.Compute resource provider isn't
registered") blocked provisioning and also wanted a card). Landed on
**Modal**: $30 free credit, L4 GPU (Ada, compute 8.9, clears the Ampere+
wall), driven directly from local Bash via its Python SDK/CLI -- no SSH
relay, no card entered. User's explicit standing instruction before going
to sleep: autonomously `modal app stop` if spend approached $25 of the
$30 (leaving $5), since they'd be unavailable to confirm. Final metered
cost: **$1.34** -- the stop threshold was never approached.

**Two real bugs hit and fixed in `scripts/modal_phase4_app.py`** (beyond
the usual porting friction already documented for every other provider):
1. **Many-small-files staging bottleneck.** The first `run_gate` attempt
   hit a 600s function timeout with zero diagnostic output, because
   `subprocess.run(..., capture_output=True)` buffers everything until
   exit. Removing `capture_output` (letting output stream live, same as
   every other Phase 4 run script) revealed the real cause: copying the
   ~85k individual files of the extracted Speech Commands dataset from a
   Modal Volume mount into a *cold* container is slow -- `setup_data`'s
   own identical-looking copy had been fast only because it ran in the
   same warm-cache container that had just written those files. Fixed by
   storing the dataset and processed manifest as single `.tar.gz`
   archives on the volume and extracting them locally inside each
   container, instead of copying directory trees over the mount.
2. **Stale Docker image layer cache.** `run_native_ablation`'s first real
   attempt failed immediately (`cp: ... phase4_aum_ablation_native_eval.py:
   No such file or directory`) because the image's `git clone` layer had
   been built and cached *before* that script was ever pushed to GitHub
   this session -- Modal only invalidates a cached layer when the command
   *string* changes, not when the remote repo does. Fixed by pinning the
   clone to an exact commit SHA (`REPO_COMMIT`) and changing the clone
   command to `git clone ... && git checkout -q {REPO_COMMIT}`, so bumping
   that constant after every push that matters changes the cache key.
   (Also had to distinguish `modal run --detach`'s local "completed, exit
   code 0" -- which can just mean the local connection dropped, not that
   the remote job finished -- from the real signal, `modal app list`'s
   state + stop timestamp and `modal app logs <id>`.)

**Results** (`results/phase4_aum_ablation_native.jsonl`, 1680 rows = 12
conditions x 140 clips; `results/phase4_state_divergence_native_summary.json`,
produced by `scripts/phase4_summarize_native.py` from the raw 96MB
per-timestep trace file, which is gitignored and kept only on the Modal
volume / local disk, not pushed):

| condition | accuracy (n=140) | condition | accuracy (n=140) |
|---|---|---|---|
| Δ 8-bit | 95.71% (134) | A 8-bit | 97.14% (136) |
| Δ 6-bit | 88.57% (124) | A 6-bit | 97.14% (136) |
| Δ 4-bit | **19.29% (27)** | A 4-bit | 95.00% (133) |
| B,C 8-bit | 96.43% (135) | state h 8-bit | **83.57% (117)** |
| B,C 6-bit | 96.43% (135) | state h 6-bit | **30.71% (43)** |
| B,C 4-bit | 96.43% (135) | state h 4-bit | **7.86% (11)** |

State divergence (`||h_quantized - h_full_precision||`, flattened across
every clip x layer x direction x timestep, n=436,800 values per
condition):

| condition | median | mean | p90 | max |
|---|---|---|---|---|
| Δ 8/6/4-bit | 0.0078 / 0.0279 / 0.1619 | 0.77 / 2.35 / **5.66** | 2.51 / 8.62 / 19.66 | 23.3 / 47.8 / **126.8** |
| A 8/6/4-bit | 0.0094 / 0.0344 / 0.1740 | 0.03 / 0.12 / 0.71 | 0.09 / 0.34 / 2.25 | 0.4 / 1.3 / 8.1 |
| B,C 8/6/4-bit | 0.0156 / 0.0636 / 0.2621 | 0.07 / 0.29 / 1.34 | 0.27 / 1.13 / 5.33 | 3.6 / 5.4 / 20.3 |
| state h 8/6/4-bit | **0.3929 / 1.1276 / 2.4996** | 3.35 / 6.04 / 7.92 | 12.3 / 21.5 / 24.5 | 44.3 / 75.8 / 102.9 |

**Findings:**
1. **The 2026-10-13 ordering (h > Δ >> A ≈ B,C) holds up, and is much
   clearer at n=140 than it was at n=5** -- but the properly-sampled data
   reveals a shape the thin sample couldn't show: **h and Δ are both
   fragile, just at different bit-widths, not a strict monotonic ranking
   at every level.** State h degrades gradually and is already visibly
   hurt at the mildest quantization tested (83.6% at 8-bit, vs. a ~96-97%
   full-precision-adjacent baseline for every other target at 8-bit); Δ
   stays essentially intact through 6-bit (88.6%, only 7pp off its own
   8-bit number) and then falls off a cliff specifically between 6 and
   4-bit, landing close to state h's 4-bit collapse (19.3% vs. 7.9%). A
   and B,C are essentially untouched at *every* bit-width tested (95-97%
   throughout) -- B,C's accuracy is identical (96.43%) at all three
   bit-widths, meaning its quantization error isn't flipping any
   predictions in this regime at all.
2. **The divergence shape explains why Δ's failure is a cliff and h's is
   a slope.** h's median divergence rises smoothly and is already an
   order of magnitude above Δ/A/B,C at 8-bit (0.39 vs 0.008-0.016) --
   consistent with error accumulating at *every* timestep once h itself is
   quantized. Δ's divergence is heavy-tailed instead: its *median* at
   4-bit (0.16) is actually lower than A's and B,C's medians at 4-bit
   (0.17, 0.26), but its *mean* and *max* are the largest of any
   condition at any bit-width (5.66 mean, 126.8 max) -- most timesteps are
   barely perturbed, but a minority blow up catastrophically. That's
   consistent with Δ gating `exp(Δ·A)` in the discretization: most of the
   time a quantization error in Δ is harmless, but specific input-dependent
   values apparently push the recurrence into a regime where small Δ
   errors get amplified, and 4-bit pushes enough timesteps into that
   regime to break the whole clip.
3. **Does not re-test "divergence doesn't compound with length"** -- this
   run is native-length only by design (see above), so that 2026-10-13
   finding is carried forward unchanged, not re-verified here.

**Not decided (scope calls for the user)**: a relative divergence metric
(`||h_q - h_fp|| / ||h_fp||`) would separate "h has large divergence
because it's a large tensor" from "h has large divergence because
quantizing it is uniquely damaging" -- not computed here. Also unexplored:
whether Δ's heavy-tailed blowups cluster on specific channels/timesteps
(would need per-channel, not per-tensor, divergence logging to check).

## 2026-10-13 — Phase 4 grid COMPLETED (deepdiver, McAuley lab): the recurrent state h is the fragile tensor, divergence does not compound with length

Third attempt, first to finish. Ran on the McAuley lab's shared server
(deepdiver, RTX A6000, compute 8.6, GPU 5 only via
`CUDA_VISIBLE_DEVICES=5`, reserved in the lab channel). Launched in a
detached tmux session under `setsid nohup`; the controlling Claude Code
session restarted mid-run and the job was unaffected -- a plain Linux box
has no DSMLP-style pod lifetime to lose. 12:29 -> 15:42 PDT, `EXIT=0`.

**Setup deviations from `scripts/phase0_setup_env.sh`** (no sudo, no
system python3.10, no conda on this box):
- Python 3.10.17 from a standalone `uv` (0.6.14) binary, both installed
  under the repo's own `.tools/` (gitignored via `.git/info/exclude`),
  venv at `.venv/`. Has `Python.h`, so Triton's JIT works.
- Had to pin `setuptools==69.5.1`: the venv's default setuptools (84)
  no longer ships `pkg_resources`, which causal_conv1d 1.1.3.post1's
  `setup.py` imports -- `metadata-generation-failed` otherwise.
- `causal_conv1d` and `mamba_ssm` (1.1.3.post1) both installed from their
  prebuilt cu118/torch2.1/cp310 GitHub wheels (system nvcc is 13.2; nothing
  compiled). Same order as before: ViM patch copied over mamba_ssm, then
  AuM's requirements.txt (pins transformers back to 4.35.2), then
  `pip install -e .`. 38/38 unit tests pass.
- AuM cloned at commit `b0eb85d595c4f079606dfff4f4c6f709caafa858`
  (first time this is pinned anywhere -- see the 2026-09-30 entry's "pin
  exact commit hashes" note).
- Both Phase 4 scripts must be copied into `third_party/Audio-Mamba-AuM/`
  and run from there (their docstrings say so; running from `scripts/`
  fails on `import src.models`).
- Rebuilt `results/phase1_eval_manifest_1pc.json` is byte-identical to the
  committed one -- same 455 clips as Phases 1/3.

**Gate re-run on this hardware: PASSED** (4th pass, 3rd GPU type).
`max_abs_diff` 1.19e-6 at native (128 frames), 6.20e-6 at 15998 frames
(tolerance 1e-2). One unquantized 160s clip: 38.1s (A30: 31.9s, Thunder
Compute A6000: 85.7s). This run's real output replaces the reconstructed
`results/phase4_quantized_scan_validation.json`; log in
`results/phase4_run_logs/phase4_gate_deepdiver.log`.

**Grid cost**: 11,531s total. Δ/B,C conditions ~755-763s each, A ~667-671s,
state ~1629-1684s (quantizes h at every timestep, ~2x the others).
Per-condition timings in `results/phase4_run_logs/phase4_ablation_1pc_deepdiver.log`.

**Results** (`results/phase4_aum_ablation_1pc.jsonl`, 300 rows = 12
conditions x 5 lengths x 5 clips; tables reproduced by
`scripts/phase4_summarize.py`). Phase 4 has no unquantized condition of
its own, so the bracketed full-precision count is Phase 1's per-clip
result on the *exact same wav files*
(`results/phase1_aum_full_precision_1pc.jsonl`):

| condition | native [FP 5/5] | 20s [FP 0/5] | 40s [FP 0/5] | 80s [FP 0/5] | 160s [FP 0/5] |
|---|---|---|---|---|---|
| Δ 8-bit | 5/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| Δ 6-bit | 4/5 | 1/5 | 2/5 | 1/5 | 2/5 |
| Δ 4-bit | **0/5** | 0/5 | 0/5 | 1/5 | 1/5 |
| A 8/6/4-bit | 5/5, 5/5, 5/5 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 1 |
| B,C 8/6/4-bit | 5/5, 5/5, 5/5 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| state h 8-bit | **3/5** | 1/5 | 0/5 | 0/5 | 0/5 |
| state h 6-bit | **0/5** | 0/5 | 0/5 | 0/5 | 0/5 |
| state h 4-bit | **1/5** | 0/5 | 0/5 | 0/5 | 0/5 |

State divergence `||h_quantized - h_full_precision||`
(`results/phase4_state_divergence_1pc_summary.json`; median over every
non-zero layer x direction x clip trace, 2 clips per cell):

| target | 8-bit (20s / 160s) | 6-bit (20s / 160s) | 4-bit (20s / 160s) |
|---|---|---|---|
| Δ | 5.2e-3 / 4.6e-3 | 1.9e-2 / 1.6e-2 | 0.28 / 0.31 |
| A | 1.7e-2 / 1.8e-2 | 6.4e-2 / 7.7e-2 | 0.35 / 0.38 |
| B,C | 1.8e-2 / 1.9e-2 | 7.9e-2 / 8.9e-2 | 0.48 / 0.50 |
| state h | 0.55 / 0.53 | 1.64 / 1.70 | 4.16 / 4.06 |

**Findings:**
1. **Which tensor drives degradation: the recurrent state h, then Δ.**
   At native length -- the only place with accuracy headroom (FP 5/5) --
   quantizing h already costs accuracy at 8 bits (3/5) and destroys it at
   6 and 4 bits (0/5, 1/5); Δ holds at 8 bits, slips at 6 (4/5), and
   collapses at 4 (0/5). A and B,C are untouched at every bit-width
   (5/5). The divergence metric ranks them the same way: h's divergence
   is roughly 8-100x the other three's at every bit-width (smallest gap:
   4-bit h 4.16 vs 4-bit B,C 0.48 at 20s). Directionally
   consistent with brief hypothesis H2 (SSM-specific tensors matter), and
   specifically points at h and Δ rather than A or B,C.
2. **Divergence does not compound with length.** Within a sequence, every
   trace reaches a plateau almost immediately and stays there:
   last-10%/first-10% ratio is 0.75-1.2 at every extended length for
   every condition except A 4-bit at 20s/40s (1.45, 1.26 -- shrinking
   back to 1.11 by 80s/160s; the larger 1.9-2.8 ratios appear only at native
   length, where "first 10%" is the first ~6 of 65 tokens, i.e. warm-up).
   Across lengths, the plateau level is flat from 20s to 160s (table
   above). So quantization error is bounded, not accumulating. A plausible
   reason, not tested: in this checkpoint Δ ≈ softplus(dt_proj.bias) ≈
   0.69 and A ≈ -1 for most channels (see below), so `exp(Δ·A)` ≈ 0.5 --
   the state forgets about half of itself every step, which also caps how
   long any error can persist.
3. **Extended-length accuracy says nothing about quantization.** FP is
   already 0/5 on these exact wavs at 20-160s (Phase 1's floor effect);
   the scattered 1-2/5 "hits" under Δ-6bit etc. are at or near chance and
   are not read as improvements.

**Is n=5 enough? No, not for a firm conclusion.** Each accuracy cell is 5
clips; the divergence cells are 2 clips. Worse, the script takes the
*first 5* manifest items per length, and because the manifest lists each
source word's start/middle/end variants together, every extended length
covers only **2 distinct words** ("three", "yes"). Native length has 5
distinct words (left, seven, six, three, yes). The *ordering* (h > Δ >>
A ≈ B,C) is consistent across both metrics and all three bit-widths,
which is why it's reported as a finding at all, but specific numbers like
"state 8-bit = 3/5" should not be quoted as an accuracy estimate.
Also: (a) all calibration scales are computed at native length and reused
at every length -- h's range at 160s may exceed it and clip; (b)
divergence is an absolute L2 norm, not normalized by `||h_fp||`.

**Exactly-zero divergence traces are real, not a bug** (investigated
before trusting anything): layers 2, 3, 4 have zero divergence under
*every* condition, including 4-bit state quantization. Their
`x_proj` B/C weight rows are ~2.4e-38 in the checkpoint itself, so their
SSM state never leaves zero (and quantizing 0 gives 0). Under A
quantization, layers 7, 22, 23 are also zero: every A entry there is
exactly -1 (untrained `A_log = 0`), which per-tensor quantization
(amax = 1, scale = 1/qmax) represents exactly. Side observation from
the same check: `dt_proj.weight` is ~2e-38 in 17 of 24 layers, i.e. Δ is
essentially input-independent in most of this checkpoint -- worth knowing
before reading too much into "Δ quantization" as a selectivity story.

**Data handling**: `results/phase4_state_divergence_1pc.json` is 318MB
(over GitHub's 100MB limit) -- kept only on deepdiver
(`/home/yunicorn/ayush_work/audio-ssm-quant/results/`) and gitignored.
`scripts/phase4_summarize.py` turns it into the committed 2.2MB
`results/phase4_state_divergence_1pc_summary.json` (per-trace mean,
first/last-10%, max, final), which is enough to re-derive every number
above.

**Not decided (scope calls for the user)**: if this result is worth
firming up, the cheapest high-value next run is more *distinct* clips at
native length only (seconds per clip, and it's the only length with
headroom), with stratified rather than first-N selection; plus a
relative divergence metric (`||h_q - h_fp|| / ||h_fp||`).

## 2026-10-08 — Phase 6: bootstrap CIs, slope fits, figures (local, no GPU
needed, runs on Phase 1/3's already-real data)

While Phase 4's ablation grid is blocked on GPU infrastructure (lost
twice -- Thunder Compute's account got deactivated mid-run, then DSMLP's
pod got destroyed mid-session, likely tied to interactive-session
lifetime -- see entries below), Phase 6 doesn't need a GPU at all: it's
pure analysis over result files Phases 1 and 3 already produced for
real. Built `src/ssmquant/analysis/{bootstrap,slope_fit,figures}.py` and
`scripts/phase6_bootstrap_slopes.py`, with 15 new unit tests
(`tests/test_bootstrap.py`, `tests/test_slope_fit.py`) before trusting
any number computed from real data -- same discipline as every other
phase's gate.

**Two different kinds of interval, used honestly depending on what
survives**: Phase 3's 3pc quantized grid still has real per-clip rows, so
those get a genuine nonparametric bootstrap (resample clips with
replacement, 10000 resamples). Phase 1's matching 3pc full-precision
baseline only has aggregate accuracy (its per-clip rows were lost to a
process mistake earlier this session -- see the 2026-10-07 entry below),
so it gets a Wilson score interval from the surviving (k, n) counts
instead -- deliberately not a plain normal approximation, which breaks
down exactly where several of this project's real numbers sit (p near 0,
e.g. AuM's accuracy at extended lengths). The script's own output labels
every interval with which method produced it; they are not read as
equivalently precise.

**Slope fits** (accuracy vs log10(length), the four extended lengths
only -- native is excluded, see slope_fit.py's docstring for why mixing
it in would conflate "no synthetic noise" with "short length") turn the
qualitative floor-effect finding into actual numbers:

| | full-precision slope | W8A16 slope (95% CI) | W4A16 slope (95% CI) |
|---|---|---|---|
| AST | -0.612 acc/decade | -0.607 [-0.670, -0.544] | -0.554 [-0.616, -0.491] |
| AuM | -0.040 acc/decade | -0.043 [-0.085, -0.002] | -0.022 [-0.064, +0.020] |

AuM's slope is roughly **15x shallower** than AST's, quantifying what the
figures already showed qualitatively. Interestingly, AuM's W8A16 slope CI
*barely* excludes zero (upper bound -0.002) while W4A16's CI straddles
zero -- a faint, condition-dependent residual trend even within the
already-collapsed regime, not nothing, but nowhere near AST's clearly
nonzero degradation. Consistent with, and a sharper version of, the
floor-effect finding already in DECISIONS.md -- not a new result,
a more precise statement of the same one.

Three figures written to `figures/` (vector PDF): `phase6_accuracy_vs_
length_{ast,aum}.pdf` (full-precision vs W8A16 vs W4A16, each model) and
`phase6_fullprecision_ast_vs_aum.pdf` (the headline comparison). The AuM
figure in particular makes the floor effect immediately legible: all
three conditions collapse onto nearly the same near-chance line by 20s,
visually inseparable from each other, next to AST's clean fan of curves.

A secondary "matched check" (`results/phase6_bootstrap_slopes.json`'s
`matched_check_1pc` key) re-runs the same bootstrap methodology on the
1-clips/class round's full-precision baseline, which DOES still have
per-clip data there (only the 3pc round's baseline was lost) -- a fully-
bootstrapped, same-methodology cross-check at a different (smaller)
sample size, not just the Wilson-interval fallback.

Not yet included: Phase 4's ablation results (not done yet) and formal
significance tables beyond what's in the JSON output -- can extend this
script once Phase 4 lands rather than rewriting it.

## 2026-10-07/08 — Phase 4 blocked twice on infrastructure, not code:
Thunder Compute account deactivated mid-run, then DSMLP pod destroyed
mid-session

Two separate GPU-provider failures, neither a bug in this project's own
code (the Phase 4 gate had already passed cleanly before either
incident):

1. **Thunder Compute**: mid-way through the real (scoped-down, 5-clips/
   length) Phase 4 ablation grid run (~57 min of ~2.7hr estimated total
   elapsed, progressing normally), the account was deactivated by
   Thunder Compute for a billing/payment issue. `tnr status` started
   reporting "No instances found" and an account-deactivated warning --
   the instance was gone, not something recoverable from this side. No
   results had been written yet (the script only writes its output files
   at the very end, after all 12 conditions finish), so nothing was lost
   that hadn't already been lost by the run not completing. User decided
   to stop using Thunder Compute entirely rather than resolve the billing
   issue, and switched to DSMLP (UCSD's own GPU cluster, free for
   students/coursework, no billing concerns).

2. **DSMLP**: got a pod with an NVIDIA A30 (compute capability 8.0,
   clearing AuM's Ampere+ requirement -- confirmed via `nvidia-smi
   --query-gpu=name,compute_cap`), running in MIG mode with a ~12GB
   slice. Home directory is persistent NFS storage (survives pod
   restarts, unlike Thunder Compute's always-fresh-instance model) --
   genuinely useful, since environment setup only needs to happen once.
   Installed Claude Code inside a pod (per DSMLP's own login-banner
   guidance that agentic coding tools should run inside containers, not
   on the login node) to drive the GPU work directly from there instead
   of relaying commands through chat. It worked, briefly and well: built
   the venv, re-validated the Phase 4 gate for real on this hardware
   (PASSED, matching Thunder Compute's numbers: `5.72e-6` max_abs_diff;
   notably the 160s-length path ran ~2.7x FASTER on this A30 than on
   Thunder Compute's A6000 -- 31.9s/clip vs 85.7s/clip, hardware/driver-
   dependent, not something to read into further), and launched the real
   ablation grid as a properly detached background process (`setsid
   nohup ... &`, logging to the persistent NFS home). Then, twice, the
   **pod itself got destroyed** mid-session while Claude Code's
   interactive TUI was active -- not just a disconnected shell, the
   whole pod (taking the just-launched background job with it,
   regardless of how well-detached it was, since detaching from a
   terminal session doesn't survive the container itself being torn
   down). Root cause not confirmed, but the pattern (pod death
   immediately coinciding with terminal rendering/escape-sequence
   garbage over this double-hop SSH-into-login-node-then-into-pod
   connection) points at DSMLP tying a pod's lifetime to its originating
   interactive launch session, with the TUI's heavy redraw/control-
   sequence traffic over a flaky nested connection being what breaks
   that session. Abandoned running Claude Code's TUI inside the pod for
   this reason; reverted to the same plain-command relay pattern used
   successfully for Thunder Compute (user runs exact commands given in
   chat, pastes output back) for any future DSMLP GPU work.

**Current state**: Phase 4's ablation grid has not successfully completed
on either provider. The code is correct (gate passed 3 times total now,
across two different GPU generations) -- this is purely an availability/
infrastructure problem, to be retried on DSMLP with the plain-command
pattern rather than the TUI-in-pod approach, whenever GPU time is next
available.

## 2026-10-07 — Phase 4 built and gate-validated; real timing kills my own
cost estimate by ~2 orders of magnitude, scope decision needed before
running anything

Built `src/ssmquant/models/aum_quantized_scan.py` (a step-by-step Python
port of `selective_scan_ref`, generalized to fake-quantize exactly one of
{delta, A, BC, state} at the point it's used, plus parallel-trajectory
state-divergence tracking), `scripts/phase4_validate_quantized_scan.py`
(the required gate), and `scripts/phase4_aum_ablation_eval.py` (the full
12-condition grid: 4 targets x bits in {8,6,4}, matching the pre-existing
`configs/quant/ssm_{delta,A,BC,state}.yaml` scaffolding exactly). Design
approved via a plan review before writing any code (see
`/Users/ayushurs/.claude/plans/dynamic-honking-crane.md`): ablate one
tensor at a time, full-precision Linears throughout (isolates the SSM-
internal effect from Phase 3's already-explored Linear-layer axis),
per-timestep divergence as the headroom-surviving metric Phase 3's
floor-effect finding motivated.

**Gate: PASSED cleanly.** `max_abs_diff = 1.4e-6` at native (128 frames),
`5.7e-6` at extended (15998 frames, Phase 1's 160s condition) -- both
far inside the 1e-2 tolerance, consistent with (better than) Phase 2's
3-5e-5 finding for the reference scan alone. The new step-loop
reimplementation is numerically correct even at 16x the length Phase 2
directly tested.

**Real cost blew past my own estimate by ~2 orders of magnitude.** The
gate also measured real per-clip wall-clock cost (the actual point of
running it before committing to a grid): 0.92s at native (128 frames),
**85.68s at 160s (15998 frames) -- for ONE clip, no quantization
overhead.** My plan's own guess ("likely fine at 1 clip/class... nowhere
near AST's attention-driven blowup") was wrong -- extrapolating this
per-frame rate (~0.0054 s/frame, roughly linear in sequence length, as
expected for a per-timestep Python loop) across the brief's 1pc clip
counts (35 native + 105 each at 20/40/80/160s) gives **~4.7 hours per
condition, ~56 hours for the full 12-condition grid.** Completely
impractical, and this is almost entirely the 160s length's cost (105
clips x 85.68s ≈ 2.5 hours, more than half the per-condition total by
itself) -- 20/40/80s are each proportionally expensive too, just less
extreme. Actual ablation runs (which quantize, and for the small
divergence-logging subset, run an extra parallel unquantized trajectory)
will be slower still than this baseline measurement, not faster.

**Stopped here rather than committing to a sample size unilaterally** --
per the approved plan's own "report real cost before scaling" step, and
given how far off the going-in guess was. Deleted the GPU instance
(idle while a scope decision is pending) rather than leave it running;
re-provisioning from a cold instance is a known ~10 min cost now, cheap
relative to the decision at hand. The gate's own result file
(`results/phase4_quantized_scan_validation.json`) wasn't copied back
before deletion -- reconstructed from the run's own printed output
(captured in full before the instance was torn down), not re-estimated
or fabricated; same near-miss as earlier Phase 1/3 baseline-file losses
this session, caught immediately and recovered from real data rather
than repeated blind.

Options on the table for the user (not yet decided): cut clips/length
drastically (e.g. 3-10 instead of 35-105, bringing the full grid to
~1.6-5.4 hours depending on count); drop the 160s length specifically
(it alone is >50% of the cost); cut bit-widths tested from 3 to 1 (e.g.
only the most aggressive 4-bit, cutting conditions from 12 to 4); or
some combination. Whichever is picked, this entry should be updated with
the actual chosen scope and the real grid results once run.

## 2026-10-07 — Phase 3 re-run at 3x sample (3 clips/class): a real signal
for AST, floor effect confirmed (not just noise) for AuM, a repeated
process mistake

The 1pc (1 clip/class) Phase 3 round left two things unresolved: a
floor-effect confound for AuM (full-precision already near-chance at
20s+, so quantization's incremental damage couldn't be isolated) and
lost per-clip result files from a process mistake (GPU instance deleted
before scp'ing results back). User explicitly chose to re-run at 3
clips/class (a "moderate bump") over the cheaper "just redo 1pc" or the
much pricier "full manifest" options, after being shown the actual
per-clip timing data and a real cost estimate (~2.3hr for AST's grid
alone, dominated by the 160s length group at ~104 of ~140 min -- user
approved running it in full rather than dropping 160s or cutting seeds).

**Gate re-validated on the fresh instance**: PASSED, bit-exact
(`max_abs_diff = 0.0`), confirming the custom AuM forward still matches
the real model after the earlier refactor.

**Two more process slip-ups, both caught and fixed, neither silent**:
1. Built `results/phase1_eval_manifest_3pc.json` locally and tarred the
   wav files it references, but forgot to transfer the manifest JSON
   file itself -- only the audio. First Phase 1 run crashed with
   `FileNotFoundError` on the manifest; fixed by scp'ing the ~316KB file
   directly (now also committed to git, unlike before, so this can't
   recur from a fresh clone).
2. **Repeated the exact "delete before scp" mistake from the 1pc round,
   partially**: copied back and verified both Phase 3 quantized grid
   files (`phase3_ast_quantized_3pc.jsonl`, `phase3_aum_quantized_3pc.jsonl`
   -- 8190 rows each, matching 1365 manifest entries x 6 conditions
   exactly) *before* deleting the instance this time. But the two Phase 1
   full-precision baseline files (`phase1_ast_full_precision_3pc.jsonl`,
   `phase1_aum_full_precision_3pc.jsonl`) were run *earlier* in the same
   session and never scp'd back at all -- only watched live over SSH and
   never revisited before the instance was torn down. Recovered what
   survives: the scripts' own printed per-length aggregate accuracy, saved
   from the task logs into `results/phase1_run_logs/` and parsed into
   `results/phase1_{ast,aum}_full_precision_3pc_summary.json`. The
   per-clip rows for the *full-precision baselines* specifically are
   gone; the per-clip rows for the *quantized grid* (the actual Phase 3
   deliverable) are intact. Lesson still not fully internalized after the
   first occurrence -- worth a standing checklist before any `tnr delete`:
   literally `ls` every results file this session touched, not just the
   most recent script's output.

One informational (non-)incident: the SSH session monitoring the AST
grid disconnected ("Broken pipe") partway through its ~2.3hr run. The
remote python process was unaffected and kept running to completion --
losing the local SSH client doesn't kill a remote process that's already
running, as long as the next check reconnects fresh rather than trying to
reuse the dead session.

**Results, 3pc sample (n=105 at native, n=315 at each extended length --
roughly 1.1-2.8 percentage-point standard error on these proportions,
tighter than the 1pc round's ~3-5pp by the expected sqrt(3) factor)**:

| | native | 20s | 40s | 80s | 160s |
|---|---|---|---|---|---|
| AST full-precision | 1.000 | 0.594 (SE .028) | 0.362 (SE .027) | 0.178 (SE .022) | 0.041 (SE .011) |
| AST W8A16 | 1.000 | 0.587 | 0.365 | 0.175 | 0.041 |
| AST W4A16 | 1.000 | **0.533** | **0.270** | **0.098** | 0.035 |
| AST W8A8 per_tensor (3-seed avg) | 1.000 | 0.587 | 0.346 | 0.171 | 0.044 |
| AST W8A8 per_token | 1.000 | 0.594 | 0.365 | 0.175 | 0.044 |
| AuM full-precision | 0.981 | 0.089 (SE .016) | 0.073 (SE .015) | 0.067 (SE .014) | 0.051 (SE .012) |
| AuM W8A16 | 0.981 | 0.092 | 0.073 | 0.067 | 0.051 |
| AuM W4A16 | 0.971 | 0.079 | 0.083 | 0.064 | 0.064 |
| AuM W8A8 per_tensor (3-seed avg) | 0.981 | 0.087 | 0.088 | 0.089 | 0.056 |
| AuM W8A8 per_token | 0.981 | 0.089 | 0.073 | 0.070 | 0.051 |

**AST: a real, mostly W4A16-specific signal.** Using a normal
approximation for the difference of two proportions (quick heuristic, not
a rigorous test), W4A16's drop vs. full-precision is significant at 40s
(−9.2pp, z≈−2.5) and 80s (−7.9pp, z≈−2.9), borderline at 20s (−6.0pp,
z≈−1.5), and washed out at 160s where AST's own full-precision is
already near its floor. **W8A16 and both W8A8 variants show no
degradation beyond full-precision at any length, within noise.** The
degradation tracks *weight* bit-width specifically (W4A16 is the only
4-bit-weight condition in the grid; every W8A8 variant uses 8-bit
weights) -- this reads as "4-bit weight quantization measurably hurts
AST once the input is far outside its training distribution, 8-bit does
not," not a general quantization-fragility story. Also notable: this
effect is only visible at 20-80s, where AST still has real accuracy
headroom to lose -- it disappears at 160s for the same floor-effect
reason AuM is confounded everywhere.

**AuM: the floor effect is now a confirmed null result, not just an
artifact of a small sample.** At 3x the sample (SE roughly halved from
the 1pc round), every AuM quantized condition remains within ~1 SE of
AuM's own full-precision number at every extended length -- no condition
comes close to the ~2 SE threshold that would indicate a real effect.
This is a *stronger*, not weaker, version of the 1pc round's finding:
tripling the sample did not reveal a quantization-specific signal hiding
under noise, because there wasn't one to find at this length/metric
combination. **Brief hypothesis H1 (quantization hurts AuM more than
AST) is not supported by top-1 accuracy at any sample size tested so
far** -- AuM's length-driven collapse is total and happens regardless of
quantization, leaving literally nothing for quantization to make worse
by this metric.

**Forward-looking implication, now higher-confidence than after the 1pc
round**: detecting AuM-specific quantization sensitivity, if it exists,
will need a metric with headroom below AuM's own chance-level accuracy
floor -- logit margin, softmax entropy, or KL divergence between
quantized and full-precision output distributions, planned for Phase 4.
Top-1 accuracy at extended lengths is not going to show it no matter how
large the sample gets, since AuM's full-precision accuracy is itself
already indistinguishable from chance there.

This 3pc run supersedes the 1pc round as the primary reported Phase 3
result; the 1pc entry below is kept for project history (it's where the
floor-effect hypothesis was first raised, before this run confirmed it).

## 2026-10-06 — Phase 3 grid run (budget-scoped): two data gaps, one process
mistake, and an honest floor-effect finding

**Pre-run validation**: re-ran `scripts/phase3_validate_aum_custom_forward.py`
on a fresh GPU instance after refactoring `aum_quantized_mamba.py` (factored
the forward into `_bimamba_v1_forward_core`, added static per-tensor
calibration support -- `calibrate_bimamba_v1_scales`/
`calibrate_bimamba_v1_scales_by_index`/`apply_bimamba_v1_scales_by_index`,
since the generic hook-based `calibrate_activation_scales` can't observe
AuM's Mamba-internal activations either, same bypass as before). Still
**PASSED, bit-exact** (`max_abs_diff = 0.0` at both native and extended
lengths) -- the refactor didn't change behavior.

**Two data-availability gaps found and fixed, both from `data/` being
gitignored** (correctly -- `data/processed/` alone is 3.8GB, far too large
for git): a fresh GPU clone has the code but none of the actual audio.
1. `scripts/phase3_ast_eval.py`/`phase3_aum_eval.py` read
   `results/phase1_eval_manifest_1pc.json`'s referenced clips from
   `data/processed/phase1_speech_commands/` -- missing. Fixed by tarring
   just the ~1GB the 1pc manifest actually references (not the full
   3.8GB directory) and scp'ing that over.
2. The W8A8-per_tensor conditions' calibration step reads
   `results/phase3_calibration_seed{0,1,2}.json`'s clips from
   `data/raw/SpeechCommands/speech_commands_v0.02/` -- also missing,
   a *different* directory the first fix didn't cover. Only found after
   the manifest fix let the run get further and fail on a *different*
   missing path. Fixed the same way: tarred just the 766 referenced
   files (~24MB) and scp'd those over too.

**Process mistake (own error, not a data/code bug)**: after both grids
finished, deleted the GPU instance (per this project's "never leave an
instance idle" discipline) *before* scp'ing the per-clip result files
(`results/phase3_ast_quantized_1pc.jsonl`, `phase3_aum_quantized_1pc.jsonl`)
back to the local repo -- despite having explicitly written "scp back...
BEFORE deleting the instance" as an instruction to follow. Thunder Compute
instances don't persist storage after deletion, so **the raw per-clip
JSONL rows are gone** and were not committed. What survives: the scripts'
own printed per-condition/per-length aggregate accuracy (stdout logs
preserved at `results/phase3_run_logs/phase3_{ast,aum}_quantized_1pc_stdout.log`,
parsed into `results/phase3_{ast,aum}_quantized_1pc_summary.json` --
condition x length_sec x n x accuracy x elapsed_s, no per-clip
predictions). These summary numbers are real (computed by the scripts
themselves, not reconstructed or estimated by hand) but coarser than the
brief's data model expects, and Phase 6's bootstrap CIs will need the
per-clip rows -- regenerating them means another GPU run (cheap: ~10-15
min total now that the venv setup and both data gaps are known-fixed).

**Results (`PHASE1_CLIPS_PER_CLASS=1` budget scope -- 35 native clips, 105
per extended length, same manifest Phase 1 used; standard error at these
n is ~2-5 percentage points, so treat single-point differences as noise)**:

| condition | length | AST acc | AuM acc |
|---|---|---|---|
| full-precision (Phase 1) | native/20/40/80/160 | 1.00 / 0.686 / 0.362 / 0.143 / 0.076 | 1.00 / 0.114 / 0.048 / 0.086 / 0.076 |
| W8A16 | native/20/40/80/160 | 1.00 / 0.610 / 0.400 / 0.181 / 0.029 | 1.00 / 0.095 / 0.048 / 0.095 / 0.057 |
| W4A16 | native/20/40/80/160 | 1.00 / 0.600 / 0.295 / 0.114 / 0.019 | 1.00 / 0.086 / 0.057 / 0.095 / 0.076 |
| W8A8 per_tensor (3-seed avg) | native/20/40/80/160 | 1.00 / 0.619 / 0.352 / 0.181 / 0.032 | 0.990 / 0.073 / 0.060 / 0.117 / 0.070 |
| W8A8 per_token | native/20/40/80/160 | 1.00 / 0.619 / 0.391 / 0.181 / 0.029 | 1.00 / 0.095 / 0.048 / 0.105 / 0.048 |

**Honest finding, not the hoped-for clean signal**: AuM's own
full-precision baseline is *already* at floor (chance = 1/35 ≈ 0.029)
from 20s onward -- confirming Phase 1's "collapses to near-chance by 20s"
exactly as before. This means there is essentially no accuracy headroom
left for quantization to visibly damage further at this sample size: every
AuM quantized condition sits within ~1-2 standard errors of AuM's own
full-precision number at every extended length. **At this budget-scoped
n, brief hypothesis H1 (quantization hurts AuM more than AST) is
confounded by AuM's length-driven collapse already dominating before
quantization is even applied -- the data cannot distinguish "quantization
made it worse" from "it was already at floor."**

AST, which still has real headroom at these lengths, shows a more legible
(though still noisy) signal: all four quantized conditions sit
consistently *below* full-precision at 20s (~7-9pt) and especially at
160s (~4-6pt, where AST's own full-precision is also fairly collapsed to
0.076 but the quantized conditions push further toward the 0.029 chance
floor, consistently across all four conditions -- not just one). At 40s
and 80s the quantized numbers are noisier and sometimes exceed
full-precision, consistent with sampling noise at n=105 rather than a
real effect.

**Forward-looking implication for Phase 4/6**: since AuM hits a floor
effect in raw accuracy, a softer signal than top-1 accuracy (logit
margin / softmax entropy / KL divergence between quantized and
full-precision output distributions) may be necessary to detect
AuM-specific quantization sensitivity once accuracy itself is saturated
at chance -- worth considering before concluding "no effect" from Phase 3
alone. A full (non-budget-scoped) re-run with every label's clips (not 1
per class) would also directly address the small-n noise problem.

## 2026-10-06 — AuM's fused forward bypasses nn.Linear hooks; wrote a custom forward instead

Before writing `scripts/phase3_aum_eval.py`, traced through AuM's actual
`Mamba.forward()` (bimamba_type='v1', what AuM's "Fo-Bi" checkpoints use)
line by line. Found that `in_proj`, `x_proj`, `dt_proj`, and `out_proj` are
all invoked via raw `.weight` matmuls or a single fused autograd Function
(`BiMambaInnerFn`), never via `nn.Linear.__call__`/`.forward()`. This means
`src/ssmquant/quant/apply.py`'s `ActivationFakeQuantHooks`
(forward_pre_hooks on `nn.Linear`) -- which works correctly for AST --
**never fires for AuM**, silently. No error, no warning: "quantized"
activations would have been bit-identical to full precision, which is
exactly the kind of fabricated-looking result the brief explicitly warns
against (section 12). Caught by reading the code, before any GPU run.

**Why the obvious fix (force AuM's "slow path", which does call some
Linear modules properly) doesn't work**: read that branch too -- it only
implements single-direction Mamba. It never references `A_b`/`conv1d_b`/
`x_proj_b`, so forcing it would silently drop the bidirectional half of
AuM's actual trained checkpoint. Not a viable option.

**What we did instead** (user confirmed: write a custom forward, not scope
down to AST-only): read `BiMambaInnerFn.forward()` directly (it's a ViM
addition, not in upstream `state-spaces/mamba`, so not something `pip
show`/docs would surface) to get the *exact* algorithm, then reimplemented
it in `src/ssmquant/models/aum_quantized_mamba.py`
(`quantized_bimamba_v1_forward`) with `fake_quantize` calls inserted at the
four real activation entry points (input to in_proj/x_proj/dt_proj/
out_proj). The scan itself still uses the real `selective_scan_fn` (fused
kernel, already validated against the reference scan in Phase 2) --
unchanged, since Phase 3 quantizes ordinary linear layers only; Δ/A/Ā/h
are Phase 4's separate ablation target (this split is the literal point of
brief hypothesis H2, not an implementation inconvenience).

**Per-call-site dimension care**: each of the four activation tensors has
a *different* shape convention at the point it's quantized -- e.g.
`hidden_states` going into `in_proj` is `(batch, seqlen, d_model)` (token
dim = -2), but `conv1d_out` going into `x_proj` is `(batch, d_inner,
seqlen)` (token dim = -1, channel-first). Assuming a single dim convention
across all four would have been wrong for at least two of them; each is
checked against its own actual shape in the code, not copy-pasted.

`patch_model_for_quantized_forward`/`unpatch_model` monkey-patch each
`Block.mixer.forward` in-place (temporarily) rather than subclassing or
editing the vendored AuM repo, so the same `AudioMamba` instance can be
reused for the original and quantized forward passes within one script.

**Gate before trusting any Phase 3 AuM number**:
`scripts/phase3_validate_aum_custom_forward.py` runs the custom forward
with `activation_spec={"bits": None}` (no quantization at all) and
compares it against AuM's real fused forward pass on the same input.

**First GPU run (2026-10-06) found a real bug, not a numerical mismatch**:
`quantized_bimamba_v1_forward` crashed with
`AttributeError: 'Mamba' object has no attribute 'D_b'`. Read
`BiMambaInnerFn.forward()` again at the two `selective_scan_cuda.fwd`
call sites (lines 500 and 504 of
`vim-mamba_ssm/mamba_ssm/ops/selective_scan_interface.py`): both the
forward and backward scan calls pass the *same* `D` tensor. For
`bimamba_type='v1'`, the forward and backward directions share a single
`D`, `conv1d`, `x_proj`, `dt_proj`, and `out_proj` -- only `A` differs
(`A` vs `A_b`). A separate `D_b`/`conv1d_b`/`x_proj_b`/`dt_proj_b` only
exist for `bimamba_type='v2'` (`mamba_simple.py` lines 139-165, inside
the `elif bimamba_type == "v2":` branch) -- AuM's checkpoints use v1, so
these attributes never exist on the real module. Fixed by passing
`mamba.D.float()` (not `mamba.D_b.float()`) to both scan calls. Caught by
reading the error (an `AttributeError`, not a silently-wrong number) and
tracing it back to the source before re-running anything on GPU.

**Process note**: the fix was applied locally but not pushed before a
second GPU instance was provisioned to re-run the gate -- that instance's
`git clone` pulled the old (unfixed) code from GitHub and reproduced the
identical `AttributeError`. Caught immediately from the traceback being
byte-for-byte the same as the first failure. Fixed by `scp`-ing the
corrected file directly onto the already-built instance (its venv/build
step doesn't need to be redone for a pure-Python file change under an
editable install) rather than re-provisioning again.

**Second GPU run (2026-10-06), after the fix was actually present on the
instance: PASSED, bit-exact**. `max_abs_diff = 0.0`, `mean_abs_diff = 0.0`,
`mean_rel_diff = 0.0` at both `native_128` (length 128) and
`extended_1998` (length 1998) -- not just under the 1e-2 tolerance, but
exactly zero. This is a meaningfully stronger result than "close enough":
`quantized_bimamba_v1_forward` with `activation_spec={"bits": None}`
produces numerically identical output to AuM's real fused
`BiMambaInnerFn` forward pass, confirming the reimplementation is a
faithful port, not an approximation. Full output in
`results/phase3_aum_custom_forward_validation.json`. The AuM
custom-forward path is now cleared to build the full Phase 3 W8A16/
W4A16/W8A8 quantization grid on top of (next: `scripts/
phase3_aum_eval.py`, analogous to the already-written
`scripts/phase3_ast_eval.py`).

## 2026-10-06 — Phase 3 infrastructure: apply quantization to real models + calibration set (no GPU needed)

`src/ssmquant/quant/apply.py`: applies Phase 2's `fake_quantize` to a real
model's `nn.Linear` layers specifically -- not the SSM-internal tensors
(Δ, A/Ā, B, C, h), which are Phase 4's separate ablation target. This split
is deliberate, not a limitation: brief hypothesis H2 is literally asking
whether degradation comes from quantizing "ordinary linear-layer weights"
(Phase 3) vs. "SSM-specific tensors" (Phase 4), so the two have to be
cleanly separable in the code, not just in the write-up.

**Static vs. dynamic activation quantization** (a real design choice the
brief's config shape implies but doesn't spell out): weight quantization
is always static (a tensor's own per-channel max-abs is deterministic, no
calibration data needed). For activations, `per_tensor` is static --
calibrated once from a held-out clip set and then frozen for every eval
batch, which is what makes "3 calibration seeds" (brief section 6)
meaningful: different seeds draw different calibration subsets, and
`calibrate_activation_scales` lets that vary. `per_token` is dynamic --
computed fresh every forward pass from the actual input, since each real
token's own magnitude is already the tightest possible fit; there's
nothing a fixed calibration scale would improve, and no principled way to
"calibrate" a scale for a token position when different eval lengths have
different numbers of tokens anyway.

`scripts/phase3_build_calibration_set.py`: builds the 256-clip calibration
sets (brief section 6), one per seed, drawn from the **train** split
specifically -- kept deliberately separate from Phase 1's eval manifest
(which samples the **test** split), verified zero overlap by construction.
Calibration data overlapping eval data would make Phase 6's calibration-
sensitivity analysis meaningless. Needed to extend the approach slightly:
only `testing_list.txt`/`validation_list.txt` and the raw `.tar.gz` were
present locally (the Phase 1 word-folder audio was extracted on the GPU
instance, not locally) -- rather than re-extracting the full ~85k-file
train split just to sample from it, the script lists the archive's
contents directly (`tar -tzf`), samples filenames from that list, then
extracts only the ~768 actually-needed files in one pass.

9 new unit tests in `tests/test_apply.py` (toy `nn.Sequential`, no GPU, no
real checkpoint): weight quantization touches every Linear and is a
true no-op at `bits=None`, per-token activation quantization changes
output, per-tensor activation quantization correctly requires calibration
scales (raises otherwise) and runs once given them, hooks remove cleanly,
calibration scale reflects the magnitudes actually seen.

Not yet run against the real AST/AuM checkpoints or the full quantization
grid (W8A16/W4A16/W8A8-per-tensor/W8A8-per-token × both models × Phase 1's
lengths) -- that needs GPU.

## 2026-10-06 — Phase 2 part 2 RUN: reference scan matches fused kernel, Phase 2 complete

Ran `scripts/phase2_validate_reference_scan.py` on another short Thunder
Compute RTX A6000 session (~15 min, deleted immediately after). Needed the
full `third_party/Audio-Mamba-AuM/requirements.txt` installed, not just
torch/causal_conv1d/mamba_ssm as originally planned: `mamba_ssm`'s own
`__init__.py` unconditionally imports `MambaLMHeadModel`, which pulls in
`transformers.generation.GreedySearchDecoderOnlyOutput` -- a class that no
longer exists in whatever `transformers` version pip resolves without the
pin, since it was removed/renamed upstream. The pinned `transformers==4.35.2`
(from AuM's own requirements.txt) still has it. Same root cause as the
numpy issue hit earlier in the project: unpinned transitive dependencies
of an old, pinned package drift out from under it.

**Result**:

| | seqlen | max abs diff | mean abs diff | mean rel diff |
|---|---|---|---|---|
| native | 128 | 3.05e-5 | 2.60e-7 | 1.39e-6 |
| extended | 1998 | 4.96e-5 | 2.64e-7 | 1.30e-6 |

Both ~20x inside the 1e-3 tolerance. Critically, the error does **not**
grow meaningfully between 128 and 1998 timesteps (15.6x more recurrence
steps, <2x more error) -- no evidence of the reference scan accumulating
floating-point error differently than the fused kernel over long
sequences. **The reference scan is safe to use for Phase 4's
SSM-internal-tensor hooking (Δ/A/Ā/h) at every length Phase 1 used.**

**Phase 2 is now fully done**: fake-quant framework + 13 passing unit
tests (no GPU needed), and the reference-scan-vs-fused-kernel validation
(GPU, now run and passed). Ready for Phase 3 (standard quantization grid)
whenever the user wants to proceed.

## 2026-10-06 — Phase 2 part 1: fake-quant framework + unit tests (done, no GPU needed)

`src/ssmquant/quant/fake_quant.py`: `compute_scale`, `fake_quantize`,
`fake_quantize_from_spec`. Per brief section 6, this is simulated
(quantize-then-immediately-dequantize) quantization only -- no real
int8/int4 storage or kernels, matching "Real integer kernels and speedups
are out of scope."

**Design choice**: `per_channel` and `per_token` granularity are
implemented as the *same underlying operation* (max-abs reduced over every
dim except one kept dim), not two separate code paths. They only differ in
which dim convention is kept by caller: output-channel dim for weights,
sequence/token dim for activations. Simpler than maintaining two near-
identical reduction functions, and makes the one thing that matters (which
dim is being preserved) explicit at the call site instead of implicit in
which function name was called.

**Symmetric range**: `qmax = 2**(bits-1) - 1` (e.g. [-127, 127] for int8,
not [-128, 127]) -- every `configs/quant/*.yaml` sets `symmetric: true`, so
asymmetric quantization isn't implemented at all; calling it raises
`NotImplementedError` rather than silently doing the wrong thing.

13 unit tests in `tests/test_fake_quant.py`, all passing locally (no GPU
needed -- pure tensor ops): exact bit-identical passthrough for `bits=None`,
hand-computed known-value check, rounding (not truncation) at a
non-grid-aligned value, clipping (not wraparound) for out-of-range inputs
against a calibrated scale, per-tensor/per-channel/per-token scale shapes
and values, monotonic error-vs-bits sanity check, zero-tensor safety, and
the config-dict wrapper matching direct calls. Removed `tests/test_placeholder.py`
now that real tests exist.

## 2026-10-06 — Phase 2 part 2: reference-scan-vs-fused-kernel validation script (written, not yet run -- needs GPU)

`scripts/phase2_validate_reference_scan.py`: calls `mamba_ssm`'s
`selective_scan_fn` (fused CUDA kernel) and `selective_scan_ref` (pure
PyTorch, hookable) with identical inputs and compares outputs. Brief
section 7: the fused kernel can't be hooked to read Δ/A/Ā/h mid-scan (what
Phase 4's SSM-internal ablations need), so the reference scan has to be
proven numerically equivalent to what the model actually trained/evaluated
with before any ablation result built on it is trustworthy.

Checked `mamba_ssm==1.1.3.post1`'s actual source (the pinned version from
Phase 0) directly from GitHub rather than guessing: `selective_scan_fn` and
`selective_scan_ref` share an identical call signature, so this is a
straightforward side-by-side comparison, not a reimplementation. Input
shapes/construction (`d_inner=1536`, `d_state=16`, `A=-exp(A_log)`,
variable B/C, `delta_softplus=True`) were read directly out of AuM's actual
Mamba block (`vim-mamba_ssm/mamba_ssm/modules/mamba_simple.py`) rather than
guessed, so the validation uses realistic dimensions. Tests both AuM's
native length (128 mel frames) and one of Phase 1's extended lengths
(1998 frames, the 20s condition) -- Phase 4's ablations need this
equivalence to hold at every length Phase 1 touched, not just the training
length. Tolerance 1e-3 max-abs-diff: both paths compute internally in
fp32 regardless of input dtype (checked in `selective_scan_ref`'s source),
so this is fp32-vs-fp32 agreement between two implementations of the same
math, not a precision-mismatch comparison, and a tight tolerance is the
right bar.

**Not yet run** -- `selective_scan_fn` requires an actual CUDA device with
the compiled fused kernel (the AuM venv from Phase 0/1), and no GPU
instance is currently provisioned.

## 2026-10-06 — Phase 1 RUN: full-precision length degradation, both models, real results

Ran both `scripts/phase1_ast_eval.py` and `scripts/phase1_aum_eval.py` on a
fresh Thunder Compute RTX A6000, budget-scoped to 1 clip/class
(`PHASE1_CLIPS_PER_CLASS=1`, 455 items) to fit the ~$2 credit remaining
after the earlier idle-instance mistake. Total GPU session: ~25 minutes,
instance deleted immediately after (see [[feedback_stop_idle_cloud_gpu_instances]]
-- this time done right).

**Headline result** (top-1 accuracy, `results/phase1_ast_full_precision_1pc.jsonl`,
`results/phase1_aum_full_precision_1pc.jsonl`):

| Length | AST (Transformer) | AuM (Mamba SSM) |
|---|---|---|
| native (~1s) | 100.0% (35/35) | 100.0% (35/35) |
| 20s | 68.6% (72/105) | 11.4% (12/105) |
| 40s | 36.2% (38/105) | 4.8% (5/105) |
| 80s | 14.3% (15/105) | 8.6% (9/105) |
| 160s | 7.6% (8/105) | 7.6% (8/105) |

**This is the core Phase 1 finding the brief asked for**: AuM collapses
almost immediately once extended past training length (100% -> 11% at just
20s, barely above the 2.9% chance rate for 35-way classification), while
AST degrades much more gradually (100% -> 69% -> 36% -> 14% -> 8%). This is
**full precision, no quantization applied yet** -- exactly the "confound"
Phase 1 exists to characterize, and it's a strong, real signal in the
direction the brief's cited prior work predicted (Mamba degrades past
training length more severely than transformers). Both models converge to
roughly the same near-chance accuracy by 160s, meaning there's a real floor
in both architectures, but AuM hits it almost immediately while AST takes
much longer.

**Position breakdown** (start/middle/end, n~12/cell -- small, noisy,
reported as suggestive not conclusive given the budget-constrained sample):
AST shows a fairly consistent start > middle/end pattern at 40s and 80s
(e.g. 80s: start=26% vs middle=end=9%), plausibly because the
bicubic-interpolated position embeddings are least distorted near the
sequence boundary closest to the original pretrained range. AuM shows no
clear position pattern -- all cells are low (0-17%) with no consistent
ordering, consistent with it having already lost most usable signal
regardless of where the event sits.

**Real bugs hit and fixed during this run** (all before producing any final
numbers, not after):
1. `torchaudio.load()` in the AST script hit the same torchcodec/FFmpeg-NPP
   shared library issue as Phase 0's Lightning.ai run -- fixed the same
   way, decode with `soundfile` directly instead.
2. `model.config.id2label` has **int** keys after `from_pretrained()` loads
   it (raw `config.json` on disk has string keys, but transformers
   normalizes them to int on load) -- a `str(pred_id)` lookup threw
   `KeyError`. Fixed by normalizing `id2label` to str keys once up front.
3. **The real one**: hardcoded `PATCH_SIZE=STRIDE=16` (AuM's non-overlapping
   patch convention) for AST's position-embedding grid math, but
   `MIT/ast-finetuned-speech-commands-v2` actually uses
   `frequency_stride=time_stride=10` (overlapping patches, the original AST
   paper's convention) -- a different hyperparameter choice than AuM's
   checkpoint even though they share the same label ordering. This produced
   a silent shape mismatch (`RuntimeError: shape '[1,8,8,768]' invalid for
   input of size 110592`) rather than silently wrong numbers, which is why
   it got caught before any numbers were trusted. Fixed by reading
   `patch_size`/`frequency_stride`/`time_stride` from the actual loaded
   model config instead of hardcoding them -- never assume two checkpoints
   from different authors share patch geometry just because they share a
   label scheme.

**Status**: Phase 1's full-precision baseline requirement (brief: "Run both
models at full precision across all lengths. Gate: report how much each
model degrades with length") is now satisfied, on the budget-scoped 1
clip/class sample. The full 4 clips/class design (`results/phase1_eval_manifest.json`,
1820 items, built but not run) remains available if more GPU budget shows
up later and tighter confidence intervals are wanted -- the 1/class result
already shows a large, clear effect, so this isn't blocking Phase 2.

## 2026-10-05 — Phase 1 built: length-extended Speech Commands V2, both eval scripts ready (not yet run)

**Task/dataset decision (user approved)**: switched both models to **Speech
Commands V2** for Phase 1, instead of continuing Phase 0's mismatched
AST→ESC-50 / AuM→VGGSound pairing. Both AST (`MIT/ast-finetuned-speech-commands-v2`,
98.12% reported) and AuM (their own "Speech Commands V2" checkpoint, 94.82%
reported, Base AudioSet variant) have official checkpoints on this exact
task -- real apples-to-apples, which Phase 0 didn't have. Bonus: native
clips are ~1s, so a 160s extended clip is a severe state-retention stress
test, which is exactly what brief section 5 flags as most interesting for
SSMs specifically.

**Dataset source**: the canonical `google/speech_commands` HF dataset is a
loading script, no longer supported by current `datasets` (4.5.0) -- raises
`RuntimeError: Dataset scripts are no longer supported`. A parquet mirror
(`danjacobellis/speech_commands_v2`) exists and loads fine, but uses
**alphabetical label ordering**, different from the ordering both AST and
AuM's checkpoints were actually trained with (AuM's own
`speechcommands_class_labels_indices.csv` copies AST's convention exactly:
0=backward, 1=follow, 2=five, 3=bed...). Used the **official source instead**
(`storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz`
-- the same one AuM's own `exps/speechcommands/prep_sc.py` downloads), which
also ships the official train/test/validation split lists and a
`_background_noise_` folder used as the Phase 1 background source (brief
section 5: "low-level noise or a neutral ambient recording... never clips
containing other labeled events" -- reusing the dataset authors' own
noise recordings is more faithful than synthesizing something ourselves).
First download attempt silently truncated (checked file size stabilized,
assumed done -- wrong; `curl` had been backgrounded without checking its own
exit code, same mistake as the causal_conv1d install earlier in the
project). Fixed by re-downloading with `--fail --retry` and actually
checking the exit code this time.

**Budget-driven subsampling (documented)**: stratified 4 clips/class x 35
classes = 140 native clips, x (1 native + 4 lengths x 3 positions) = 1820
total eval items. Full official test split is ~4890 clips; running the full
set x 4 lengths x 3 positions wasn't a sane use of the ~$2 Thunder Compute
credit remaining after the idle-instance mistake. 1820 items is still a
real sample, not a token few-shot check.

**AST's length confound (brief section 5's required decision)**: chose
**interpolate the positional embeddings**, not sliding-window chunking.
Checked `transformers` 4.57.1's AST source directly -- `position_embeddings`
is a plain fixed `nn.Parameter`, no built-in interpolation support (unlike
some ViT variants). Hand-rolled: bicubic-interpolate the patch-grid portion
of the position embedding along the time axis only (frequency axis is
unchanged since num_mel_bins stays 128), keeping the cls/distillation token
positions as-is. Implemented in `scripts/phase1_ast_eval.py`. AuM doesn't
need this hand-rolled -- its own codebase already has FlexiPatchEmbed/
FlexiPosEmbed (confirmed working from the Phase 0 AuM run's own log output:
"Initializing FlexiPatchEmbed... Loading position embedding!"), so
`scripts/phase1_aum_eval.py` just passes the right `spectrogram_size` per
length group at model construction time.

**Bug caught before running anything on GPU** (worth noting since it would
have silently produced wrong baseline numbers): both checkpoints were
trained/evaluated on a **fixed 128 mel-frame** native input, zero-padded --
not whatever frame count a raw ~1s clip naturally produces. Speech Commands
clips vary slightly under 1s, giving ~98 natural frames, which would have
used the WRONG (interpolated/mismatched) position embeddings for the
in-distribution baseline specifically -- the one number every length-
degradation comparison in Phase 1 is measured relative to. Caught by
computing the frame-count math by hand before running anything (no torch
needed for that check) and comparing against AuM's own `audio_length=128`
eval config. Fixed: both scripts now pad/crop only the native group to 128
frames; extended-length clips are left at their natural frame count since
they're exactly the target duration by construction already.

**Status**: dataset built and verified (`results/phase1_eval_manifest.json`,
1820 entries; spot-checked that embedded clip energy actually lands at the
intended start/middle/end position, not silence). Both checkpoints
downloaded (AST via HF Hub, AuM's Speech Commands V2 Base-AudioSet variant
via gdown). Both eval scripts written and logic-reviewed, but **NOT yet run**
-- no GPU instance is currently provisioned (deleted the idle one, ~$2
credit left). `scripts/phase0_setup_env.sh` has the exact working recipe for
re-provisioning when ready.

## 2026-10-05 — Thunder Compute instance deleted; left running idle, burned $18 of $20 credit

The RTX A6000 instance from the 2026-10-04 Phase 0 session was left running
(not stopped) across a roughly day-long gap with no active work. Thunder
Compute bills per hour regardless of utilization, and the $20 free credit
dropped to $2.07 almost entirely from idle time, not actual compute use.
Deleted the instance (`tnr delete 0 -y`) to stop further billing.

**Lesson for future sessions**: always `tnr delete <id>` (or the
equivalent stop/delete on whatever provider is in use) at the end of an
active work session, not just when "done with the project" — idle GPU time
costs the same as busy GPU time. Nothing is lost by deleting: the verified
working setup recipe lives in `scripts/phase0_setup_env.sh` and
`scripts/phase0_aum_vggsound_inference.py`, so a fresh instance just re-runs
that script rather than needing to rediscover any of it. Re-provisioning
a new Thunder Compute instance takes a few minutes; the $2.07 remaining
buys roughly 6 more hours on the A6000 at $0.35/hr.

## 2026-10-04 — mamba_ssm pipeline verified working end-to-end on Thunder Compute RTX A6000

**The big blocker since Phase 0 started is resolved**: the full `mamba_ssm`
fused-kernel pipeline now runs correctly on real hardware. This was blocked
since the project started because every free GPU found so far (T4 on
Lightning.ai and Kaggle) is Turing (compute capability 7.5), and
`mamba_ssm`'s fused kernel needs Ampere+ (8.0+).

**Compute**: user signed up for Thunder Compute's student program ($20 free
credit, US institutions only, console.thundercompute.com). Checked it
directly: the RTX A6000 (48GB, compute capability **8.6**) is unlocked with
just the free credit, no card required — only the A100/H100 require adding
a real card ("Payment required: a card or Auto-pay alone won't unlock it"),
same pattern as every other provider checked so far, so those stayed
untouched. $0.35/hr means the $20 credit covers ~57 hours.

**Connecting to it**: the console has no browser-based IDE (unlike
Lightning.ai) — it's SSH/CLI-only via their own `tnr` tool. The PyPI package
(`pip install tnr`) is explicitly deprecated and pulled in a mess of
conflicting dependencies into the *local* machine's conda environment
(numpy/pandas/pillow/rich/click version fights) — uninstalled it immediately.
The correct install is the standalone binary from
github.com/Thunder-Compute/thunder-cli/releases
(`tnr_2.1.0_darwin_arm64.tar.gz` for this Mac), placed in `~/.local/bin`.
`tnr login` needs an interactive TTY that a non-interactive shell doesn't
have; generated an API token instead (console → Settings → Authentication →
API Tokens) and ran `tnr login --token <token>`. `tnr connect 0` then both
auto-generates an SSH key and adds a `Host tnr-0` entry to `~/.ssh/config`,
after which plain `ssh tnr-0 '<command>'` works non-interactively — much
more efficient than the Lightning.ai session, which only had a browser-based
VS Code terminal.

**AuM does NOT use stock mamba_ssm.** This was the real discovery of this
session: `third_party/Audio-Mamba-AuM`'s own README requires:
- Python 3.10 (not whatever's on the box — this Ubuntu 22.04 box's default
  `python3` is 3.12; `python3.10` exists but needs `apt install
  python3.10-venv` first, which needs `apt-get update` run once first too)
- the OLD pinned `torch==2.1.1+cu118` (not whatever CUDA build matches the
  driver — the driver here reports CUDA 13.3, but PyTorch cu118 wheels still
  run fine against it; CUDA is backward compatible this way)
- the OLD pinned `causal_conv1d==1.1.3.post1` and `mamba_ssm==1.1.3.post1`
  (not latest — newer mamba_ssm's internals have diverged enough that AuM's
  `src/models/mamba_models.py` wouldn't import cleanly against them)
- **a bidirectional-processing patch** borrowed from the ViM (Vision Mamba)
  repo, shipped inside AuM's own repo at `vim-mamba_ssm/mamba_ssm/`, that
  must be copied over the installed `mamba_ssm` package in site-packages
  AFTER every `pip install mamba_ssm`. Stock mamba_ssm has no `bimamba_type`
  argument at all — AuM's forward/backward (`Fo-Bi`) and bidirectional
  (`Bi-Bi`) variants literally cannot run without this patch. The original
  Phase 0 scaffolding (`configs/model/aum.yaml`) didn't know this yet;
  `scripts/phase0_setup_env.sh` has been rewritten to do this correctly,
  replacing the earlier untested version that assumed conda and plain
  latest `mamba_ssm`/`causal-conv1d`.

**Two real build snags, both fixed**: (1) first `causal_conv1d`/`mamba_ssm`
install attempts failed on missing `wheel` — built-dep installs had gone
into a different, earlier venv by mistake, and the failure was masked
because the install was logged as `cmd > log 2>&1; echo EXIT:$?`, which
captures the `echo`'s exit code (always 0), not pip's. Fixed by checking the
log content directly, not trusting the wrapper's reported exit status, and
by using `cmd > log 2>&1 && echo SUCCESS || echo FAILED` from then on. (2)
first inference run failed in Triton's JIT compiler (`mamba_ssm`'s fused
RMSNorm needs Triton) with `Python.h: No such file or directory` — fixed
with `apt install python3.10-dev gcc`.

**Result**: `pip install mamba_ssm==1.1.3.post1` actually used a **prebuilt
wheel** from `github.com/state-spaces/mamba`'s releases matching our exact
torch/cuda/python combo (no local CUDA compilation needed for that one —
`causal_conv1d` did compile from source, ~1-2 min, no issues once `wheel`
was actually present). Ran AuM's own official inference notebook (converted
to `scripts/phase0_aum_vggsound_inference.py`) against the official
AudioSet→VGGSound checkpoint downloaded via `gdown` from the README's Google
Drive link: **4/5 (80%) correct** on the 5 sample clips the AuM authors
bundled in their own repo, with 0.91-0.99 confidence on the correct ones.
This is NOT a reproduction of their reported 46.78 mAP (that's measured
over the full VGGSound eval set, not 5 clips, and it's mAP not top-1 acc on
5 samples — different metric, wildly different N). What it does establish,
honestly: the model loads with `<All keys matched successfully>`, runs a
real bidirectional Mamba forward pass, and produces correct, confident
predictions using the exact checkpoint and preprocessing the authors
shipped. That's the pipeline-correctness bar Phase 0 needed, even though
the full dataset-level reproduction gate (within ~1 point of 46.78) is
still open — would need the actual VGGSound dataset, out of scope for this
session. Logged honestly as `gate_passed: false` in
`results/phase0_reproduction.jsonl`, same as the AST/ESC-50 entry.

**Next real step for Phase 0**: decide whether closing the strict
dataset-level reproduction gate (±1 point on a full eval set, for either
AST/AudioSet or AuM/VGGSound) is worth the engineering cost of downloading
one of those full datasets, or whether the two pipeline-correctness checks
done so far (AST on full ESC-50 modulo leakage, AuM on 5 official samples)
are sufficient grounds to move on to Phase 1 (length-extended eval sets).
This is a scope decision for the user, not something to decide unilaterally.

## 2026-10-01 — Lightning.ai free T4: Phase 0 AST/ESC-50 run, honest result

User had free credits on lightning.ai (5.00 credits in a "default-project"
teamspace). Checked it directly: Lightning.ai genuinely offers a **free T4**
(16GB, no card required) alongside paid A100/H100/etc. (A100 does require a
verified card even on "free tier" -- declined per user's explicit "don't add
my card anywhere"). Spun up a Studio (`ssm-quant-phase0`), cloned this repo,
and ran the AST half of Phase 0 on the free T4.

**mamba_ssm is still out of scope on this GPU**: T4 is Turing (compute
capability 7.5), `mamba_ssm`'s fused kernel needs Ampere+ (8.0+), confirmed
before installing anything. AuM/the SSM side of Phase 0 is still blocked on
A100/H100 access.

**Checkpoint found**: `bioamla/ast-esc50` (mirrored at
`shreyahegde/ast-finetuned-audioset-10-10-0.450_ESC50`) is a community
fine-tune of the brief's exact checkpoint
(`MIT/ast-finetuned-audioset-10-10-0.4593`) on ESC-50, reporting **92.75%**
accuracy on its own eval split. The brief's named checkpoint
(`MIT/ast-finetuned-audioset-10-10-0.4593`) does still exist on HF, but
reproducing its 45.93 mAP exactly needs the full AudioSet eval set (~20k
YouTube-sourced clips) -- not attempted, out of scope for a quick free-GPU
session.

**Result** (`scripts/phase0_ast_esc50_eval.py`, logged in
`results/phase0_reproduction.jsonl`): ran the checkpoint over all 2000 clips
of `ashraq/esc50` (the only split that dataset ships -- no documented
held-out test fold) and got **99.3% accuracy**, not the reported 92.75%.

**This is NOT a passed Phase 0 gate.** The checkpoint author never
documented which ESC-50 fold(s) they held out during fine-tuning, and
`ashraq/esc50` has no separate test split, so evaluating on "the whole
dataset" almost certainly includes clips the model was fine-tuned on --
the 99.3% is inflated by train/eval leakage, not a clean reproduction.
Per brief section 12 ("never fabricate or estimate results"), this is
reported honestly as unresolved rather than rounded off to "~1 point, close
enough." What it DOES establish: the environment, checkpoint loading, and
AST inference pipeline all work correctly end-to-end on a free T4 (sensible
predictions, no pipeline bugs) -- genuinely useful progress, just not the
specific gate the brief asks for.

**To actually close this gate**: either get the checkpoint author's
train/test fold split, or fine-tune a fresh AST-on-ESC50 checkpoint
ourselves with a documented 4-fold-train/1-fold-test split (standard ESC-50
protocol) -- the latter is more work but fully reproducible by us.

**Engineering friction hit along the way** (fixed, noted in case it recurs):
the base conda environment's `scipy` (1.18.1) predates `numpy`'s removal of
`np.long`, breaking `transformers`' import chain as soon as any numpy >1.20
was installed; fixed by pinning `numpy==1.26.4` + `scipy==1.13.1` together.
Separately, `torchaudio` installed via plain `pip install torchaudio` built
against a different torch ABI than the already-installed `torch==2.8.0+cu128`
(`undefined symbol: torch_library_impl`); fixed by reinstalling
`torchaudio==2.8.0` from `https://download.pytorch.org/whl/cu128` explicitly.
`datasets`' newer `Audio` feature requires `torchcodec`, which in turn needs
system FFmpeg/NVIDIA NPP libraries not present on the Studio -- sidestepped
by decoding audio ourselves with `soundfile` instead of relying on
`datasets`' built-in decode-on-access.

## 2026-10-01 — Nebius evaluated as a compute alternative, paused

User signed up for Nebius (console.nebius.com) hoping for free GPU access.
Checked the console directly (logged-in session):

- **GPU quota**: real — 32x H100 (80GB), 32x H200, 32x L40S available in
  `eu-north1` (more in `eu-south1`), room for 5 GPU clusters. No A100s
  offered by Nebius at all; their lineup is H100/H200/L40S/RTX PRO
  6000/B200/B300/GB300. Not a downgrade from the brief's A100 target — H100
  is newer and `mamba_ssm`/`causal-conv1d` support it well.
- **Billing**: not configured, and no free-credit grant is visible anywhere
  in the console. Submitting billing details explicitly says it will charge
  the card **$25 immediately** to top up the balance; a single H100 then
  runs ~$4.63/hr (~$3,380/month if left running). This is a paid cloud, not
  a free tier.

Decision: paused Nebius. User chose to pursue the brief's original target
(Nautilus/PRP — UCSD co-founded it, likely free for this research use) or
other free options (Colab/Kaggle for small-scale Phase 0 checks) instead of
paying Nebius. If Nebius is revisited later with an actual credit code or
the user adds their own billing, the GPU quota above is already available —
no need to re-check it, just update `scripts/nautilus/phase0_pod.yaml`
analog for Nebius (VM create flow, not Kubernetes) and swap `model: h100`
in for `A100` anywhere the brief's configs assume Nautilus specifically.

## 2026-09-30 — Repo isolated from home-directory git repo

The directory this project lives in (`~/Documents/ML /SSM`) was *inside* a git
repository rooted at `/Users/ayushurs` (the whole home directory), with a
remote pointing at a classmate's GitHub repo (`vsahjwani/cse-158`). That
repo's untracked-file list included `.ssh/`, `.aws/`, shell history, tax
documents, etc. — a real risk if anyone ever ran `git add -A` from `~`.

Decision: `git init` a fresh, standalone repository scoped to this project
directory only. The home-directory repo was left completely untouched (no
files there were modified, staged, or deleted). This project's repo has no
remote yet — add one (private, under aurs@ucsd.edu's account) before pushing,
since Section 13 of the brief rules out any proprietary/private data leakage
and committed secrets are an explicit prior concern for this user.

## 2026-09-30 — Repo layout and config system

- **Hydra/OmegaConf** for config-driven experiments (brief section 11 asks
  for "YAML or Hydra"). `configs/` is split into groups (`model/`, `task/`,
  `quant/`, `experiment/`) so a run is composed as
  `model=aum task=esc50 quant=w8a16`.
- **`src/ssmquant/`** as an installable package (`pip install -e .` once a
  `pyproject.toml` is added) rather than loose scripts, so Phase 2's
  fake-quant utilities can be unit-tested (`tests/`) independently of any
  model.
- **`third_party/`** is the landing spot for vendored/cloned reference repos
  (AuM, Mamba-based-HuBERT) — gitignored, since these are large external
  codebases pulled in during Phase 0, not something this repo should vendor
  via copy. Pin exact commit hashes in `README.md`'s reproduction steps once
  cloned, so results stay reproducible even if upstream changes.
- **`results/`** holds JSONL logs (small, committed); raw tensors/arrays
  (`.npz`, `.pt`) are gitignored — too large, and brief section 11 only asks
  to log metrics, not raw caches.
- **`cache/`** (gitignored) holds cached full-precision outputs/states per
  Section 7's note that the reference scan is slow and should never be
  recomputed.

## 2026-09-30 — Compute location

Local machine (M2 Mac, no CUDA) cannot run `mamba_ssm`'s fused selective-scan
kernel or the pure-PyTorch reference scan at any real speed. All of Phase 0
onward must run on an A100 node on the Nautilus/PRP cluster, as specified in
brief section 7/10. **Blocked**: no `kubectl` context / Nautilus namespace is
configured on this machine yet. Scaffolding (configs, package skeleton,
Nautilus job spec, env file) was built locally; actual installs, checkpoint
loading, and reproduction runs are deferred until cluster access exists.
