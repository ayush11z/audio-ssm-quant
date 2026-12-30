# Handoff — state of the project (2026-12-30)

Read this first, then `DECISIONS.md` (newest entry at the top) for every
pre-registration, result, crash and correction. `README.md` is the original
brief and is out of date past Phase 1.

## What the paper is

`paper/main.tex` → `paper/main.pdf` (7 pages, 4 figures). Author: Ayush Urs (UCSD).
Title: *Where Audio Mamba Fails Beyond Its Fine-Tuning Length: Causal
Localization, a Training Fix, and an Interaction with Quantization*
(the subtitle is still awaiting the author's OK).

Findings, in order of strength:
1. **Length cliff.** All three released AuM Speech Commands V2 checkpoints
   collapse when the word sits in a longer input (93–97% native → 9.1 / 4.4 /
   30.6% at 10 s); AST keeps 72.9%. Position embeddings are not the main cause.
2. **Localization.** In AuM-B (AS), activation patching plus a token-deletion
   control show that blocks 0–16 tolerate the extra tokens. The whole loss is
   created in blocks 17–20 and written into the class token. In AuM-B
   (scratch) the band is blocks 3–7.
3. **Training fix.** Two epochs of mixed-length (1.28–5 s) fine-tuning with zero
   or noise padding: 90.5% at a held-out 10 s, 89.5% on held-out noise recordings,
   −0.2 pp at native length. Native-length fine-tuning alone leaves the cliff. In
   the zero-padding-only mixed model (seed 0) the class token no longer drifts in
   blocks 18–21 (cosine to native 0.91–0.95 vs 0.53–0.73 in the control).
4. **Quantization.** Static per-tensor W8A8 costs AuM 3–5 pp more than AST at
   2–3 s (pre-registered replication, 700 clips, two checkpoints). All of it
   comes from the input to `out_proj`. A per-input scale there removes it in
   one checkpoint and most of it in the other.

Failed pre-registered tests (all reported in the paper): H7b-1 (Small), H7b-3,
H7c-1 (direction), the H7c-1′ monotonicity clause, H7c-2, H7d, H8c-3, H9-7.

## Where things are

- **Branch:** `phase8-length-cliff`; `main` is merged up to PR #3 (548ace8).
  Pushing to the branch is OK. Opening or merging a PR needs the author's OK each time.
- **arXiv bundle:** `paper/arxiv/arxiv_submission.tar.gz` (compiles standalone).
  Not uploaded yet. The author must still decide the title, acknowledgments,
  category (suggested cs.SD, cross-list eess.AS / cs.LG) and venue.
- **Results:** `results/phase8_*`, `phase9_*`, `phase10_*` (per-clip jsonl.gz +
  `*_summary.json`). Analysis: `scripts/phase8_analyze_step{7,8}.py`,
  `phase9_analyze.py`, `phase10_analyze.py`. Figures: `scripts/phase8_make_figures.py`.
- **Training:** `scripts/phase9_finetune.py` (arms native / mixed / mixednoise).
- **Compute:** Modal (`scripts/modal_phase8_app.py`), L4 GPUs, volume
  `audio-ssm-quant-data`. Launch with `modal run --detach scripts/modal_phase8_app.py::<entrypoint>`
  and fetch with `modal volume get --force audio-ssm-quant-data results_phase8/<f> results/`.
  Fine-tuned checkpoints live on the volume at `ft/<arm>_s<seed>/final.pth`.
- **Paper build:** `cd paper && /opt/homebrew/bin/tectonic main.tex`. Local
  torchaudio is broken, so anything that uses fbank runs on Modal only.

## Money

- Modal: $30/month free credit, **fully used for December** ($29.04; billed $0).
  The spend limit is $0, so jobs stop rather than bill. The credit refills around 2027-01-01.
- Where it went: about $20 on evaluation jobs, $7 on training (including $1.3 on
  the crashed run). By resource: $21.6 GPU, $7.4 CPU+memory. Training jobs asked
  for 8 CPUs / 32 GB, so CPU+memory was ~46% of their cost. A fix is *planned*
  for Phase 11, not yet done: memory 16 GB, CPU count chosen by measured cost per
  step in the smoke run, tight timeouts, fewer evaluation conditions.
- Lightning AI: 4.45 unallocated credits, kept in reserve.
- Ask before spending real money.

## Next (pre-registered, waiting for credit)

Phase 11 (`DECISIONS.md`, 2026-12-30): (A) give AST the same mixed-length +
noise fine-tuning, so the SSM-vs-transformer comparison is fair; (B) rerun static
W8A8 and the one-site fix on the fixed AuM model. Then update §6/§7 and the
abstract with whatever the results are, including failures.

The pre-registration is written and must stay committed and pushed before any run.
Code that does not exist yet:
- `phase9_finetune.py --model ast` (flexible-length AST with differentiable bicubic
  position-embedding resampling, plus its `--check`);
- `--ast-ckpt` in `phase8_quant_length_eval.py` / the `AST` class;
- the Modal entrypoints (smoke, full, eval) with the new CPU/memory/timeouts;
- `scripts/phase11_analyze.py`.

Paper to-do at the next update: the conclusion still says the fix "remove[s] the
band with it". That claim came from the zero-padding-only arm and its flat deletion
curve is nearly implied. Grep "band" in `main.tex` and fix every instance.

Later, if wanted: the fix on a second checkpoint (scratch); naturally long
audio; what the class token reads in the band.

## Rules this project follows

- Pre-register every test in `DECISIONS.md` and commit it before the run. Report
  failures as failures. Label descriptive / post-hoc results as such.
- Smoke-test every job before the full run.
- Never put the author's email or API keys in external requests.
