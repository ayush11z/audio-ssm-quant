"""Modal app for Phase 8 (see DECISIONS.md 2026-12-21).

Reuses Phase 4's proven image recipe and data volume (checkpoint + Speech
Commands archive are already on it from Phase 4's setup_data). Unlike
Phase 4, this repo's own src/ and scripts/ are mounted from the local
checkout at run time (add_local_dir), so a run always uses the code on
disk here -- no REPO_COMMIT pin to forget to bump.

Usage (from the repo root):
    modal run scripts/modal_phase8_app.py::smoke         # 4 clips, 2s, both models
    modal run scripts/modal_phase8_app.py::length_cliff  # full experiment 1, both models in parallel
    modal run scripts/modal_phase8_app.py::quant_smoke   # step 2 smoke: 4 clips, 2s, all 5 conditions
    modal run scripts/modal_phase8_app.py::quant_length  # step 2: PTQ grid at 2/3/5s
    modal volume get audio-ssm-quant-data results_phase8/ results/
"""
from pathlib import Path

import modal

LOCAL = Path(__file__).resolve().parent.parent
app = modal.App("audio-ssm-quant-phase8")
volume = modal.Volume.from_name("audio-ssm-quant-data")
VOL = "/vol"
REPO = "/root/audio-ssm-quant"
GPU = "L4"
BASE_COMMIT = "f8b9be5"  # only used for the image's base checkout; src/scripts are overlaid from local

image = (
    modal.Image.from_registry("nvidia/cuda:11.8.0-devel-ubuntu22.04", add_python="3.10")
    .apt_install("git", "wget")
    .pip_install("setuptools==69.5.1", "wheel", "ninja", "packaging", "gdown", "soundfile")
    .pip_install("torch==2.1.1", "torchvision==0.16.1", "torchaudio==2.1.1",
                 index_url="https://download.pytorch.org/whl/cu118")
    .run_commands("pip install -v causal_conv1d==1.1.3.post1 --no-build-isolation",
                  "pip install -v mamba_ssm==1.1.3.post1 --no-build-isolation", gpu=GPU)
    .run_commands(
        f"git clone -q https://github.com/ayush11z/audio-ssm-quant.git {REPO} && "
        f"cd {REPO} && git checkout -q {BASE_COMMIT}",
        f"cd {REPO} && mkdir -p third_party && "
        f"git clone -q https://github.com/mhamzaerol/Audio-Mamba-AuM.git third_party/Audio-Mamba-AuM",
    )
    # AuM's requirements.txt must install before anything imports mamba_ssm (DECISIONS.md).
    .run_commands(f"pip install -r {REPO}/third_party/Audio-Mamba-AuM/requirements.txt")
    .run_commands(
        "SITE=$(python3 -c 'import mamba_ssm, os; print(os.path.dirname(mamba_ssm.__file__))') && "
        f"cp -r {REPO}/third_party/Audio-Mamba-AuM/vim-mamba_ssm/mamba_ssm/* $SITE/"
    )
    .run_commands(f"cd {REPO} && pip install -e .")
    .add_local_dir(LOCAL / "src", f"{REPO}/src")
    .add_local_dir(LOCAL / "scripts", f"{REPO}/scripts", ignore=["__pycache__", "nautilus"])
    .add_local_file(LOCAL / "results" / "phase1_eval_manifest.json", f"{REPO}/results/phase1_eval_manifest.json")
    .add_local_file(LOCAL / "results" / "phase3_calibration_seed0.json", f"{REPO}/results/phase3_calibration_seed0.json")
    .add_local_file(LOCAL / "results" / "phase3_calibration_seed1.json", f"{REPO}/results/phase3_calibration_seed1.json")
    .add_local_file(LOCAL / "results" / "phase3_calibration_seed2.json", f"{REPO}/results/phase3_calibration_seed2.json")
    .add_local_file(LOCAL / "results" / "phase8_confirm_manifest.json", f"{REPO}/results/phase8_confirm_manifest.json")
)


def _stage():
    import os
    import subprocess
    import time
    t0 = time.time()
    ckpt_dir = f"{REPO}/third_party/Audio-Mamba-AuM/exps/speechcommands/models"
    os.makedirs(ckpt_dir, exist_ok=True)
    subprocess.run(["cp", f"{VOL}/checkpoint/aum-base_audioset-spc_v2.pth", ckpt_dir], check=True)
    raw = f"{REPO}/data/raw/SpeechCommands/speech_commands_v0.02"
    os.makedirs(raw, exist_ok=True)
    subprocess.run(["tar", "-xzf", f"{VOL}/raw/speech_commands_v0.02.tar.gz", "-C", raw], check=True)
    print(f"[stage] checkpoint + raw data in {time.time() - t0:.1f}s", flush=True)


@app.function(image=image, volumes={VOL: volume}, gpu=GPU, timeout=4 * 3600, memory=16384)
def eval_length_cliff(model: str, extra_args: list[str], out_name: str,
                      script: str = "phase8_length_cliff_eval.py", fresh: bool = False) -> int:
    import os
    import subprocess
    _stage()
    os.makedirs(f"{VOL}/results_phase8", exist_ok=True)
    out = f"{VOL}/results_phase8/{out_name}"
    if fresh and os.path.exists(out):
        os.remove(out)  # the eval scripts resume from an existing file; smoke runs must not
    try:
        # Cross-process reproducibility fix (DECISIONS.md 2026-12-23); on for every run from step 4.
        env = {**os.environ, "PHASE8_DETERMINISTIC": "1", "PYTHONHASHSEED": "0"}
        r = subprocess.run(["python3", "-u", f"{REPO}/scripts/{script}",
                            "--model", model, "--out", out, *extra_args], cwd=REPO, env=env)
    finally:
        volume.commit()
    return r.returncode


@app.local_entrypoint()
def smoke():
    calls = [eval_length_cliff.spawn(m, ["--limit", "4", "--lengths", "2"], f"smoke_{m}.jsonl")
             for m in ("ast", "aum")]
    print("return codes:", [c.get() for c in calls])


@app.local_entrypoint()
def length_cliff():
    calls = [eval_length_cliff.spawn(m, [], f"phase8_{m}_length_cliff_fp.jsonl") for m in ("ast", "aum")]
    print("return codes:", [c.get() for c in calls])


QUANT = "phase8_quant_length_eval.py"


@app.local_entrypoint()
def quant_smoke():
    calls = [eval_length_cliff.spawn(m, ["--limit", "4", "--lengths", "2"], f"smoke_quant_{m}.jsonl", QUANT)
             for m in ("ast", "aum")]
    print("return codes:", [c.get() for c in calls])


@app.local_entrypoint()
def quant_length():
    calls = [eval_length_cliff.spawn(m, [], f"phase8_{m}_quant_length.jsonl", QUANT) for m in ("ast", "aum")]
    print("return codes:", [c.get() for c in calls])


# Step 3: per-tensor W8A8 only -- (a) calibration seeds 0/1/2 at native
# length, (b) length-matched calibration (seed 0); both with clipping stats.
CAL_RUNS = {
    "seeds": ["--conditions", "w8a8_per_tensor", "--calib-seeds", "0", "1", "2", "--clip-stats"],
    "lenmatched": ["--conditions", "w8a8_per_tensor", "--length-matched-calib", "--clip-stats"],
}


@app.local_entrypoint()
def calib_smoke():
    calls = [eval_length_cliff.spawn(m, a + ["--limit", "4", "--lengths", "2"], f"smoke_calib_{k}_{m}.jsonl", QUANT)
             for m in ("ast", "aum") for k, a in CAL_RUNS.items()]
    print("return codes:", [c.get() for c in calls])


@app.local_entrypoint()
def calib():
    calls = [eval_length_cliff.spawn(m, a, f"phase8_{m}_calib_{k}.jsonl", QUANT)
             for m in ("ast", "aum") for k, a in CAL_RUNS.items()]
    print("return codes:", [c.get() for c in calls])


@app.function(image=image, volumes={VOL: volume}, gpu=GPU, timeout=3600)
def determinism_check() -> str:
    """AuM W8A8 per-tensor seed 0 at 3/5s: twice in one process (duplicate
    seed => two model instances, rows written in order) and once more in a
    second process, same container. Separates within-process, cross-process
    and cross-container nondeterminism."""
    import os
    import subprocess
    _stage()
    os.makedirs(f"{VOL}/results_phase8", exist_ok=True)
    base = ["python3", "-u", f"{REPO}/scripts/{QUANT}", "--model", "aum", "--conditions", "w8a8_per_tensor",
            "--lengths", "3", "5"]
    for out, seeds in [("det_inproc.jsonl", ["0", "0"]), ("det_proc2.jsonl", ["0"])]:
        p = f"{VOL}/results_phase8/{out}"
        if os.path.exists(p):
            os.remove(p)
        subprocess.run(base + ["--calib-seeds", *seeds, "--out", p], cwd=REPO, check=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
    volume.commit()
    return "ok"


@app.local_entrypoint()
def determinism():
    print(determinism_check.remote())


@app.function(image=image, volumes={VOL: volume}, gpu=GPU, timeout=3600)
def determinism_check2() -> str:
    """Same as determinism_check but two separate processes with
    PHASE8_DETERMINISTIC=1, 3s only."""
    import os
    import subprocess
    _stage()
    env = {**os.environ, "PHASE8_DETERMINISTIC": "1", "PYTHONHASHSEED": "0"}
    for out in ("det_d1.jsonl", "det_d2.jsonl"):
        p = f"{VOL}/results_phase8/{out}"
        if os.path.exists(p):
            os.remove(p)
        subprocess.run(["python3", "-u", f"{REPO}/scripts/{QUANT}", "--model", "aum", "--conditions",
                        "w8a8_per_tensor", "--lengths", "3", "--calib-seeds", "0", "--out", p],
                       cwd=REPO, check=True, env=env)
    volume.commit()
    return "ok"


@app.local_entrypoint()
def determinism2():
    print(determinism_check2.remote())


# Step 4: pre-registered confirmation on 700 fresh clips (DECISIONS.md 2026-12-25).
# One container per (model, condition[, seed]) so they run in parallel.
CONFIRM = ["--manifest", "results/phase8_confirm_manifest.json", "--lengths", "2", "3", "5"]
PT = "w8a8_per_tensor"
SLOTS = ("in_proj", "x_proj", "dt_proj", "out_proj", "head")
CONFIRM_JOBS = (
    [(m, f"{m}_{c}", ["--conditions", c]) for m in ("ast", "aum") for c in ("fp", "w8a16")]
    + [(m, f"{m}_pt_s{s}", ["--conditions", PT, "--calib-seeds", str(s), "--clip-stats"])
       for m in ("ast", "aum") for s in (0, 1, 2)]
    + [(m, f"{m}_dyn", ["--conditions", f"{PT}_dynamic", "--clip-stats"]) for m in ("ast", "aum")]
    + [("aum", f"aum_only_{sl}", ["--conditions", f"{PT}_only_{sl}", "--calib-seeds", "0", "--clip-stats"])
       for sl in SLOTS]
    + [("aum", f"aum_without_{sl}", ["--conditions", f"{PT}_without_{sl}", "--calib-seeds", "0", "--clip-stats"])
       for sl in SLOTS]
)


@app.local_entrypoint()
def confirm_smoke():
    # 4 fresh clips, 3s only, every job's condition, separate files.
    calls = [eval_length_cliff.spawn(m, CONFIRM[:2] + a + ["--limit", "4", "--lengths", "3"],
                                     f"smoke_confirm_{k}.jsonl", QUANT, fresh=True) for m, k, a in CONFIRM_JOBS]
    # Regression: the step-4 instrumentation must leave the old path unchanged.
    # Old 140 clips, 3s, seed 0, deterministic -> diff against det_d1.jsonl.
    calls.append(eval_length_cliff.spawn(
        "aum", ["--conditions", PT, "--lengths", "3", "--calib-seeds", "0"],
        "regress_det_d1.jsonl", QUANT, fresh=True))
    print("return codes:", [c.get() for c in calls])


@app.local_entrypoint()
def confirm():
    calls = [eval_length_cliff.spawn(m, CONFIRM + a, f"phase8_confirm_{k}.jsonl", QUANT) for m, k, a in CONFIRM_JOBS]
    print("return codes:", [c.get() for c in calls])


@app.function(image=image, volumes={VOL: volume}, gpu=GPU, timeout=3600, memory=16384)
def regress_check() -> str:
    """Old (8002abd) vs new eval script, same container, deterministic, AuM
    per-tensor seed 0 at 3s on the 140 clips. old==new isolates the step-4
    instrumentation; both vs det_d1 measures cross-container drift."""
    import os
    import subprocess
    _stage()
    env = {**os.environ, "PHASE8_DETERMINISTIC": "1", "PYTHONHASHSEED": "0"}
    for script, out in (("_regress_old_quant_eval.py", "regress_old.jsonl"), (QUANT, "regress_new.jsonl")):
        p = f"{VOL}/results_phase8/{out}"
        if os.path.exists(p):
            os.remove(p)
        subprocess.run(["python3", "-u", f"{REPO}/scripts/{script}", "--model", "aum", "--conditions",
                        "w8a8_per_tensor", "--lengths", "3", "--calib-seeds", "0", "--out", p],
                       cwd=REPO, check=True, env=env)
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
    volume.commit()
    return "ok"


@app.local_entrypoint()
def regress():
    print(regress_check.remote())


# Step 5: mechanism at out_proj + deployable fixes (DECISIONS.md 2026-12-25, step 5
# pre-registration). AuM only, same 700 fresh clips; AuM fp/w8a16 and AST rows are step 4's.
OP = f"{PT}_only_out_proj"
MECH_JOBS = (
    [("aum", f"aum_mech_s{s}", ["--conditions", OP, "--calib-seeds", str(s), "--layer-stats"]) for s in (0, 1, 2)]
    + [("aum", "aum_mech_lenmatched", ["--conditions", OP, "--calib-seeds", "0", "--length-matched-calib"])]
    + [("aum", f"aum_mech_{p}", ["--conditions", f"{OP}_{p}", "--calib-seeds", "0"]) for p in ("p999", "p9999")]
    + [("aum", f"aum_fix_dynout_s{s}", ["--conditions", f"{PT}_dynout", "--calib-seeds", str(s)]) for s in (0, 1, 2)]
    + [("aum", f"aum_fix_{p}out_s0", ["--conditions", f"{PT}_{p}out", "--calib-seeds", "0"]) for p in ("p999", "p9999")]
)


@app.local_entrypoint()
def mech_smoke():
    calls = [eval_length_cliff.spawn(m, CONFIRM[:2] + a + ["--limit", "4", "--lengths", "3"],
                                     f"smoke_mech_{k}.jsonl", QUANT, fresh=True) for m, k, a in MECH_JOBS]
    print("return codes:", [c.get() for c in calls])


@app.local_entrypoint()
def mech():
    calls = [eval_length_cliff.spawn(m, CONFIRM + a, f"phase8_mech_{k}.jsonl", QUANT) for m, k, a in MECH_JOBS]
    print("return codes:", [c.get() for c in calls])


# Step 6: position-embedding confound for the FP length cliff (DECISIONS.md 2026-12-25 step 6).
POS = "phase8_posembed_eval.py"
POS_JOBS = [("resample", ["resample"]), ("tile", ["tile"]), ("oracle_tile", ["oracle_tile"]),
            ("timemean", ["timemean"]), ("chunk", ["chunk_max", "chunk_mean"])]


@app.local_entrypoint()
def pos_smoke():
    calls = [eval_length_cliff.spawn("aum", ["--variants", *v, "--limit", "6", "--lengths", "3"],
                                     f"smoke_pos_{k}.jsonl", POS, fresh=True) for k, v in POS_JOBS]
    print("return codes:", [c.get() for c in calls])


@app.local_entrypoint()
def pos():
    calls = [eval_length_cliff.spawn("aum", ["--variants", *v], f"phase8_pos_{k}.jsonl", POS) for k, v in POS_JOBS]
    print("return codes:", [c.get() for c in calls])


# Step 7a: download every released AuM checkpoint (README table) to the volume, survey them on CPU.
AUM_CKPTS = {
    "base-scratch_audioset": "1QgnyvGYxKd-q6twXf4i05jZA5xFIFs8j",
    "base-scratch_as20k": "11cbL_vizFFD7i6RvErSSEi9E3gRRIQWA",
    "base-scratch_vggsound": "1eAn8WEkfnB5pdon8o3PZMwFBsuuPu2L0",
    "base-scratch_voxceleb": "1Y3LboHg1RYLsuoKfOT3u4odF6opJZXlw",
    "base-scratch_spc_v2": "1wLFjYZxvJs2YBvDLYqOxVhMJnPKfhX5Z",
    "base-scratch_epic": "1vLX3LjAggNAusW6B17s9uc2OoduvnvJi",
    "small-imgnet_audioset": "1z-JdZTy52gW7RzhiTQozn6Ly2W4DOs9b",
    "small-imgnet_as20k": "1XDlZEHe0xQXnOLFh3CJVaS5cmZW_7C-t",
    "small-imgnet_vggsound": "11mEtjfHjkGGFjxVHvXIAX60KrBgWwWhQ",
    "small-imgnet_voxceleb": "1NoherLBbOP5eE1iMQ8joas1k0lYwAmd8",
    "small-imgnet_spc_v2": "1jhUKxzUo2TMHrd1a2vojjv1x9De_HyFe",
    "small-imgnet_epic": "1i9ANh01FWB8UY9ruQ81Ov5UnoXuhq0PQ",
    "base-audioset_vggsound": "1spsJXncpEXHKmIvDcB7ddkcgrzARpEeK",
    "base-audioset_voxceleb": "1dqWSIKTvA0wqKy-XTXYn-MUourMtHGrQ",
    "base-audioset_spc_v2": "1ikkU4COOqeCNCVTn4b7LulNr9p4Efr4M",
    "base-audioset_epic": "1wsRhPqtHryi3PQz1WPJYkMMOPbmOMXrV",
}


@app.function(image=image, volumes={VOL: volume}, timeout=3 * 3600, memory=8192)
def ckpt_survey() -> str:
    import os
    import subprocess
    d = f"{VOL}/ckpts"
    os.makedirs(d, exist_ok=True)
    for name, fid in AUM_CKPTS.items():
        p = f"{d}/{name}.pth"
        if os.path.exists(p) and os.path.getsize(p) > 1e6:
            continue
        r = subprocess.run(["gdown", f"https://drive.google.com/uc?id={fid}", "-O", p], capture_output=True, text=True)
        if r.returncode:
            print(r.stderr[-500:], flush=True)
        print(name, "rc", r.returncode, os.path.getsize(p) if os.path.exists(p) else 0, flush=True)
        volume.commit()
    os.makedirs(f"{VOL}/results_phase8", exist_ok=True)
    subprocess.run(["python3", f"{REPO}/scripts/phase8_ckpt_survey.py", "--ckpt-dir", d,
                    "--out", f"{VOL}/results_phase8/phase8_ckpt_survey.json"], check=True)
    volume.commit()
    return "ok"


@app.local_entrypoint()
def survey():
    print(ckpt_survey.remote())


# Step 7b-d (DECISIONS.md 2026-12-27 step 7 pre-registration).
PATCH = "phase8_patching_eval.py"
OTHER = {"base-scratch_spc_v2": "base_v1", "small-imgnet_spc_v2": "small_v2"}
STEP7_JOBS = (
    [(f"other_{c}_{g}", POS, ["--ckpt", f"/root/ckpts/{c}.pth", "--arch", a, "--variants", *vs])
     for c, a in OTHER.items()
     for g, vs in (("resample", ["resample"]), ("oracle", ["oracle_tile"]), ("chunk", ["chunk_max", "chunk_mean"]))]
    + [("cls", POS, ["--variants", "cls_content", "cls_center"])]
    + [(f"patch_L{L}_{i}", PATCH, ["--length", str(L), "--layers", *[str(l) for l in range(i, 24, 4)]])
       for L in (3, 5) for i in range(4)]
)


@app.function(image=image, volumes={VOL: volume}, gpu=GPU, timeout=4 * 3600, memory=16384)
def step7_job(script: str, extra_args: list[str], out_name: str, fresh: bool = False) -> int:
    import os
    import shutil
    import subprocess
    _stage()
    os.makedirs("/root/ckpts", exist_ok=True)
    for c in OTHER:
        if os.path.exists(f"{VOL}/ckpts/{c}.pth"):
            shutil.copy(f"{VOL}/ckpts/{c}.pth", f"/root/ckpts/{c}.pth")
    out = f"{VOL}/results_phase8/{out_name}"
    if fresh and os.path.exists(out):
        os.remove(out)
    env = {**os.environ, "PHASE8_DETERMINISTIC": "1", "PYTHONHASHSEED": "0"}
    try:
        r = subprocess.run(["python3", "-u", f"{REPO}/scripts/{script}", "--model", "aum", "--out", out,
                            *extra_args], cwd=REPO, env=env)
    finally:
        volume.commit()
    return r.returncode


@app.local_entrypoint()
def step7_smoke():
    calls = [step7_job.spawn(s, a + ["--limit", "6"] + ([] if s == PATCH else ["--lengths", "3"]),
                             f"smoke_s7_{k}.jsonl", fresh=True) for k, s, a in STEP7_JOBS]
    print("return codes:", [c.get() for c in calls])


@app.local_entrypoint()
def step7():
    calls = [step7_job.spawn(s, a, f"phase8_s7_{k}.jsonl") for k, s, a in STEP7_JOBS]
    print("return codes:", [c.get() for c in calls])


# Step 8 (DECISIONS.md 2026-12-27 step 8 pre-registration).
SCR = "/root/ckpts/base-scratch_spc_v2.pth"
STEP8_PATCH = (
    [(f"drop_base_L{L}", PATCH, ["--length", str(L), "--drop-only"]) for L in (3, 5)]
    + [(f"drop_scratch_L{L}", PATCH, ["--length", str(L), "--drop-only", "--ckpt", SCR]) for L in (3, 5)]
    + [(f"patch_scratch_L{L}_{i}", PATCH, ["--length", str(L), "--ckpt", SCR,
                                           "--layers", *[str(l) for l in range(i, 24, 4)]])
       for L in (3, 5) for i in range(4)]
)
C8 = ["--manifest", "results/phase8_confirm_manifest.json", "--lengths", "2", "3", "5"]
STEP8_QUANT = (
    [(f"scratch_{c}", ["--model", "aum", "--ckpt", SCR, "--conditions", c, *C8]) for c in ("fp", "w8a16")]
    + [(f"scratch_pt_s{s}", ["--model", "aum", "--ckpt", SCR, "--conditions", PT, "--calib-seeds", str(s),
                             "--clip-stats", *C8]) for s in (0, 1, 2)]
    + [("scratch_only_out_proj", ["--model", "aum", "--ckpt", SCR, "--conditions", f"{PT}_only_out_proj",
                                  "--calib-seeds", "0", *C8])]
    + [("scratch_dynout", ["--model", "aum", "--ckpt", SCR, "--conditions", f"{PT}_dynout", "--calib-seeds", "0", *C8])]
    + [(f"{m}_fp10", ["--model", m, "--conditions", "fp", "--manifest", "results/phase8_confirm_manifest.json",
                      "--lengths", "10"]) for m in ("ast", "aum")]
)


@app.function(image=image, volumes={VOL: volume}, gpu=GPU, timeout=4 * 3600, memory=16384)
def step8_job(script: str, args: list[str], out_name: str, fresh: bool = False) -> int:
    import os
    import shutil
    import subprocess
    _stage()
    os.makedirs("/root/ckpts", exist_ok=True)
    shutil.copy(f"{VOL}/ckpts/base-scratch_spc_v2.pth", SCR)
    out = f"{VOL}/results_phase8/{out_name}"
    if fresh and os.path.exists(out):
        os.remove(out)
    env = {**os.environ, "PHASE8_DETERMINISTIC": "1", "PYTHONHASHSEED": "0"}
    if script == PATCH:
        args = ["--model", "aum", *args]
    try:
        r = subprocess.run(["python3", "-u", f"{REPO}/scripts/{script}", "--out", out, *args], cwd=REPO, env=env)
    finally:
        volume.commit()
    return r.returncode


def _step8(prefix, extra_patch, extra_quant, fresh):
    jobs = [(s, a + extra_patch, k) for k, s, a in STEP8_PATCH] + \
           [(QUANT, a + extra_quant, k) for k, a in STEP8_QUANT]
    calls = [step8_job.spawn(s, a, f"{prefix}{k}.jsonl", fresh=fresh) for s, a, k in jobs]
    print("return codes:", [c.get() for c in calls])


@app.local_entrypoint()
def step8_smoke():
    _step8("smoke_s8_", ["--limit", "6"], ["--limit", "4"], True)


@app.local_entrypoint()
def step8():
    _step8("phase8_s8_", [], [], False)


# Phase 9: training-time fix (DECISIONS.md step 9 pre-registration).
FT = "phase9_finetune.py"


@app.function(image=image, volumes={VOL: volume}, gpu=GPU, timeout=10 * 3600, memory=32768, cpu=8)
def ft_job(args: list[str], fresh: bool = False) -> int:
    import os
    import shutil
    import subprocess
    import time
    _stage()
    if fresh and "--out-dir" in args:
        shutil.rmtree(args[args.index("--out-dir") + 1], ignore_errors=True)
    p = subprocess.Popen(["python3", "-u", f"{REPO}/scripts/{FT}", *args], cwd=REPO)
    last = time.time()
    while p.poll() is None:
        time.sleep(10)
        if time.time() - last > 300:
            volume.commit()
            last = time.time()
    volume.commit()
    return p.returncode


@app.local_entrypoint()
def ft_check():
    print("rc", ft_job.remote(["--check"]))


@app.local_entrypoint()
def ft_smoke():
    calls = [ft_job.spawn(["--arm", a, "--seed", "0", "--max-steps", "100", "--ckpt-every", "50",
                           "--out-dir", f"{VOL}/ft/smoke_{a}"], fresh=True) for a in ("native", "mixed")]
    print("return codes:", [c.get() for c in calls])


@app.local_entrypoint()
def ft_full():
    calls = [ft_job.spawn(["--arm", a, "--seed", str(s), "--out-dir", f"{VOL}/ft/{a}_s{s}"], fresh=True)
             for a in ("native", "mixed") for s in (0, 1)]
    print("return codes:", [c.get() for c in calls])


ARMS9 = [f"{a}_s{s}" for a in ("native", "mixed") for s in (0, 1)]
EVAL9 = (
    [(f"ft_{k}", POS, ["--ckpt", f"{VOL}/ft/{k}/final.pth", "--arch", "base_v1", "--variants", "resample"])
     for k in ARMS9]
    + [(f"ft_drop_{k}_L5", PATCH, ["--length", "5", "--drop-only", "--ckpt", f"{VOL}/ft/{k}/final.pth"])
       for k in ("mixed_s0", "native_s0")]
    + [(f"ft_quant_{k}", QUANT, ["--model", "aum", "--ckpt", f"{VOL}/ft/{k}/final.pth", "--conditions", "fp",
                                 PT, "--calib-seeds", "0", *C8]) for k in ("mixed_s0", "native_s0")]
)


@app.local_entrypoint()
def ft_eval_smoke():
    sm = lambda a: [x.replace("/ft/mixed_s0/", "/ft/smoke_mixed/").replace("/ft/native_s0/", "/ft/smoke_native/")
                    for x in a]
    calls = [step8_job.spawn(s, sm(a) + ["--limit", "4"] + (["--lengths", "3"] if s == POS else []),
                             f"smoke_p9_{k}.jsonl", fresh=True)
             for k, s, a in EVAL9 if "s0" in k]
    print("return codes:", [c.get() for c in calls])


@app.local_entrypoint()
def ft_eval():
    calls = [step8_job.spawn(s, a, f"phase9_{k}.jsonl") for k, s, a in EVAL9]
    print("return codes:", [c.get() for c in calls])


@app.local_entrypoint()
def ft10_smoke():
    print("rc", ft_job.remote(["--arm", "mixednoise", "--seed", "0", "--max-steps", "100", "--ckpt-every", "50",
                               "--out-dir", f"{VOL}/ft/smoke_mixednoise"], fresh=True))


@app.local_entrypoint()
def ft10_full():
    calls = [ft_job.spawn(["--arm", "mixednoise", "--seed", str(s), "--out-dir", f"{VOL}/ft/mixednoise_s{s}"],
                          fresh=True) for s in (0, 1)]
    print("return codes:", [c.get() for c in calls])
    ev = [step8_job.spawn(POS, ["--ckpt", f"{VOL}/ft/mixednoise_s{s}/final.pth", "--arch", "base_v1",
                                "--variants", "resample"], f"phase10_ft_mixednoise_s{s}.jsonl") for s in (0, 1)]
    print("eval return codes:", [c.get() for c in ev])


@app.local_entrypoint()
def ft10_eval():
    ev = [step8_job.spawn(POS, ["--ckpt", f"{VOL}/ft/mixednoise_s{s}/final.pth", "--arch", "base_v1",
                                "--variants", "resample"], f"phase10_ft_mixednoise_s{s}.jsonl") for s in (0, 1)]
    print("eval return codes:", [c.get() for c in ev])
