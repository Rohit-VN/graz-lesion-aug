# CLAUDE.md — Operating manual for Claude Code

Project: **Few-shot generative augmentation for rare "bone lesion" findings in pediatric wrist radiographs (GRAZPEDWRI-DX)**.
Owner: Rohit Nair (undergraduate, BITS Pilani Dubai). Purpose: Generative-AI course project + intended publication.

Read this file fully at the start of every session. Then read `GRAZ_BONE_LESION_FEWSHOT_AUG_PLAN.md` (the master plan), `PREREG.md` (frozen hypotheses), and `docs/STATE.md` (where we are; you maintain it).

---

## 1. The one-paragraph summary

We test whether a few-shot, LoRA-adapted Stable Diffusion 1.5 **inpainting** model, trained per fold on ~30 real GRAZPEDWRI-DX bone-lesion crops, can generate synthetic lesions that improve a YOLO11s bone-lesion detector, compared with: (i) real data only, (ii) oversampling real positives to the same number of lesion presentations, and (iii) Poisson copy-paste of real lesions at the **same sites**. Evaluation is patient-grouped 3-fold CV with pooled out-of-fold, lesion-level sensitivity at fixed false positives per image (FROC-style), a paired patient-cluster bootstrap, and a paired cluster permutation test. Controls: fingerprint (empty-inpaint) test, memorisation (copy-detection) test, and no-clinician plausibility metrics. A null result against copy-paste is a pre-registered, publishable outcome.

---

## 2. Golden rules (never break these)

1. **No test leakage.** For fold `f`, nothing derived from test-fold patients may touch: generator training, LoRA checkpoint choice, placement statistics, bone-mask calibration, gate thresholds, memorisation banks, judge banks, YOLO training lists, epochs/hyperparameters. Every builder must call `gla.data.splits.assert_no_leak(fold, patient_ids)` before writing outputs. Unit tests enforce it.
2. **Blind evaluation.** Test-fold predictions may be *written* after each training run, but **no test metric is computed until the analysis lock** (`make lock` → creates `results/ANALYSIS_LOCK`). The only exception is the fold-0 *inner-split* adequacy pilot (PLAN §P5.4), which never uses test-fold data.
3. **Pre-registration.** `PREREG.md` is frozen at git tag `prereg-v1` before the first detector training run. Any change afterwards goes in `docs/DEVIATIONS.md` (date, what, why, whether results were seen) **before** the affected analysis runs.
4. **Everything resumable and idempotent.** Long jobs checkpoint to Google Drive; re-running a command skips finished work (check output manifest). Write files atomically (`*.tmp` → `os.replace`).
5. **Every run writes a manifest** (`manifest.json`): git SHA, dirty flag, config hash, input-list hashes, seed, GPU name, start/end time, wall time, estimated compute units. Official runs refuse to start on a dirty git tree (`--allow-dirty` only for smoke tests).
6. **Prefer public, vendored code.** Do not re-implement what exists: diffusers RealFill trainer (adapted), diffusers inpainting pipeline, Ultralytics YOLO, SSCD, DINOv2 via transformers, frd-score, OpenCV seamlessClone, scikit-learn StratifiedGroupKFold. Vendored files keep their licence header and a `# MODIFIED BY gla:` changelog at the top.
7. **Stop and ask the human at decision gates G0–G5** (PLAN §7). Write a short gate report `reports/gates/G<k>.md` with figures, then wait for the human's go/no-go. Never silently change the design.
8. **Do not run interactive Colab CLI commands** (`colab repl`, `colab console`, `colab auth`, `colab drivemount`). Those need a human at the terminal — ask the human to run them.
9. **Budget discipline.** Before and after each GPU job, run `colab usage` (Mode A) and append to `results/budget.csv` (date, session, GPU, job, minutes, units before/after). Stop sessions as soon as a job finishes (`colab stop -s NAME`). Never leave an idle GPU session.
10. **No secrets or data in git.** `.gitignore` covers `data/`, `cache/`, `runs/`, `*.pt`, `*.safetensors`, `*.png` (except `reports/figs/`), `.env`, `kaggle.json`.
11. **Medical-claims hygiene.** Never describe outputs as clinically validated. Use the phrase "no-clinician plausibility evidence". SD 1.5 weights are CreativeML OpenRAIL-M (use restrictions include not providing medical advice/result interpretation): we generate research training data only; say so in the paper's ethics/limitations.

---

## 3. Environment modes

### Mode A (recommended): Claude Code on the local machine + Google Colab CLI for GPUs + Google Drive for persistence
- Local OS must be Linux, macOS, or Windows **WSL2** (Colab CLI does not support native Windows).
- Claude Code edits code locally (git repo). GPU jobs are pushed to Colab VMs with the **Google Colab CLI** (`google-colab-cli`, released June 2026; v0.5.x at time of writing — always check `colab --help` and `colab <cmd> --help`, flags may have changed).
- Google's own agent skill for the CLI is vendored at `.claude/skills/colab-operator/SKILL.md` (fetch it in P0 from `https://github.com/googlecolab/google-colab-cli/tree/main/skills/colab-operator`). Follow it.
- Key CLI facts (verify): `colab new -s NAME --gpu L4`, `colab sessions`, `colab status`, `colab exec -s NAME -f script.py` (sends a local file's content to the remote kernel), `colab upload/download -s NAME LOCAL REMOTE`, `colab ls`, `colab install -s NAME -r requirements.txt`, `colab log`, `colab usage`, `colab stop -s NAME`, `colab run --gpu L4 [--keep] script.py` (ephemeral VM). `/content` is wiped when the VM stops. Kernel state persists across `exec` calls in the same session. A 404/401 on exec means the VM was pruned → re-create and resume.
- Drive: the **human** runs `colab drivemount -s NAME` once per new session (interactive). Then `/content/drive/MyDrive/graz-lesion-aug/` is the persistent root.

### Mode B (fallback): Claude Code running inside the Colab Pro browser terminal
- See PLAN §3.2. Keep the browser tab open (Colab Pro has no background execution). Same Drive layout. Same scripts.

### Kaggle overflow lane (optional)
- Kaggle T4×2 GPUs (P100 retired Sept 2026), ~30 GPU-h/week, 12 h sessions. Driven from local with the `kaggle` CLI (`kaggle kernels push/status/output`, `kaggle datasets create/version`). Used only for YOLO arm runs. See PLAN §3.3.

---

## 4. Remote job protocol (Mode A)

All long jobs (> 3 min) must run **detached** on the VM so a dropped local connection does not kill them:

1. `scripts/remote/push_code.sh NAME` — tars `src/ configs/ scripts/ pyproject.toml GIT_SHA` → `colab upload` → extracts to `/content/repo` → `pip install -e /content/repo` (quiet, from `env/requirements.lock.txt`).
2. `scripts/remote/launch.sh NAME JOB_ID "python -m gla.cli <command> <args>"` — uses `colab exec` to start the command with `subprocess.Popen(..., start_new_session=True)` writing stdout/stderr to `/content/drive/MyDrive/graz-lesion-aug/logs/JOB_ID.log`, and writes `logs/JOB_ID.pid`.
3. `scripts/remote/poll.sh NAME JOB_ID` — prints last 40 log lines, `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv`, and whether the PID is alive. Poll every 10–15 minutes (this also keeps the session active). Use the Monitor/sleep pattern; do not busy-loop.
4. On completion, the job writes `DONE` + `manifest.json` in its output dir. Then `colab stop -s NAME` unless another job is queued.
5. If the VM disappears: `colab new` again, human remounts Drive, `push_code.sh`, re-launch the same command — it resumes from Drive checkpoints.

The first time, run the **liveness test** (PLAN §P0.6) to confirm that a detached job survives ≥ 90 min with only periodic polling. If it does not, switch long jobs to Mode B or Kaggle.

---

## 5. Repository map (create in P0)

```
graz-lesion-aug/
  CLAUDE.md  GRAZ_BONE_LESION_FEWSHOT_AUG_PLAN.md  PREREG.md  README.md  pyproject.toml  Makefile  .gitignore
  .claude/skills/colab-operator/SKILL.md      # vendored from Google
  configs/default.yaml  configs/arms.yaml  configs/paths_modeA.yaml  configs/paths_modeB.yaml
  env/requirements.in  env/requirements.lock.txt
  src/gla/
    cli.py                      # typer app: every pipeline step is a subcommand
    utils/{io,seed,manifest,drive,budget,log}.py
    data/{download,convert,annotations,audit,splits,lists}.py
    masks/{bone,placement,shapes}.py
    gen/train_lesion_lora.py    # vendored+adapted from diffusers research_projects/realfill/train_realfill.py (Apache-2.0)
    gen/{infer_inpaint,empty_inpaint,poisson_cp,composite,prompt_perturb}.py
    filters/{gates,embed,memorization,judge}.py
    det/{build_arm,train_yolo,predict}.py
    eval/{matching,froc,bootstrap,permutation,fingerprint,plausibility,c2st,tstr,ap}.py
    report/{figures,tables,rating_app}.py
  scripts/remote/{push_code,launch,poll,fetch,setup_vm}.sh
  scripts/kaggle/{make_dataset,push_job,collect}.sh
  tests/                        # pytest; run `make test` before every GPU launch
  docs/STATE.md  docs/DEVIATIONS.md  docs/DESIGN_RATIONALE.md  docs/HUMAN_TASKS.md
  reports/gates/  reports/figs/  results/
```

Drive layout (`DRIVE=/content/drive/MyDrive/graz-lesion-aug`):
```
$DRIVE/cache/      # converted images (tar shards), meta parquet, splits
$DRIVE/artifacts/  # LoRA adapters, generated candidates, synthetic images, banks, embeddings
$DRIVE/runs/       # YOLO runs (weights, results.csv, manifests)
$DRIVE/preds/      # test predictions parquet (written blind)
$DRIVE/logs/       # job logs, pids
$DRIVE/results/    # final metrics after ANALYSIS_LOCK
```

---

## 6. Coding standards

- Python ≥ 3.10 (Colab default). Type hints. `typer` CLI, `omegaconf` configs, `pandas`/`pyarrow` parquet, `numpy`, `opencv-python-headless`, `scikit-image`, `scikit-learn`.
- Seeds everywhere via `gla.utils.seed.seed_all(seed)`; all random choices derive from `(global_seed, fold, purpose)` hashes so they are reproducible and independent.
- Pure functions + thin CLI wrappers. Each CLI step: `--fold`, `--config`, `--dry-run`, `--limit N` (smoke tests), `--force` (recompute).
- `make test` (pytest, < 2 min, CPU) must pass before any remote launch. `make smoke` runs the end-to-end tiny pipeline (PLAN §11).
- Log with `rich`/`logging`; one log file per job.
- Images: 8-bit single-channel PNG everywhere after conversion (never JPEG — compression would differ between arms). Coordinates: always store polygons/boxes in **native pixel coordinates** plus the scale factor; convert at use.

---

## 7. Communication with the human

- Keep `docs/STATE.md` current: phase, last completed task, running jobs (session, job id, ETA), next action, open questions, budget used.
- At each gate: write `reports/gates/G<k>.md` (≤ 1 page + figures), then ask: "Gate G<k>: GO / CHANGE / STOP?".
- Human-only tasks are listed in `docs/HUMAN_TASKS.md` with the exact command or URL. Ask early so they are not on the critical path (e.g., Drive mount, Kaggle token, rating sessions ≥ 48 h apart).
- When unsure whether something leaks test information or changes a pre-registered element: stop and ask.

---

## 8. Quick command reference (Mode A; verify flags with --help)

```bash
# session lifecycle
colab new -s graz --gpu L4          # human may need to approve auth the first time
colab drivemount -s graz            # HUMAN runs this (interactive)
scripts/remote/push_code.sh graz
scripts/remote/launch.sh graz p6_lora_f0 "python -m gla.cli train-lora --fold 0"
scripts/remote/poll.sh graz p6_lora_f0
colab download -s graz /content/drive/MyDrive/graz-lesion-aug/reports/gates/G2_grid.png reports/figs/
colab usage
colab stop -s graz

# kaggle lane
scripts/kaggle/push_job.sh A1 0 0     # arm, fold, seed
kaggle kernels status <user>/graz-a1-f0-s0
scripts/kaggle/collect.sh A1 0 0
```
