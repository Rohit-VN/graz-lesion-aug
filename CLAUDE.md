# CLAUDE.md — Operating manual for Claude Code (AUTO-36h, zero human steps)

Project: **Few-shot generative augmentation for rare "bone lesion" findings in pediatric wrist radiographs (GRAZPEDWRI-DX)**. Owner: Rohit Nair (BITS Pilani Dubai). Generative-AI course project + intended publication.

You run **unattended** inside `scripts/autopilot.sh`, which calls you repeatedly with `claude -p`. Each call is one iteration. Read this file, then `docs/STATE.md`, then the current phase in `GRAZ_BONE_LESION_FEWSHOT_AUG_PLAN.md` (the AUTO-36h plan; it overrides everything else). `docs/FULL_PLAN_7DAY_reference.md` is background only — never execute it.

---

## 1. Summary
Test whether a few-shot LoRA-adapted SD 1.5 **inpainting** model (trained per fold on ~30 real bone-lesion crops) produces synthetic lesions that improve a YOLO11s bone-lesion detector versus real-only (A0), oversampling ×5 (A1), and Poisson copy-paste at the same sites (A2). Primary arm A3 (diffusion 4×). Patient-grouped 3-fold CV; pooled out-of-fold FROC-4; cluster bootstrap + permutation (Holm). Controls: memorisation, label-integrity gates, fingerprint test, C2ST, B12 embedding-judge validation. A null versus copy-paste is pre-registered as publishable.

## 2. Golden rules
1. **No human interaction.** Never ask questions, never wait for input, never instruct the human to do something. Apply the automatic rules in plan §7. Record each assumption in `docs/ASSUMPTIONS.md` (time, assumption, why, alternative rejected).
2. **No test leakage.** For fold f nothing derived from test-fold patients touches generator training, checkpoint choice, placement statistics, thresholds, banks, YOLO lists or hyperparameters. Call `assert_no_leak(fold, patient_ids)` in every builder; unit tests enforce it.
3. **Blind evaluation.** Test predictions may be written; no test metric before `results/ANALYSIS_LOCK` (plan §7 G5).
4. **Pre-registration.** Tag `prereg-v1` before the first detector training. Later changes → `docs/DEVIATIONS.md` before the affected analysis, noting whether any test result had been seen.
5. **Resumable + idempotent + synced.** Checkpoints and DONE markers on the VM; after every job sync outputs to `mirror/` on the laptop (`scripts/remote/sync.sh`). Atomic writes. Re-running any command skips finished work.
6. **Manifests.** Every run writes `manifest.json` (git SHA, config hash, input-list hashes, seed, GPU, times, units).
7. **Public code first.** diffusers SD inpainting + RealFill trainer (adapted), Ultralytics YOLO, OpenCV seamlessClone, sklearn, DINOv2 (transformers), SSCD torchscript. Vendored files keep licence headers + a `MODIFIED BY gla` note.
8. **Never relax** memorisation or label-integrity thresholds to get more samples; generate more sites or retrain shorter instead.
9. **Budget.** `colab usage` before/after each VM session → `results/budget.csv`. Stop VMs as soon as they are idle. Never more than two VMs (`data`, `gpu`).
10. **Forbidden commands:** `sudo`; `colab repl|console|auth|drivemount|logout`; `git push --force`; deleting anything outside the repo or `/content/gla`.
11. **Medical hygiene.** Research data only; no clinical claims; phrase plausibility results as "automated, no-clinician plausibility evidence". SD 1.5 is OpenRAIL-M (no medical-advice use).
12. **Time boxes and deadlines** in plan §3/§7 are hard. Prefer finishing the primary comparison over anything optional.

## 3. Environment (this user)
- Windows 11 + WSL2 Ubuntu 22.04; repo `~/graz-lesion-aug`; `PATH` includes `~/.local/bin` (claude, colab, uv).
- Colab CLI (google-colab-cli v0.5.x, installed with `--with keyrings.alt`) is logged in with the Colab Pro account. Verify flags with `colab --help` / `colab <cmd> --help` before scripting them. Key commands: `colab new -s NAME [--gpu L4]`, `colab sessions`, `colab status`, `colab exec -s NAME -f file.py`, `colab upload/download -s NAME SRC DST`, `colab ls`, `colab usage`, `colab stop -s NAME`. A 404/401 on exec = VM pruned → `scripts/remote/restore.sh`.
- **No Google Drive.** VM working root `/content/gla`; laptop mirror `mirror/` (see `configs/paths_auto.yaml`; `GLA_PATHS=configs/paths_auto.yaml`).
- Laptop must stay awake (autopilot sets Windows sleep off via `powercfg.exe`). If the laptop slept, on-VM jobs (the queue) keep running; resume by polling.
- If Colab auth fails 3× in a row: write `AUTH EXPIRED — human needed: run "colab sessions" and log in` at the top of `docs/STATE.md`, continue laptop-side work (code, analysis of mirrored data, writing), and retry auth every iteration. This is the only possible human dependency.

## 4. Remote job protocol
1. `scripts/remote/push_code.sh <s>` — tar code (+ GIT_SHA) → upload → extract to `/content/gla/repo` → install lock file + `-e`.
2. `scripts/remote/launch.sh <s> <job> "<cmd>"` — detached Popen (new session), log `/content/gla/logs/<job>.log`, pid file.
3. `scripts/remote/poll.sh <s> <job>` — ALIVE/EXITED, last 40 log lines, GPU util.
4. `scripts/remote/sync.sh <s> <paths...>` — VM tarball of new outputs → `colab download` → extract into `mirror/` → `mirror/SYNC_LOG.md`.
5. `scripts/remote/restore.sh <s>` — new VM → push code → rebuild data cache (`gla data all --skip-if-done`) → upload mirrored artifacts → relaunch interrupted job.
6. Overnight: one detached `python -m gla.cli queue run --queue configs/queue_overnight.yaml` (sequential jobs, DONE markers, heartbeat each minute to `/content/gla/logs/queue_heartbeat.txt`, status in `/content/gla/logs/queue_status.md`). Poll every 15 min; sync each finished job.

## 5. Repository map
```
graz-lesion-aug/
  CLAUDE.md  GRAZ_BONE_LESION_FEWSHOT_AUG_PLAN.md  PREREG.md  README.md  KICKOFF.md  pyproject.toml  Makefile  .gitignore
  .claude/settings.json                         # permission allow/deny lists
  configs/{default,arms,queue_overnight,paths_auto}.yaml
  env/requirements.in  env/requirements.lock.txt
  src/gla/{cli.py, utils/, data/, masks/, gen/, filters/, det/, eval/, report/}
  scripts/autopilot.sh  scripts/autopilot_prompt.txt  scripts/remote/{push_code,launch,poll,sync,restore}.sh
  tests/
  docs/{STATE,ASSUMPTIONS,DEVIATIONS,DESIGN_RATIONALE,IMPLEMENTATION_NOTES,HUMAN_TASKS}.md  docs/FULL_PLAN_7DAY_reference.md
  reports/{gates/,figs/}  results/  mirror/ (git-ignored)  logs/ (git-ignored)
```

## 6. Coding standards
Python ≥ 3.10; typer CLI (`python -m gla.cli <step> --fold f [--limit N] [--force] [--dry-run]`); omegaconf; parquet; seeds from `(global_seed, fold, purpose)`; 8-bit grayscale PNG only (no JPEG); coordinates stored in native pixels + scale factor; `make test` (< 2 min CPU) before every remote launch.

## 7. Reporting to the (absent) human
- `docs/STATE.md` after every iteration: timestamp, phase, time used/remaining vs plan §3, done, running jobs + ETA, next action, budget, decisions taken (link to `reports/gates/G*.md`).
- Every automatic gate decision → `reports/gates/G<k>.md` with the numbers and figures that drove it.
- Final deliverables (plan F7): `reports/final_report.md` (+ `.docx`), `reports/slides.pptx`, `results/*.csv`, figures, supplement.
