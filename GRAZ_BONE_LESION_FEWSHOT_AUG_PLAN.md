# GRAZ_BONE_LESION_FEWSHOT_AUG_PLAN.md — FULLY AUTOMATED FAST-TRACK (36 h) plan for Claude Code

**Project:** Few-shot generative augmentation for the rare "bone lesion" class (45 annotations) in GRAZPEDWRI-DX
**Version:** AUTO-36h. Zero human steps after launch. Every decision is made by a **pre-registered automatic rule** (§7) and logged.
**Deadline:** ~36 wall-clock hours from launch (`results/T0.txt`). GPU ≈ 12–15 L4-hours (≈ 20–26 Colab units).
**Platform:** Windows 11 + WSL2 Ubuntu 22.04 (repo `~/graz-lesion-aug`); Claude Code driven by `scripts/autopilot.sh` (headless loop); GPUs via Google Colab CLI (already logged in, Colab Pro); persistence = **the laptop** (results synced back from the VM after every job). Google Drive is **not used** (mounting it needs a human).
**Background:** `docs/FULL_PLAN_7DAY_reference.md` (do not execute), `docs/DESIGN_RATIONALE.md` (evidence).

---

## 0. Autonomy model (read first)

1. **Autopilot loop.** `scripts/autopilot.sh` runs `claude -p "<resume prompt>"` repeatedly (non-interactive). Each iteration: read `CLAUDE.md` → `docs/STATE.md` → do the next work chunk (≤ ~40 min of wall time, or launch/poll a remote job) → update `docs/STATE.md` → exit. The loop sleeps 60 s (or the poll interval in STATE) and restarts. It stops when `results/ALL_DONE` exists or at T0 + 36 h.
2. **No questions, ever.** Claude Code never asks the human. Where the 7-day plan had a human gate, apply the automatic rule in §7, write the decision + evidence to `reports/gates/G<k>.md`, commit, and continue.
3. **Best-assumption policy.** When something is ambiguous, choose the option that (a) preserves leakage-free, pre-registered evaluation, (b) keeps the primary comparison A0–A3 intact, (c) costs least time. Record every assumption in `docs/ASSUMPTIONS.md` (one line each, with time).
4. **Time boxes are hard.** If a phase exceeds its box, take its fallback immediately. At T0+22 h the analysis lock happens with whatever is complete; at T0+34 h the report is finalised regardless.
5. **Persistence without Drive.** The VM works in `/content/gla`. After every job, the VM packs new outputs into a tarball and Claude Code pulls it with `colab download` into `~/graz-lesion-aug/mirror/` (laptop). If a VM is pruned, a new VM is created, the needed state is pushed back with `colab upload` (or regenerated: raw data is re-downloaded from figshare, ~30–45 min), and work resumes from DONE markers.
6. **The laptop must stay on and online, plugged in.** `autopilot.sh` disables Windows sleep at start (`powercfg.exe /change standby-timeout-ac 0`) and restores it at the end. Leave the Ubuntu window open (closing it can stop WSL).
7. **Permissions.** The autopilot runs Claude Code with `--dangerously-skip-permissions` inside WSL, bounded by the deny list in `.claude/settings.json` (no `sudo`, no deleting outside the repo, no git force-push). This is required for zero-touch operation.

---

## 1. Scope

| Arm | What | Lesion presentations |
|---|---|---|
| **A0** | Real only | n |
| **A1** | Oversampling: each real positive image ×5 | 5n |
| **A2** | Real ×1 + Poisson copy-paste of real training lesions at 4n sites | 5n |
| **A3** | Real ×1 + diffusion inpainting (SD 1.5 + LoRA) at the **same** 4n sites — **primary** | 5n |
| A7 (auto-optional) | A3 + paired empty-inpaint negatives — run only if the 12 core jobs finish before T0+18 h | 5n |

n = training-fold lesion annotations (≈ 30). **Hypotheses (Holm over 3):** H1 A3 > A1 · H2 A3 > A2 · H3 A3 > A0. Prediction: |A3 − A2| < 5 pp; MDE ≈ 15–20 pp.
**Primary endpoint FROC-4:** pooled out-of-fold lesion sensitivity at FP/image {0.01, 0.02, 0.05, 0.1}; hit = IoU ≥ 0.3 or centre-in-box; per-fold thresholds; fold-stratified patient-cluster bootstrap (B = 2,000, BCa); paired patient permutation (5,000), Holm.
**Controls:** memorisation (SSCD), label-integrity gates, fingerprint (empty inpaints on test-fold hosts), C2ST, B12 judge validation (DINOv2 kNN contrast AUC), automated detector-as-judge log. (The human Turing test is replaced by C2ST + judge AUC — documented as a limitation.)

---

## 2. Locked decisions
| # | Decision | Value |
|---|---|---|
| D1 | Generator | `stable-diffusion-v1-5/stable-diffusion-inpainting`, fp16, `safety_checker=None` |
| D2 | Adaptation | LoRA r=8/α16 on UNet `to_q,to_k,to_v,to_out.0` + TE `q_proj,k_proj,v_proj`; token `sks`; prompt "a radiograph of sks bone lesion"; loss weight 1 + 2·M_lesion; LR 2e-4/4e-5; batch 8 bf16 (L4); steps ∈ {400, 800} chosen by rule |
| D3 | Editing | native crop ≈ 3× box → 512 → inpaint (strength 1.0, DPMSolver++ 25 steps, guidance ∈ {4, 7} by rule) → feathered composite inside mask |
| D4 | Placement | ORB+RANSAC registration of training-fold lesion sites into same-projection hosts; KDE fallback; bone overlap ≥ P10 of real |
| D5 | Candidates | 3/site; mandatory gates; uniform random choice among passers |
| D6 | Detector | YOLO11s, single class, imgsz 1024, 40 epochs (30 if slow), close_mosaic 5, 1,000 negatives, `val=False`, `last.pt`, seed 0 |
| D7 | CV | patient-grouped lesion-stratified 3-fold (StratifiedGroupKFold, 200-seed balance search) |
| D8 | Eval | blind until lock; FROC-4 primary; AP50 + image AUROC secondary |
| D9 | Compute | Colab L4 only (CPU VM for the data job) |

---

## 3. Timeline (wall clock from T0; all automatic)

| T0 + | Phase | VM |
|---|---|---|
| 0–1.5 h | **F0** bootstrap repo; create `data` VM; launch data job (download → inspect → parse → convert → cache tar) | CPU VM (data) |
| 1.5–3.5 h | **F1** splits, masks, placement, CP, empty inpaints, YOLO harness, smoke + timing → **G0/G1 auto** → tag `prereg-v1` | L4 VM `gpu` (created once; reused) |
| 3.5–5 h | **F2** LoRA fold 0 + 2×2 mini-sweep → **G2 auto** (one auto-retry allowed) | `gpu` |
| 5–8 h | **F3** LoRA folds 1–2 + generation + gates → **G3 auto** | `gpu` |
| 8–16 h | **F4** on-VM overnight queue: 12 trainings + blind predictions (+ A7 if time) | `gpu` |
| 8–16 h (parallel, laptop) | F5/F6 code written and tested on simulated predictions | — |
| 16–18 h | **F5** judge validation, C2ST, detector-as-judge log | `gpu` |
| ≤ 22 h | **G5 auto lock** → **F6** statistics + figures | laptop CPU (or VM) |
| 22–34 h | **F7** full report, supplement, slides (Markdown + PPTX via python-pptx) | — |
| 34–36 h | buffer; `results/ALL_DONE`; restore sleep settings; final `colab stop` of all sessions | — |

---

## 4. Environment and remote protocol (no Drive)

- **VM layout:** `/content/gla/{repo,raw,cache,artifacts,runs,preds,logs,results,hf_cache}`. `HF_HOME=/content/gla/hf_cache`.
- **Code push:** `scripts/remote/push_code.sh <session>` (tar → `colab upload` → extract → `pip install -r env/requirements.lock.txt` + `-e`). Use `colab exec -s <s> -f file.py` for all remote actions (non-interactive). Never use `repl`, `console`, `auth`, `drivemount`.
- **Detached jobs:** `scripts/remote/launch.sh <s> <job> "<cmd>"` (Popen, new session, log to `/content/gla/logs/<job>.log`); `scripts/remote/poll.sh` prints ALIVE/EXITED + log tail + GPU util.
- **Sync back (mandatory after every job):** `scripts/remote/sync.sh <s> <subpath...>` → on the VM: `tar czf /content/gla/sync_<ts>.tgz <subpaths> --newer-mtime=<last_sync>` → `colab download` → extract into `mirror/` on the laptop → record in `mirror/SYNC_LOG.md`. Always sync: `cache/meta`, `cache/splits`, `artifacts/{sites,lora,synth_index,banks}`, synthetic images at 1024, `runs/*/weights/last.pt`, `runs/*/{DONE,manifest.json,results.csv}`, `preds/`, `logs/`, `reports/`. Do **not** sync raw data or the 1024 image cache (re-creatable).
- **Restore after pruning:** `scripts/remote/restore.sh <s>`: `colab new` → `push_code.sh` → re-run `gla data all --skip-if-done` (re-downloads raw + rebuilds cache, ~45 min) → `colab upload` the mirrored artifacts tarball → relaunch the interrupted job (resumes from `last.pt`/DONE).
- **Keep-alive:** the autopilot polls running jobs every 10–15 min with a tiny `colab exec` (keeps the kernel active). The on-VM queue also writes a heartbeat each minute.
- **Budget:** `colab usage` before/after each session → `results/budget.csv`. Hard stop: if the balance falls below 10 units, skip optional work (A7, extra encoders) and finish with what exists.
- **Session hygiene:** at most two VMs alive (data, gpu); `colab stop` the data VM as soon as the cache is built and synced; stop `gpu` when the queue finishes and F5 embeddings are done.

---

## 5. Phases

### F0 — Bootstrap + data job (box 1.5 h)
- F0.1 Repo skeleton (`CLAUDE.md` §5 without Kaggle/Drive), `pyproject.toml`, `Makefile` (`test`, `smoke`, `lock`), `env/requirements.in` (diffusers, transformers, accelerate, peft, safetensors, huggingface_hub, ultralytics, opencv-python-headless, scikit-image, scikit-learn, scipy, pandas, pyarrow, omegaconf, typer, rich, tqdm, pyyaml, matplotlib, python-pptx). Do not reinstall torch. Freeze `env/requirements.lock.txt` after the first VM install.
- F0.2 Remote scripts (`docs/IMPLEMENTATION_NOTES.md` §1 adapted to `/content/gla` + `sync.sh`, `restore.sh`). Check `colab --help` flags first and adapt.
- F0.3 `colab new -s data` (CPU; use `--gpu L4` only if CPU download/convert is too slow) → push code → launch `gla data all`: download the 6 figshare files (`aria2c -x 8` if available else `wget -c`; byte sizes in config), unzip, **inspect first** (`reports/00_structure.txt`: `yolov5/meta.yaml`, one Supervisely JSON, `dataset.csv` header), parse, audit, convert (16→8-bit 0.5–99.5 percentile; cache at 1024; native 8-bit copies for lesion images + host candidates), and build the tar cache. Then `colab upload` is not needed — the `gpu` VM builds its own cache by running the same command (deterministic) OR receives the cache tar via VM→laptop→VM transfer if that is faster (measure: if the cache tar < 4 GB, transfer; else rebuild).
- F0.4 Unit tests (filename parser, polygon/box scaling, split integrity, `assert_no_leak`, FROC toy case, composite outside-mask exactness, bootstrap-weights identity).

### F1 — Data products, baselines, harness (box 2 h) → G0/G1 auto
- Annotations (`images.parquet`, `lesions.parquet`; bonelesion class index from `meta.yaml`); audit + 45-lesion montage.
- Splits: StratifiedGroupKFold(3), groups=patient, y=lesion presence, seed search 0–199 (min imbalance of lesion annotations + lesion-bearing patients). Lists per fold: positives; 1,000 negatives (no `diagnosis_uncertain`); 400-image host pool (no boneanomaly/cast/metal/foreignbody/diagnosis_uncertain; disjoint from negatives); test; 50-image dummy val.
- Bone mask (CLAHE → multi-Otsu top class → close → fill → largest components); τ_bone,f = max(0.5, P10 of real overlaps).
- Placement: 300 training sites/fold + 100 test-fold fingerprint sites/fold (training-fold sources → test-fold hosts); KDE fallback; QA figure.
- Poisson CP for all 300 sites (+ hard-paste artefacts); empty inpaints (base SD, prompt "", guidance 1.0) for training sites + fingerprint sites.
- YOLO harness (symlink oversampling, `nc: 1`), resume-safe trainer, predictor (conf 0.001, iou 0.6, max_det 30); smoke test (2 epochs, 200 images); 1-epoch timing on the A1 list.
- **G0/G1 auto** (§7) → fill PREREG blanks → commit → `git tag prereg-v1`.

### F2 — Generator pilot, fold 0 (box 1.5 h) → G2 auto
- Vendor diffusers `examples/research_projects/realfill/train_realfill.py` → `src/gla/gen/train_lesion_lora.py` (Apache-2.0 header kept); `LesionCropDataset` + weighted loss (`docs/IMPLEMENTATION_NOTES.md` §5); save adapters at 400 and 800 steps.
- Mini-sweep: {400, 800} × guidance {4, 7}, 20 training-fold sites × 3 candidates; gates incl. memorisation vs fold-0 training lesions; metrics: site pass rate, memorisation reject rate, contrast median, diversity (mean pairwise SSCD distance), seam score (§7 G2), quick C2ST (DINOv2, accepted vs real training-fold lesion crops, LOPO).
- **G2 auto** (§7); grids saved for the report.

### F3 — Pools for all folds (box 2.5 h) → G3 auto
- LoRA folds 1–2 with the chosen step count; 300 sites × 3 candidates per fold; gates; random passer per site → `diff_order`; memorisation (SSCD, reject if ≥ min(τ_A, τ_B)); composite → 1024 `INTER_AREA`.
- **G3 auto** (§7). Build `configs/queue_overnight.yaml` (A0, A1, A2, A3 per fold, folds 0→2).

### F4 — Overnight queue (≈ 6–8 L4-h)
- Launch `gla queue run` once (detached). Each job: build arm → train → predict test (blind) → predict fp_empty/fp_clean → pack outputs. The autopilot polls every 15 min and syncs finished jobs.
- While it runs: write and unit-test F5/F6 code on **simulated** predictions (stats simulation with 0 and 20 pp true differences, 200 sims → `reports/stats_simulation.md`).
- If the 12 core jobs finish before T0+18 h and units ≥ 15 → append A7 × 3 folds.

### F5 — Judge, C2ST, logs (box 2 h)
- B12 judge (DINOv2-base; RAD-DINO only if < 15 min extra): banks per fold from training patients (L ≈ 30 lesion crops, N = 300 host crops pre-edit, A = 100 artefacts: hard-paste CP, Gaussian blobs, empty inpaints, intensity-inverted lesions); s = mean top-3 cos to L − mean top-3 cos to N (LOPO for real); AUC(L vs N), AUC(L vs A) with cluster-bootstrap CI; share of A3 lesions with s ≥ τ_p.
- C2ST (DINOv2 logistic regression, grouped 5-fold) for A3 and CP vs real.
- Detector-as-judge log (post-lock part: A0 confidence on synthetic boxes vs real test lesions).

### F6 — Lock + analysis (box 2 h) → G5 auto
- Lock rule (§7). Then: matching, per-fold FROC thresholds, pooled FROC-4 + curve, pooled AP50, image AUROC, per-fold AP; bootstrap + permutation + Holm; fingerprint McNemar; tables + figures (FROC curves, forest plot, gate funnel, fingerprint bars, sample grids).

### F7 — Report and slides (box 10 h, mostly writing)
- `reports/final_report.md` (+ `reports/final_report.docx` via pandoc if available, else python-docx): abstract, gap, methods, results with CIs, controls, limitations (45 lesions; few patients; label noise; no clinician or human-reader validation — automated C2ST/judge only; 8-bit conversion; fast-track training length; single dataset; OpenRAIL-M research-only use), future work (A4–A9, seeds, reader study, FRD).
- Supplement: all 45 real crops, 45 random accepted synthetic, most-similar pairs, funnel, decisions log (`reports/gates/*.md`, `docs/ASSUMPTIONS.md`, `docs/DEVIATIONS.md`).
- Slides: `reports/slides.pptx` (python-pptx, 10–12 slides from the figures).
- Finish: write `results/ALL_DONE`, stop all Colab sessions, restore Windows sleep settings, final commit + tag `final`.

---

## 6. Configuration
`configs/default.yaml` (FAST values), `configs/arms.yaml`, `configs/queue_overnight.yaml`, `configs/paths_auto.yaml` (VM root `/content/gla`, laptop mirror `mirror/`). Set `GLA_PATHS=configs/paths_auto.yaml`.

---

## 7. Automatic decision rules (replace all human gates)

Each rule writes `reports/gates/G<k>.md` (inputs, numbers, decision, time) and commits.

**G0 (data, after F1):**
- Lesion parse: 45 objects / 42 images expected. If 40–50 found → proceed, log the difference. If < 40 or > 50 → re-inspect the parser once (≤ 20 min); then proceed with what is found and log.
- Polygon vs YOLO box IoU < 0.9 for a lesion → keep it, log it.
- Splits: proceed if every test fold has ≥ 10 lesion annotations; else take the best seed anyway and log low power.
- imgsz: 1024 unless the median lesion short side at 1024 < 12 px (then 1280, and epochs 30).
- Placement: if registration acceptance < 20% → KDE fallback (automatic).
- → fill PREREG blanks, commit, tag `prereg-v1`.

**G1 (timing, after smoke):** projected run time at 40 epochs ≤ 35 min → keep; ≤ 50 min → 30 epochs; > 50 min → 30 epochs and 700 negatives. Log.

**G2 (generator, after the pilot):**
Eligible config ⇔ memorisation reject ≤ 0.30 **and** site pass ≥ 0.30 **and** contrast median within the real-lesion IQR **and** seam score ≤ P95 of the CP seam scores (seam score = mean gradient magnitude on a 2-px ring at the mask boundary, normalised by the host's gradient magnitude in the surrounding ring) **and** quick C2ST AUC ≤ 0.95.
Choose the eligible config with the highest pass × diversity (ties: fewer steps, lower guidance).
If none is eligible → **one automatic retry** chosen by the failing criterion: memorisation → 300 steps; low pass/faint contrast → guidance 7.5 and loss weight 4 (retrain 800 steps); seam/C2ST failure → mask dilation 5 px and feather σ 3 px (no retrain). Re-run the sweep on the retry config(s).
Still none → **Fallback** (§10) automatically.

**G3 (pools):** per fold, if accepted < 4n → generate 150 extra sites (once); if still < 4n → use k = accepted count for both A2 and A3 in that fold (matched), log. If memorisation reject > 0.5 in any fold → retrain that fold at 300 steps once; then proceed and log.

**G5 (lock):** lock when all 12 core jobs are DONE, or at T0+22 h with whatever is DONE (missing runs reported). Optional A7 included only if DONE at lock time.

**Deadline rules:** at T0+30 h, stop all non-writing work; at T0+34 h, finalise outputs regardless of state.

---

## 8. GPU budget
Data (CPU) ~1.5 h · smoke/timing/empty inpaints ~0.5 L4-h · LoRA f0 + sweep ~0.75 · LoRA f1–2 ~0.6 · generation ~1.5 · 12 YOLO runs + predictions ~6–8 · judge/C2ST ~0.3 · restore overhead (if pruned) ~1 → **≈ 11–14 L4-h ≈ 20–26 units**.

---

## 9. Risks (automatic responses)
| Risk | Signal | Automatic response |
|---|---|---|
| VM pruned | `colab exec` 404/401 or stale heartbeat > 10 min | `restore.sh`, resume from DONE/last.pt |
| Colab CLI auth expired | 401 on every command | retry after 2 min ×3; then log "AUTH EXPIRED — human needed" to `docs/STATE.md` and keep doing laptop-side work (the only unavoidable human dependency) |
| Data download slow | > 45 min | parallel `aria2c`; continue coding |
| Generator fails | G2 rule | retry once, then Fallback |
| YOLO slow | G1 rule | fewer epochs/negatives |
| Units low | < 10 | skip optional work |
| Laptop sleeps | autopilot not running | powercfg change at start; the on-VM queue continues meanwhile |
| Time overrun | behind §3 by > 2 h | cut order §10 |

---

## 10. Cut order and fallback
**Cut order:** A7 → RAD-DINO → C2ST for CP → stats simulation (use analytic MDE) → per-fold AP → slides (keep report).
**Never cut:** A1 and A2 baselines, memorisation gate, fingerprint test, patient-grouped pooled OOF statistics, lock.
**Fallback (generator fails G2):** queue A0, A1, A2, A9 (oversampling ×5 + CP 4×) and report the leakage-free baseline benchmark; GenAI component = lesion-erasure counterfactuals after the lock (base SD inpainting erases real test-fold lesions; measure each detector's confidence drop and erase-then-reinpaint controls).
