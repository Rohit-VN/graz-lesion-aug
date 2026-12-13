# PLAN_ROUND2.md — GRAZPEDWRI-DX bone-lesion study, round 2

Audience: Claude Code, working in the `graz-lesion-aug` repo (round-1 commit `170fbc5`, tag `final`).
Author of the plan: prepared for Rohit Vinod Nair, 13 Dec 2026. Hard budget: **70 Colab compute units**.

---

## 0. Operating contract (read first, obey always)

**Goal.** Get a stronger, more credible result from the remaining 70 units. In practice that means:
1. Lift the detector out of its floor regime with three changes from the literature, fixed in advance: hard negatives, a less aggressive scale augmentation, and in-domain pretraining.
2. On that stronger regime, ask whether new lesion appearance (copy-paste or diffusion) helps more than showing the same real lesions more often. Match the dose and run 2 seeds.
3. Add a second seed to the round-1 arms A1–A3.
4. Re-analyse round 1 on the laptop at no compute cost.

**Hard rules**
1. **No test-fold tuning.** Every choice below is fixed in this plan or made on training-fold data by a rule stated here. Nothing is chosen by looking at test-fold metrics. The test folds were already seen in round 1, so round 2 is a *pre-specified follow-up*, not a fresh confirmation, and documents say so.
2. **Tag `prereg-v2a` before any GPU work.** It contains §4 of this plan verbatim plus the filled `PREREG_v2.md`. Values produced later by the stated rules (hard-negative list hash, epoch choice, pretrain sanity) are recorded in `PREREG_v2.md` §Rule outputs. They are not deviations. Any other change goes to `docs/DEVIATIONS.md` *before* the affected run or analysis.
3. **Never touch round-1 locked artefacts.** Leave `results/ANALYSIS_LOCK`, `results/*.csv` and `mirror/preds/*_s0/` as they are. All new outputs go under `results/r2/`, `results/exploratory_r1/`, `mirror/preds/<run>/` (new runs only) and `reports/r2/`.
4. **Single agent.** Use an `flock` on `logs/AGENT.lock` (see WP0). If the lock is held, exit without touching files or VMs.
5. **Budget guard.** Stop launching GPU jobs if (projected units after the next job) < **6** (reserve). The VM-side queue enforces this itself (WP7), so it keeps working when the laptop agent is stalled by usage limits.
6. **Blind rule.** No test metric for a round-2 run until `results/r2/ANALYSIS_LOCK_v2.json` exists. Training-fold metrics (inner validation, pretrain sanity) are allowed at any time.
7. **Leak guards everywhere.** Every new list builder calls `assert_no_leak` / `assert_only_test`, as in round 1.
8. Commit after each work package; run `make test` before each commit; keep `docs/STATE.md` current.

**Read order for orientation:** this file → `docs/STATE.md` → `PREREG.md` → `configs/{default,arms}.yaml` → `src/gla/det/yolo.py` → `src/gla/eval/analysis.py` → `src/gla/eval/lock.py`.

---

## 1. Facts from round 1 (do not re-derive; use them)

| Item | Value |
|---|---|
| Lesions | 45 annotations / 42 images / 24 patients; train lesions per fold 32/32/26 (positive images 29/29/26); test 13/13/19 |
| Folds | seed 198; test images 6,714/6,855/6,758; 1,000 random negatives, 400 hosts, 50 dummy val, 100 fingerprint hosts per fold |
| One dominant child | 10 of 45 lesions (patient p5453 per the critical review; **verify** in WP1). Must sit in fold-2 test; 31% of fold-0/1 training lesions |
| FROC-4 (pooled OOF) | A0 0.139 · A1 0.467 · A2 0.378 · A3 0.361 · A7 0.344; no contrast survived Holm |
| Crossover | A1 plateaus at 26/45 from 0.5 FP/img; A2 reaches 34/45 at 1 FP/img. A1 leads ≤ 0.1 FP/img, A2 leads ≥ 0.2 FP/img |
| Fold 2 | AP50 ≤ 0.030 in every arm |
| Synthetic k | 4n = 128/128/104 sites; A2/A3 paired at identical sites (`diff_order.json`) |
| Placement | ~98% KDE fallback (registration 0.33–0.39%) |
| Box rule | A3 label = largest changed component; A2 label = site polygon box (mismatch) |
| GT boxes | evaluation uses **polygon bboxes** from `lesions.parquet` (`store.test_lesions`); G0 found polygon-vs-YOLO IoU ≥ 0.9 for all 45. The report's "dataset YOLO boxes" wording is inaccurate; fix it in the report |
| Throughput (G1, L4) | 1,145 images × 1 epoch = 23.5 s → **49 img/s** at imgsz 1024, batch 16, cache ram, GPU ≈ 99%. Test prediction (6.7k images) 2.1 min |
| Cost | L4 = **2.73 units/h**; one round-1 detector run ≈ 19 min incl. predictions ≈ 0.85 units |
| Persistence | VM is ephemeral; laptop `mirror/` holds `cache/meta`, `cache/splits`, `artifacts/{sites,synth,lora,banks,…}`, `preds`, `runs/*/weights/last.pt`. `cache/img1024` and `native8` are **not** mirrored (rebuilt per VM) |
| Known code issues | keep-filter sign bug (`gen/empty.py`), BCa ties (`eval/stats.py`), silent CP hard-paste fallback (`gen/cp.py`), elastic shape-aug keys unused (`masks/placement.py`), `native8_scope` config ignored (`data/pipeline.py` converts all 20k to native8), `load_locked_inputs` hard-codes `_s0` |

---

## 2. Strategy and why

**Diagnosis.** Round 1 measured re-weighting, not appearance. The detector worked near its floor (A0 AP50 0.002), saw 1,000 of ~13,000 available negatives, and shrank 20–40 px lesions with `scale=0.5` (×0.5–1.5). Under those conditions, whatever shows positives more often wins, and A1 did. The synthesis question only becomes answerable once presentations stop being the bottleneck.

**What round 2 does**

| Idea (source) | Decision | Reason |
|---|---|---|
| Hard negatives from unused training-fold negatives (baseline brief #1) | **Do** | Direct mechanism on ≤ 0.1 FP/img; costs one inference pass with existing round-1 A1 weights |
| Gentler scale augmentation (brief #2) | **Do**: `scale` 0.5 → 0.3, `close_mosaic` 5 → 10 | Keeps P10 lesions above ~16 px. Ultralytics mosaic crops rather than shrinks, so mosaic stays on |
| In-domain pretraining on the other GRAZ labels, per fold (brief #3) | **Do**: 8-class (all labels except `bonelesion`), training-fold patients only, no lesion images | Uses ~13k unused labelled images; amortised across all S runs. Leak-proof by construction |
| Native tiling, foundation backbones, Grounding DINO, few-shot detectors, long-tail losses | **Skip** | Over budget, weak on medical data, or no effect with one class (`cls_pw` is a no-op for nc = 1) |
| 5 seeds × A1–A3 (seed brief) | **Partly**: 2 seeds for new arms, +1 seed for A1–A3 | 5 seeds of a floor-regime experiment would use ~50 units on the less interesting question |
| Add-on synthesis with a ×9 dose control (critical review C2, synthesis brief) | **Do (primary)** | Separates new appearance from dose |
| Mixed generators (NODE21) | **Do, 1 seed, priority 5** | Pools exist; only detector runs |
| Diffusion as harmoniser of copy-paste (SDEdit) | **Do, 1 seed, priority 6** | ~0.5 units of generation; tests "keep real structure, fix seams" |
| Procedural lesions | **Optional, priority 7** | Only if reserve is unused |
| Anatomy-aware placement, new LoRA, generator bake-off, A7, B12 judge | **Defer** | Cost, manual masks, or already shown uninformative |

**Honest precision.** With 2 seeds and a seed SD of 0.05–0.10 (seed brief), the SE of a paired difference is about 0.085–0.10, so the MDE at 80% power is about **23–27 pp**. A large regime effect (A0→A1 was +33 pp) is detectable. A synthesis effect under 10 pp is not. Round 2 is therefore framed as **estimation with intervals**, and no equivalence claims are made.

---

## 3. Compute budget

### 3.1 Cost model (put in `src/gla/det/cost.py`; recalibrate after each finished run)
```python
IMG_PER_S = 49.0      # G1 measurement; replace with the running median of finished runs (results.csv 'time' column)
PRED_MIN = 3.0        # test prediction (~6.8k images) + fp splits + model load
RATE = 2.73           # units per L4 hour (results/budget.csv)
def run_minutes(n_img: int, epochs: int, ips: float = IMG_PER_S, pred_min: float = PRED_MIN) -> float:
    return n_img * epochs / ips / 60.0 + pred_min
def units(minutes: float) -> float:
    return minutes / 60.0 * RATE
```

### 3.2 Line items (fold-0 sizes; fold 2 slightly smaller)

| Pri | Item | Runs | Images/epoch × epochs | Units |
|---|---|---|---|---|
| 0 | VM data restore (download, unzip, convert, verify); assume 2 VM sessions | – | – | 2.3 |
| 0 | Hard-negative mining: round-1 `A1_f{f}_s0` predicts ~12k unused negatives per fold | 3 | – | 0.65 |
| 0 | GRAZ8 pretrain per fold (~13.5k images, 6 epochs) | 3 | 13,500 × 6 | 4.0 |
| 0 | Inner runs, folds 0 and 1 (S5 config, 60 epochs, checkpoints every 10) | 2 | ~1,610 × 60 | 3.3 |
| 0 | Harmonisation pilot + pools; fp predictions of round-1 weights on the new CP-null split | – | – | 0.5 |
| 1 | S5, S9, S5CP, S5DF — seed 0 | 12 | 1,645–1,773 × 40 | 14.6 |
| 2 | Same, seed 1 + A1 (R regime) seed 1 | 15 | – | 17.1 |
| 3 | A2, A3 (R regime) seed 1 | 6 | 1,157 × 40 | 5.1 |
| 4 | S5COCO (S without pretraining) seed 0 | 3 | 1,645 × 40 | 3.5 |
| 5 | S5MX (mixed CP + DF) seed 0 | 3 | 1,773 × 40 | 3.7 |
| 6 | S5HC (harmonised CP) seed 0 | 3 | 1,773 × 40 | 3.7 |
| 7 | S5PR (procedural) seed 0, *only if reserve unused* | 3 | 1,773 × 40 | 3.7 |
| | **Subtotal pri 0–6** | 42 detector + 5 pretrain/inner | | **58.4** |
| | + 8% overhead (VM boot, sync, idle between polls) | | | **≈ 63** |
| | Reserve (never spent on new jobs) | | | 6–7 |

**Cut order if costs run high:** pri 7 → 6 → 5 → 4 → 3. Pri 1–2 are the study and are never cut voluntarily.

**Epoch fallback.** If the inner rule (§4.6) selects E = 60, S runs use **500 random + 500 hard negatives** instead of 1,000 + 500. That keeps image-epochs per run roughly constant (~66–69k) and the budget intact.

---

## 4. Experiment design (this section goes verbatim into `PREREG_v2.md`)

### 4.1 Regimes

| | R (round 1, unchanged) | S (strong, fixed a priori) |
|---|---|---|
| Init | `yolo11s.pt` (COCO) | `artifacts/pretrain/graz8_f{f}/weights/last.pt` (falls back to COCO by the rule in §4.6) |
| Negatives | 1,000 random (round-1 list) | round-1 random list **minus any image of a lesion-bearing patient**, topped back up to 1,000 from the mining pool (deterministic, `mkrng(.., "neg_topup")`) + **500 hard** (fold list, §5 WP3) |
| Epochs | 40 | 40 (or 60 by the inner rule, with negatives 500 + 500) |
| Hyp | round-1 `detector.hyp` | round-1 hyp with `scale: 0.3`, `close_mosaic: 10` |
| Box rule for synthetic labels | per round 1 (A3 changed-component, A2 polygon) | **polygon box for every synthetic source** (same rule as real labels: GT = polygon bbox) |
| Everything else | imgsz 1024, batch 16, AMP, `val=False`, `last.pt`, single class | identical |

Leave `mosaic: 1.0` as it is. Don't add augmentations.

### 4.2 Arms (n = real training-fold lesions; presentations per epoch)

| Arm | Regime | Real repeats | Synthetic | Presentations |
|---|---|---|---|---|
| A1 / A2 / A3 | R | as round 1 | as round 1 | 5n |
| **S5** | S | ×5 | – | 5n |
| **S9** | S | ×9 | – | 9n (dose control) |
| **S5CP** | S | ×5 | CP at the first 4n sites of `diff_order` | 9n |
| **S5DF** | S | ×5 | diffusion at the same 4n sites | 9n |
| S5COCO | S but COCO init | ×5 | – | 5n |
| S5MX | S | ×5 | CP at even-indexed, DF at odd-indexed sites of the same 4n | 9n |
| S5HC | S | ×5 | harmonised CP at the same 4n sites | 9n |
| S5PR | S | ×5 | procedural lesions at the same 4n sites | 9n |

### 4.3 Seeds
New arms S5, S9, S5CP and S5DF get seeds 0 and 1. A1, A2 and A3 get seed 1, added to the round-1 seed 0. S5COCO, S5MX, S5HC and S5PR get seed 0 only (descriptive). Seeds are matched across arms for convenience. The study is sized assuming no common-random-number benefit (correlation 0).

### 4.4 Hypotheses (two separately declared research questions, each two-sided at α = 0.05)
The two questions are logically independent, so neither gates the other. A failure of Q1 must not leave the synthesis question untested.
- **Q1 (regime), one test:** **H1:** FROC-4(S5) ≠ FROC-4(A1). Stronger regime vs round-1 oversampling, seed-averaged over 2 seeds each.
- **Q2 (synthesis), fixed sequence; stop at the first non-rejection:**
  - **H2:** FROC-4(S5DF) ≠ FROC-4(S9). Diffusion appearance vs matched-dose repetition.
  - **H3:** FROC-4(S5DF) ≠ FROC-4(S5CP). Generator vs paste at identical sites.
- The report states that family-wise error is controlled within each question, not across both. A Bonferroni view (α = 0.025 per question) is also reported.

**Secondary (estimates with CIs, no testing claims):** S5CP − S9; S9 − S5; S5 − S5COCO (pretraining); S5MX − S5CP and S5MX − S5DF; S5HC − S5CP; A3 − A2 and A3 − A1 seed-averaged (round-1 contrasts with 2 seeds).

**Stated expectations:** |H3| < 5 pp. H1 > 0.

### 4.5 Endpoints and analysis
- **Primary:** seed-averaged pooled out-of-fold FROC-4 (mean sensitivity at 0.01, 0.02, 0.05 and 0.1 FP/image). Hit rule as round 1 (IoU ≥ 0.3 or centre inside). Thresholds per fold and per model.
- **Interval:** fold-stratified patient-cluster BCa bootstrap, B = 2,000. The same patient weights apply to all arms and seeds, so pairing is preserved. Tie correction: half-weight. This interval is **conditional on the trained models**.
- **Seed-inflated interval (sensitivity):** SE_total² = SE_boot² + s²_seed,pooled. Here s²_seed,pooled is the within-arm variance of seed FROC-4 values, pooled over all 2-seed arms (df = number of 2-seed arms). Report both intervals.
- **Test:** paired patient-level permutation, 5,000 swaps. One swap vector per (fold, patient) is shared across seeds; seed s of X is paired with seed s of Y. Thresholds are recomputed inside every permutation.
- **Pre-specified sensitivity analyses:**
  - (a) Patient-weighted FROC-4 (each lesion patient's lesions sum to 1).
  - (b) Leave out the 10-lesion patient.
  - (c) Hit rule IoU ≥ 0.5 without the centre rule.
  - (d) **Unannotated views of lesion patients.** Predictions on test images of lesion-bearing patients that carry no `bonelesion` annotation are neither TP nor FP. They are dropped from the FP count, and those images are dropped from the image count.
    - Rationale: GRAZ annotates per image. The same lesion may be visible, but not annotated, in another projection or follow-up study of the same child. At ≤ 0.1 FP/image (about 7–68 FPs per fold), a handful of such "FPs" moves FROC-4.
- **Secondary:** full FROC to 1 FP/img; per-fold FROC-4 and AP50; standard VOC AP50 (duplicates count as FP) next to "lenient AP50"; image AUROC; seed SD per arm; realised same-seed correlation between arms.
- **Exploratory:** a 2-seed ensemble per arm (WBF over the two seeds' boxes, `ensemble-boxes`, MIT).
- **Fingerprint (secondary):**
  - Firing rate on empty inpaints, on a new CP-null control (Poisson pastes of normal bone, WP6), and on clean regions. Measured at each model's 0.02, 0.05 and 0.1 FP/img thresholds.
  - Compared **between arms** (paired by site, exact McNemar). The A3 and A7 empty-inpaint results stay labelled exploratory (round-1 DEVIATIONS #2).
- **Blinded visual audit (human, WP4):** rates per source with Wilson 95% intervals.

### 4.6 Pre-specified decision rules (computed automatically; outputs recorded, not deviations)
1. **Pretrain sanity.**
   - Check: fracture AP50 on a 300-image training-fold mini-val ≥ 0.30 for every fold.
   - If any fold fails, S uses COCO init in **all** folds, S5COCO is dropped, and the failure is logged in DEVIATIONS.
2. **Hard-negative check (human, non-blocking).**
   - A contact sheet of the 50 top-scoring mined images is synced to the laptop. Rohit can list suspected unannotated lesions in `docs/r2_hn_exclusions.txt`.
   - Exclusions are replaced by ranks 501+.
   - The deadline is the start of the inner runs. With no file by then, all 500 are kept.
3. **Epochs.**
   - F(e) = inner-val FROC-4 at checkpoint e, pooled over the fold-0 and fold-1 inner vals.
   - **E = 60** (with negatives 500 + 500) if mean(F50, F60) − mean(F30, F40) ≥ 0.07; else **E = 40**.
   - Checkpoints inside a 60-epoch run only approximate a 40-epoch run because of the LR schedule and `close_mosaic`. Accept this and record it.
4. **Harmonisation strength.**
   - Pilot grid at strengths {0.2, 0.35, 0.5} on 20 fold-0 training sites.
   - If Rohit rates the grid before pri 6 starts, pick the strength with the highest "plausible lesion" share among those whose "artefact" share is ≤ CP's. Otherwise use **0.35**.
5. **Budget.** Before each job: spent + est × 1.1 ≤ budget_units − 6, else skip with reason `BUDGET`. The laptop can also stop the queue at any time by writing `logs/STOP_QUEUE` on the VM.

### 4.7 Claims language (for the report)
"No detectable difference at this sample size" for non-rejections. Always give the interval. Never claim equivalence. Never claim realism without the audit numbers. Call the study "patient-grouped and pre-registered", not "leakage-free". Use novelty claims only as "to our knowledge, in a documented search".

---

## 5. Work packages

Each WP lists files, exact behaviour, acceptance criteria and cost. **Laptop** WPs use no compute units.

### WP0 — Inventory, environment and agent safety (laptop)
- **Do**
  1. Write `docs/R2_INVENTORY.md`: what exists under `mirror/`, with file counts and SHA-256 for `cache/meta/*`, `cache/splits/*`, `artifacts/sites/fold*/*`, `artifacts/synth/fold*/{cp,hardpaste,diff,empty,empty_fp}/index.parquet` + PNG counts, `diff_order.json`, `artifacts/lora/*`, `runs/*/weights/last.pt`, `preds/*`.
  2. Compare these against the manifests where they exist.
  3. Record the Ultralytics, diffusers, peft and torch versions from `env/requirements.lock.txt`. **Keep them pinned**: R-regime seed-1 runs must use the round-1 versions.
  4. `scripts/autopilot.sh`: wrap the loop in `flock -n logs/AGENT.lock`. Extend the usage-limit back-off pattern to `(usage limit|hit your .*limit|limit · resets)`.
  5. Add `results/r2/budget_ledger.csv` with the columns `time_utc, event, balance_units, source`. Read the balance the same way round 1 did for `results/budget.csv`.
- **Accept**
  - Every artefact needed by §4 is present on the mirror, or listed as "regenerate".
  - The R-regime train lists can be rebuilt bit-identically (WP3 test).

### WP1 — Round-1 exploratory re-analysis (laptop)
New module `src/gla/eval/explore_r1.py`, CLI `gla r1explore`. Write to `results/exploratory_r1/`, with a `README.md` stating **EXPLORATORY — post-lock, not pre-registered**.
- **Do**
  1. **Per-fold FROC-4** and FROC curves per arm (CSV, plus a 3-panel figure).
  2. **Per-patient hit table:** lesion_id, patient, fold, and per arm the max matched confidence plus a detected flag at each FP target.
  3. **Patient-weighted FROC-4** and **FROC-4 without the 10-lesion patient**, with BCa CIs.
  4. **IoU ≥ 0.5 (no centre rule) sensitivity**, and **VOC AP50** (duplicates = FP), for all arms.
  5. **Crossover table:** detected lesion counts per arm at each FP target out of 45.
  6. **10-lesion patient dossier.** For that patient, list each annotation's filestem, study id, projection, laterality, timehash and box centre normalised to image size. Group annotations that are probably the same lesion: same laterality, same projection type, centre within 0.05 in normalised coordinates across studies. Write a contact sheet `p<id>_sheet.png` from `artifacts/supp/real` crops for Rohit to confirm (human task H3).
  7. **CP fallback count:** the number of sites per fold where `cp/<site>.png` is byte-identical to `hardpaste/<site>.png`.
  8. **Between-arm fingerprint** on the existing fp predictions: firing at 0.02, 0.05 and 0.1 FP/img thresholds, paired McNemar between each pair of arms on empty inpaints.
  9. **Unannotated views of lesion patients.**
     - Per fold, count the test images of lesion-bearing patients and how many carry an annotation.
     - Per arm, at the 0.05 and 0.1 FP/img thresholds, count FPs on (i) unannotated images of lesion patients vs (ii) all other images, and recompute FROC-4 under sensitivity rule (d).
     - Write a contact sheet of the top-confidence FPs on lesion-patient images, next to that patient's annotated lesion, for Rohit to judge whether they are the same lesion (human task H3).
     - If this changes round-1 FROC-4 by ≥ 0.05 in any arm, say so prominently in the report: the round-1 low-FP numbers are then partly a ground-truth artefact.
- **Accept**
  - Numbers for all 5 arms.
  - The per-fold FROC-4 averages back to the locked pooled values. Pooling is weighted by lesions, so check the numerator/denominator identity.
  - Tests pass.

### WP2 — Analysis code for seeds, weights and exclusions (laptop)
Edit `src/gla/eval/analysis.py`, `stats.py` and `lock.py`.
1. `FoldTruth`: add `les_w0: np.ndarray` (default ones). `fold_detected` uses `w_pat[les_pat_idx] * les_w0`. Add `FoldTruth.patient_weighted()` (les_w0 = 1/n_lesions of that patient) and `FoldTruth.drop_patients(ids)`, which removes those images and lesions (and their predictions are dropped in `FoldArm.build`).
2. `PairedFold.arm_detected(..., les_w0=None)`: honour lesion weights.
3. New `primary_analysis_seeds(arm_preds: dict[str, dict[int, list[DataFrame]]], truths, ecfg, *, contrasts, sequence, seed=0, B=None, n_perm=None, hit_iou=None, centre_hit=None) -> dict`:
   - `FoldArm` per (arm, seed, fold); point estimate = mean over seeds of pooled FROC-4.
   - Bootstrap and jackknife weights shared across all arms and seeds; BCa per arm and per contrast.
   - Permutation as in Appendix B.2. Seeds are paired by index; if two arms have different seed counts, pair the first min(n) and log it.
   - Fixed-sequence logic: `sequence=[("S5","A1"),("S5DF","S9"),("S5DF","S5CP")]` → `p`, `reject`, `tested` columns.
   - Return `main`, `contrasts`, `seeds` (per-seed FROC-4 per arm), `curves`, `per_fold`, `seed_var_pooled` and `seed_inflated_ci`.
4. `_ap_voc_from_sorted(lesion, n_les)`: a duplicate hit on an already-detected lesion counts as FP.
5. `stats.bca`: `p = mean(boots < θ) + 0.5·mean(boots == θ)`. Round-1 numbers are **not** recomputed in the official tables. Note the change in DEVIATIONS: it affects new analyses only.
6. `ensemble_wbf(preds_list, iou_thr=0.55, skip_box_thr=0.001)` in `src/gla/eval/ensemble.py`. Normalise boxes by image W and H from `images.parquet` (1024 scale), and keep `max_det=30` after fusion.
7. `lock.py`:
   - `try_lock_v2(queue_file)` writes `results/r2/ANALYSIS_LOCK_v2.json` with SHA-256 of every `test.parquet` and `fp_*.parquet` of all runs listed in `configs/queue_r2.yaml` **plus** the round-1 `A1/A2/A3_f*_s0` files, which are re-verified against the v1 lock.
   - `load_locked_inputs_v2()` returns `{arm: {seed: [f0, f1, f2]}}`. Keep v1 functions unchanged.
8. `src/gla/eval/simulate.py`:
   - Make the world realistic: use the real lesion counts per patient (counts only, from `lesions.parquet`), including one 10-lesion patient in fold 2.
   - Add a seed-noise term: per (arm, seed), a shift `N(0, σ_seed)` on the logit of hit confidence, calibrated so that the FROC-4 seed SD ≈ 0.07.
   - Run Δ ∈ {0, 0.10, 0.20, 0.30} with 2 seeds. Report type-I error, power and coverage of both intervals → `reports/r2/stats_simulation_v2.md`. This number goes into PREREG_v2 as the expected MDE.
- **Accept**
  - Single-seed calls reproduce round-1 `main_table.csv` and `contrasts.csv` to 1e-9 when BCa ties are switched off by a flag.
  - The new tests in §6 pass.

### WP3 — Data, lists, regimes, arms and the queue (laptop code; runs on the VM)
1. **Faster data restore** (`data/pipeline.py`, `convert.py`):
   - Change the order to parse → splits → convert.
   - Convert `img1024` for all images. Convert `native8` only for `positives ∪ hosts ∪ fp_hosts` of all folds, plus 300 random training-fold negatives per fold for the CP-null sources. This honours `data.native8_scope`.
   - Log wall time to `results/r2/timing_restore.json`.
   - After `splits`, **assert** that `cache/splits/fold{f}.json` equals the mirror copy byte for byte (otherwise abort). Then upload `artifacts/{sites,synth,lora,banks}` from the mirror instead of regenerating, and verify SHA-256 against `docs/R2_INVENTORY.md`.
2. **Round-2 lists** (new `src/gla/data/r2lists.py`, CLI `gla r2lists --stage inner|final`). Outputs go to `cache/splits/r2/fold{f}_*.json` with manifests.
   - **Inner val** (folds 0 and 1 only):
     - Lesion patients: fold 0 draws from fold-1-test lesion patients; fold 1 draws from fold-0-test lesion patients.
     - Pick 4 patients with total lesions in [5, 8] and no patient with ≥ 4 lesions. Use `mkrng(global_seed, f, "inner")`, retrying until the constraint holds.
     - Negatives: 1,000 images from whole patients with no image in `positives ∪ negatives ∪ hosts ∪ val`.
     - Inner-train = S lists minus every image of an inner-val patient.
   - **Mining pool:** training-fold images with `n_lesion == 0`, `diagnosis_uncertain == 0`, not in `positives ∪ negatives ∪ hosts ∪ val`, not inner-val patients, not pretrain mini-val, **and not from any lesion-bearing patient**.
     - Why the last exclusion matters: an unannotated other view of an annotated lesion is exactly what a lesion detector scores highest. Without the exclusion, mining would preferentially pick real lesions as "hard negatives" and train the detector to suppress them.
     - Assert in a test that no hard-negative stem belongs to a patient in `lesions.parquet`.
     - Log how many lesion-patient images the round-1 random negatives contain. Do not change the round-1 list; R must stay a replication.
   - **Hard negatives** (`gla mine --fold f`):
     - Predict the mining pool with round-1 `runs/A1_f{f}_s0/weights/last.pt` (imgsz 1024, conf 0.001, max_det 30).
     - Score each image by its max box confidence and take the top 500. Save stems, scores, rank and the model SHA.
     - Write `hn_top50_f{f}.png`: crops of 3× the top box, rank-labelled.
     - Apply `docs/r2_hn_exclusions.txt` if present (rule 4.6-2).
   - **Pretrain list:**
     - Training-fold images minus positives, minus inner-val patients (both lesion and negative patients), minus a 300-image mini-val (whole patients, `mkrng(.., "pre_val")`).
     - Assert no test-fold patient, no positive image, and mini-val disjoint from train.
3. **GRAZ8 pretrain** (new `src/gla/det/pretrain.py`, CLI `gla pretrain --fold f`):
   - Labels come from `raw/fs/yolov5/labels/<stem>.txt`. Class names come from `meta.yaml`; drop `bonelesion`, remap the other 8 to 0..7 in `meta.yaml` order. A missing label file counts as an empty image.
   - Symlink images from `cache/img1024`. The label txt files are written as files, not symlinks.
   - Train with `YOLO('yolo11s.pt').train(data=…, imgsz=1024, epochs=6, batch=16, close_mosaic=1, val=True, plots=False, cache=False, workers=10, seed=0, hsv_h=0, hsv_s=0, hsv_v=0.3, fliplr=0.5)`. Use `cache=False` because 13.5k images in RAM is ~20 GB; PNG decoding keeps up.
   - Sanity: `model.val(data=…, split='val')` → `metrics.box.ap50[fracture_idx]` → `sanity.json`.
   - Output: `artifacts/pretrain/graz8_f{f}/weights/last.pt`.
   - When fine-tuning single-class from this checkpoint, check the log line `Transferred N/M items`. N must cover everything except the final cls convolutions; log N/M in the run manifest.
4. **Regimes and arms**
   - New `configs/regimes.yaml`:
     ```yaml
     R: {init: yolo11s.pt, negatives: [random], hyp: {}, box_rule: legacy, epochs: 40}
     S: {init: "pretrain:graz8", negatives: [random, hard], hyp: {scale: 0.3, close_mosaic: 10}, box_rule: polygon, epochs: 40}
     S_coco: {init: yolo11s.pt, negatives: [random, hard], hyp: {scale: 0.3, close_mosaic: 10}, box_rule: polygon, epochs: 40}
     ```
   - `configs/arms.yaml`: keep A0–A9 untouched (they implicitly use `regime: R`). Add:
     ```yaml
     S5:     {regime: S,      real_repeat: 5, synth: []}
     S9:     {regime: S,      real_repeat: 9, synth: []}
     S5CP:   {regime: S,      real_repeat: 5, synth: [{source: cp,   ratio: 4, sites: first}]}
     S5DF:   {regime: S,      real_repeat: 5, synth: [{source: diff, ratio: 4, sites: first}]}
     S5COCO: {regime: S_coco, real_repeat: 5, synth: []}
     S5MX:   {regime: S,      real_repeat: 5, synth: [{source: cp, ratio: 4, sites: first, take: even}, {source: diff, ratio: 4, sites: first, take: odd}]}
     S5HC:   {regime: S,      real_repeat: 5, synth: [{source: harm, ratio: 4, sites: first}]}
     S5PR:   {regime: S,      real_repeat: 5, synth: [{source: proc, ratio: 4, sites: first}]}
     ```
5. **`det/yolo.py` changes**
   - `build_arm`:
     - Resolve the regime and the negatives (`random` = round-1 list; `hard` = `fold{f}_hardneg.json`; if `artifacts/r2/inner/decision.json` says E = 60, take the first 500 of `random`).
     - Implement `take: even|odd` on the site list.
     - `box_rule: polygon` reads the site polygon box from `sites.parquet` (native) × the index `scale`.
     - Add sources `harm` and `proc`.
     - Accept `inner: true` to build inner-train lists into `work_dir/arms/{arm}_f{f}_inner`.
     - Write `arm_info.json` with counts, regime, negatives hash and box rule.
   - `train`:
     - Resolve `init` (`pretrain:graz8` → per-fold weights, or COCO by rule 4.6-1) and merge the regime hyp over `detector.hyp`.
     - Read `epochs` from the regime, or from `decision.json` for S.
     - Record init SHA, Transferred N/M and the hyp in the manifest.
   - `predict_split`: new splits `inner_val` (training-side, `assert_no_leak`), `mine_pool` and `fp_cpnull`. Add `predict_checkpoints(run_dir, split, ckpt_glob="epoch*.pt")`.
     - Check the epoch numbering by reading `torch.load(ckpt)['epoch']`. Ultralytics names files `epoch{self.epoch}.pt`, which may be 0-based.
6. **Queue** (`det/queue.py`, `configs/queue_r2.yaml`):
   - Add priority groups, the cost model, and the budget guard (`--budget-units`, `--rate`, with `logs/VM_START` written at VM start).
   - Before each job, check `STOP_QUEUE`. Skip reasons go into `queue_status.md`. After each job, write `logs/SYNC_READY_<run>`.
   - Runs predict `test`, `fp_empty`, `fp_clean` and `fp_cpnull`.
   - Order inside a priority group: by fold, then arm, so that a complete fold set exists early. Don't save `epoch*.pt` for outer runs (`save_period: -1`).
- **Accept**
  - `build_arm` for A1/A2/A3 under R reproduces the round-1 `train_list` SHA recorded in `mirror/runs/*_s0/manifest*.json` (test).
  - The S arms have the expected counts. Fold 0: S5 = 145 + 1,500 = 1,645; S9 = 261 + 1,500 = 1,761; S5CP = 145 + 128 + 1,500 = 1,773.
  - No overlap between hard negatives and hosts, val or inner val.

### WP4 — Blinded visual audit kit (crops made on the VM, rated on the laptop; human ≈ 60 min)
New `src/gla/report/audit.py`, CLI `gla audit-kit` (VM) and `gla audit-score` (laptop).
- **Crops**
  - 100 random accepted A3 sites (pooled over folds), 100 A2 sites at **different** sites (so no pair is shown), and 50 real lesions.
  - When available, add 40 harmonised and 40 procedural crops from the pilots.
  - Cut every crop from **1024-scale** images with the same rule (`lesion_crop`, margin 0.5) and resize to 256 px with INTER_CUBIC, so resolution cannot unblind.
- **Kit:** shuffle with a hidden key (`audit_key.csv`, not opened until scoring). Build a single local HTML page with keyboard shortcuts 1–4 for plausible lesion / artefact / nothing visible / off bone, which saves `audit_ratings.csv`.
- **Scoring:** rates per source with Wilson 95% CIs → `results/r2/audit.csv`, plus a figure.
- **Accept:** the key is never read before scoring. The ratings file has 1 row per crop.

### WP5 — Pre-registration v2 (laptop, before any GPU work)
- **Do**
  1. Write `PREREG_v2.md` from §4, filling in the numbers, the WP2 simulation result (expected MDE and CI widths), and the statement that the test folds were seen in round 1.
  2. Tag `prereg-v2a`.
  3. Add a §Rule outputs table: hard-negative list SHAs, exclusions applied, pretrain sanity, chosen E and negatives, harmonisation strength. The VM chain and the laptop fill it as values are produced. Commit; no re-tag needed.
  4. Remove the unused elastic keys from `configs/default.yaml`, or document them as unused (issue m5).
- **Accept:** the tag exists before the first `colab new` of round 2.

### WP6 — VM session: setup stages (≈ 11 units)
One chain script, `scripts/remote/r2_chain.sh`, launched detached and resumable through DONE markers:
1. Data restore with the faster pipeline, the splits equality assert, and artefact upload + verify.
2. Upload the round-1 `last.pt` for A0–A3 and A7 (s0) → `gla r2lists --stage inner` → `gla mine --fold 0,1,2` → sync the HN contact sheets to the laptop.
3. `gla pretrain --fold 0,1,2` and sanity.
4. **CPU side jobs while the GPU trains** (in parallel, `nice`):
   - `gla cpnull --fold 0,1,2`: for each fingerprint site, take the site polygon on the test host. Fill it by Poisson NORMAL_CLONE with the same-shaped patch cut from a bone location of a random training-fold negative image (same relative position, then `bone_mask` check). Save it with an index like `empty_fp`.
   - `gla audit-kit`.
   - A lesion-only memorisation recheck (issue M4): SSCD on masked crops (lesion pixels only, background set to the crop median) of the accepted A3 lesions vs the training real lesions. Report the max similarity distribution per fold.
5. Wait for HN exclusions until the pretrain finishes (rule 4.6-2) → `gla r2lists --stage final`.
6. Inner runs: `gla train --arm S5 --fold f --inner --epochs 60 --save-period 10` for f ∈ {0, 1} → `gla inner-eval` → `gla inner-decide` (rule 4.6-3), producing `decision.json`.
7. Predict `fp_cpnull` with the round-1 s0 weights of A0–A3 and A7 (~2 min).
8. `gla harm-pilot`: 20 fold-0 training sites × strengths {0.2, 0.35, 0.5} → a grid, synced for Rohit.
9. Hand over to WP7 (same VM, no gap).

### WP7 — VM session: the queue (≈ 47 units)
- **Launch:** `python -m gla.cli queue run --queue configs/queue_r2.yaml --budget-units <balance − 6 − setup spent> --rate 2.73`.
- **Order:** pri 1 → 2 → 3 → 4 → 5 → 6 (→ 7 only if `--allow-pri7`).
- **Before pri 6:** `gla harm --fold 0,1,2` generates harmonised CP at the 4n sites with the chosen strength (see Appendix B.3). The memorisation filter does not apply, because copying is intended. The gates still run, and pass rates are reported.
- **Before pri 7 (if run):** `gla proc --fold 0,1,2` (Appendix B.4).
- **Laptop agent duties, every ≤ 30 min:**
  1. Sync `preds/<run>/` and `runs/<run>/weights/last.pt` for each `SYNC_READY_*`.
  2. Update the budget ledger.
  3. Recompute the projection.
  4. Write `STOP_QUEUE` if the actual balance falls below 6 + the next job's estimate.
  5. Update `docs/STATE.md`.
- When the ETA of the last job is near, poll every 10 min. Stop the VM as soon as the final sync is verified; idle L4 time costs 0.05 units/min.
- **If the VM is recycled:** run `restore.sh`, which costs the second data restore already in the budget. The queue resumes from DONE markers and `last.pt`.

### WP8 — Lock, analysis, report (laptop)
1. `gla lock2` writes `results/r2/ANALYSIS_LOCK_v2.json`. It lists every run present and every missing run with its reason (BUDGET / FAILED).
2. `gla analyze2` runs WP2 on: the primary sequence; secondaries; sensitivity analyses (a)–(c); seeds table; per-fold; ensemble (exploratory); fingerprint across arms at 3 thresholds for empty, CP-null and clean; the audit table.
3. `gla report2` produces figures in `reports/r2/figs/`:
   - FROC curves with the legend outside the plot area, plus a per-fold panel.
   - A forest plot with both intervals.
   - A seed dot plot.
   - A fingerprint panel.
   - The funnel figure with the axis label fixed.
4. Write `reports/r2/round2_report.md` and update `reports/final_report.md` per §8.

### WP9 — Tests (laptop, alongside each WP; see §6)

---

## 6. Tests to add (`tests/`)
1. `test_gates_sign.py`: a synthetic bright disc on a darker background gives a **negative** contrast. The corrected keep flag (`keep = contrast > calib.contrast_hi`, "not lesion-like") selects dark or neutral fills and rejects bright discs.
2. `test_arm_assembly.py`:
   - R arms reproduce round-1 train-list SHAs (skip if the mirror is absent).
   - S arm counts per fold.
   - `take: even/odd` covers each of the 4n sites exactly once across CP and DF.
   - The polygon box rule gives the same box for CP and DF at the same site.
3. `test_r2lists_leak.py`:
   - Hard negatives, the mining pool, inner val and the pretrain list contain no test patient.
   - Hard negatives, the mining pool and the S-regime random negatives contain no image of any lesion-bearing patient. Top-up images are disjoint from the hard negatives.
   - Hard negatives ∩ (hosts ∪ val ∪ inner val) = ∅.
   - The pretrain list has no positive image and no inner-val patient.
   - Inner-val lesion constraints hold.
4. `test_seed_analysis.py`:
   - One seed reproduces the single-seed path exactly.
   - Two identical seeds give the same point estimate as one.
   - The permutation p is roughly uniform under a simulated null (200 sims, KS p > 0.01).
   - Fixed-sequence stops at the first non-rejection.
5. `test_weights_exclusion.py`: patient-weighted FROC with one lesion per patient equals unweighted. Dropping a patient removes its images, lesions and predictions.
6. `test_bca_ties.py`: half-weight for ties, checked against a hand-computed case.
7. `test_ap_voc.py`: a duplicate hit counts as FP under VOC and is ignored under lenient.
8. `test_budget_guard.py`: the queue skips a job when the projection exceeds the budget and honours `STOP_QUEUE`.
9. `test_harmonise_blend.py`: outside the feathered mask, output == input. If the denoised image equals the VAE round trip, output == input.
10. Regression tests for the round-1 production bugs: BCa NaN with a lesion-free replicate, empty-inpaint batch indexing, prediction skip logic.

---

## 7. Failure handling
| Event | Action |
|---|---|
| Splits are not byte-identical to the mirror | Abort the session; do not train. Investigate the library versions |
| Mirror artefact missing (e.g. a diffusion pool) | Do **not** regenerate diffusion (it costs ~3 units per fold). Drop S5DF/S5MX for that fold, log it, and report it as missing |
| Pretrain sanity fails | Rule 4.6-1 |
| A job crashes | The queue logs it and continues. Retry once at the end of its priority group if the budget allows |
| GPU throughput is > 20% below the model | Recalibrate `IMG_PER_S`. The guard then cuts low priorities automatically |
| VM recycled mid-run | Restore, then resume from `last.pt` (Ultralytics `resume=True`), as in round 1 |
| Claude usage limit | The VM queue continues on its own. The laptop catches up on syncs later. The budget guard runs on the VM |
| Unannotated lesions suspected in many hard negatives (> 5 of the top 50) | Exclude them and replace from rank 501+. Mention it in the report |

---

## 8. Report and wording changes (WP8)
1. **Title:** replace "a leakage-free study" with "a patient-grouped, pre-registered study".
2. **Novelty sentences:** use "To our knowledge…" with the search described.
   - Bone-lesion synthesis on radiographs exists in adults: Gupta et al., MIDL 2019, PMLR 102:225–235, a CycleGAN for classifier augmentation.
   - Cite Norris et al. (IJCARS 2026) only for cast suppression.
   - Cite NODE21 (doi 10.1109/TMI.2024.3382042) for generator mixing. Its copy-paste baseline pasted CT-derived nodules.
3. **MDE:** "about 20–25 pp from test sampling alone, more once training noise is included" (round 1). Round 2 uses the simulation value from WP2.
4. **C2ST:** "could not separate the arms at this sample size".
5. **Fingerprint:** "no large shortcut at the tested thresholds; smaller effects cannot be excluded".
6. **Crossover:** A1 leads up to 0.1 FP/img; A2 leads from 0.2 FP/img.
7. **Add to Results and Limitations:** the fold-2 failure, the 10-lesion child (with the WP1 dossier outcome), one seed in round 1, the GT box wording (polygon bbox), and that A7 supports no conclusion.
8. **Rename** pooled AP50 to "lenient AP50" and add VOC AP50.
9. **Round-2 framing:** an estimation study. Headline the S-regime gain (H1) if present, and give synthesis results as intervals.

---

## 9. Not doing this round (state in Limitations / Future work)
- Anatomy-aware placement (needs radius/ulna masks; 2–3 h of manual masks + segmentation training + new pools).
- A new LoRA or generator bake-off, and SD VAE replacement.
- Native-resolution tiling and imgsz 1280.
- A7 / empty-inpaint negatives, the B12 judge, and C2ST as evidence.
- An external donor bank (BTXRD: licence unclear, mostly large primary tumours).
- More than 2 seeds.

---

## Appendix A — Critical-review issue register → this plan
| ID | Handled by |
|---|---|
| C1 one seed | §4.3 (seed 1 for A1–A3; 2 seeds for new arms), WP2 seed analysis |
| C2 floor regime | S regime (§4.1), H1, S9 dose control |
| C3 one child | WP1 dossier, sensitivity analyses (a)/(b) |
| C4 unvalidated lesions | WP4 audit |
| M1/M2 placement, bone mask | §9 (deferred); harmonisation reuses the same sites |
| M3 gates | audit + keep-sign fix + test |
| M4 memorisation | WP6 lesion-only masked SSCD recheck |
| M5 box rule | polygon rule for all S synthetic sources |
| M6 generator | S5HC harmonisation |
| M7 MDE | WP2 simulation v2, §8 |
| M8 fingerprint | between-arm, multi-threshold, CP-null control |
| M9 A7 | dropped; report wording |
| m1 AP | VOC AP50 added |
| m2 hit rule | sensitivity (c) |
| m3 BCa ties | WP2 item 5 |
| m4 alpha | fixed sequence §4.4 |
| m5 elastic keys | WP5 item 4 |
| m6 CP fallback | WP1 item 7; log in future CP runs |
| m7 autopilot | WP0 |
| m8 tests | §6 |
| m9 wording | §8 |
| m10 figures | WP8 |

---

## Appendix B — Code skeletons (verify against the installed library versions)

### B.1 Seed-averaged FROC-4 under shared patient weights
```python
def froc4_seeds(fa_by_seed, truths, w, targets):
    """fa_by_seed: list over seeds of list over folds of FoldArm; w: list over folds of patient weights."""
    return float(np.mean([pooled_sens(fas, truths, w, targets).mean() for fas in fa_by_seed]))

# bootstrap: the same `w` (one draw per replicate) for every arm and every seed -> paired differences
bs[arm] = np.array([froc4_seeds(arms[arm], truths, w, targets) for w in boots])
```

### B.2 Paired permutation with seeds
```python
def permutation_test_seeds(pairs_by_seed, truths, targets, n_perm, seed, observed, les_w0=None):
    rng = np.random.default_rng(seed); null = np.empty(n_perm)
    for b in range(n_perm):
        sw = [rng.random(len(t.patients)) < 0.5 for t in truths]       # one swap per (fold, patient), shared by seeds
        d = []
        for pairs in pairs_by_seed:                                     # seed s of X paired with seed s of Y
            nx = np.zeros(len(targets)); ny = np.zeros(len(targets)); den = 0.0
            for pf, tr, s in zip(pairs, truths, sw):
                dx, t = pf.arm_detected(s, tr, targets, True, les_w0)
                dy, _ = pf.arm_detected(s, tr, targets, False, les_w0)
                nx += dx; ny += dy; den += t
            d.append((nx / den).mean() - (ny / den).mean())
        null[b] = np.mean(d)
    p = (1 + np.sum(np.abs(null) >= abs(observed) - 1e-12)) / (1 + n_perm)
    return float(p), null
```
Speed: precompute `PairedFold` once per (contrast, seed, fold). Run the primary sequence at n_perm = 5,000 and secondaries at 2,000. Use `joblib` over contrasts on the laptop.

### B.3 Harmonised copy-paste (SDEdit with a VAE-residual blend)
```python
# x_nat: CP composite (native uint8); poly: site polygon. Reuse gen/inpaint.prepare/finish geometry.
c, hc, m, im512, m512 = prepare(x_nat, poly, gcfg)                  # hc = CP crop, m512 = dilated polygon mask
den = pipe(prompt="", image=im512, mask_image=m512, strength=s, guidance_scale=1.0,
           num_inference_steps=25, generator=g).images[0]           # base SD-inpainting, no LoRA
with torch.no_grad():                                               # VAE round trip of the same input, no noise
    t = to_tensor(im512).to(dev, torch.float16) * 2 - 1
    rt = pipe.vae.decode(pipe.vae.encode(t).latent_dist.mode()).sample
delta = gray(den) - gray(rt)                                        # model change minus VAE blur (512 px)
delta = cv2.resize(delta, (c.side, c.side), interpolation=cv2.INTER_AREA)
a = feather(m, dil=gcfg.inference.mask_dilate_px_native, sigma=gcfg.inference.feather_sigma_px_native)
out_c = np.clip(hc.astype(np.float32) + a * delta, 0, 255).astype(np.uint8)   # untouched outside the mask
```
Label = site polygon box (S rule). Save to `artifacts/synth/fold{f}/harm/` with an `index.parquet` like `cp`. Verified in diffusers 0.43.0: `StableDiffusionInpaintPipeline` accepts `strength < 1` with the 9-channel inpainting UNet. It runs `int(25 × strength)` steps, so 8 steps at 0.35. Re-check in the pinned version.

### B.4 Procedural lesions (pri 7, optional; write your own code: the SyntheticTumors/DiffTumor code is CC BY-NC-ND)
- Measure on **training-fold** real lesions only (per fold, from `native8`): equivalent diameter, eccentricity, contrast lift `(median inside − median ring)`, and edge width (10–90% radial profile).
- At each site: draw an ellipse with axes from the polygon's principal axes, deformed by a smooth random field. Set the intensity lift = contrast × host ring IQR, with Gaussian edge blur = measured edge width. **Add** it to the host so trabecular texture shows through.
- Label = the box of the half-maximum region, then the polygon-box rule if it overlaps the polygon by ≥ 50%; otherwise reject the site.

### B.5 Cost check against reality
After the first finished S run, compute `ips = n_img * epochs / train_seconds` from `results.csv`. If `ips < 0.8 * IMG_PER_S`, rewrite the projection in `STATE.md` and let the guard trim the low priorities.

---

## Appendix C — Human tasks for Rohit (total ≈ 1.5 h, none blocks the GPU)
| ID | When | Task | Time |
|---|---|---|---|
| H1 | Within ~2 h of VM start | Look at `hn_top50_f{0,1,2}.png`; list suspected lesions in `docs/r2_hn_exclusions.txt` (stems) | 10 min |
| H2 | Any time before WP8 | Rate the blinded audit kit (WP4) | 60 min |
| H3 | Before WP5 | Confirm from the dossier whether the 10-lesion child's annotations are distinct lesions or repeat views. Look at the top FPs on unannotated views of lesion patients (WP1 item 9): same lesion or not? | 15 min |
| H4 | Before pri 6 starts (~T+18 h) | Rate the harmonisation pilot grid (optional; default strength 0.35) | 5 min |

## Definition of done
- `prereg-v2a` tagged before GPU work.
- Pri 1–2 complete (27 runs) and synced.
- `ANALYSIS_LOCK_v2` written.
- `results/r2/` contains the primary sequence, secondaries, sensitivity analyses, seeds table, fingerprint and audit.
- `reports/r2/round2_report.md` written and `reports/final_report.md` corrected per §8.
- Ledger shows ≥ 6 units left.
- All tests pass; `docs/STATE.md` says COMPLETE.
