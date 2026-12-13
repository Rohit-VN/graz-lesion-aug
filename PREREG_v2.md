# PREREG_v2.md — Pre-registration of round 2 (pre-specified follow-up). Frozen at git tag `prereg-v2a` before any round-2 GPU work.

**Title (working):** Few-shot generative augmentation for a 45-instance rare finding: a patient-grouped, pre-registered study on GRAZPEDWRI-DX bone lesions — round 2 (stronger detector regime, matched-dose synthesis, second seeds).
**Author:** Rohit Vinod Nair (BITS Pilani Dubai). **Plan:** `PLAN_ROUND2.md` (13 Dec 2026). **Round 1:** tag `final` (results/ANALYSIS_LOCK, PREREG.md / tag `prereg-v1`).
**Date frozen:** 2026-12-13 (UTC), by the laptop agent before the first round-2 `colab new`. **Git SHA:** the commit tagged `prereg-v2a`.

## 0. Status of this study — read first
- **The test folds were seen in round 1.** The same patient-grouped 3-fold split (seed 198) is reused, so every round-2 result is a *pre-specified follow-up*, not a fresh confirmation. Nothing in round 2 is chosen by looking at test-fold metrics: every choice is fixed below or made on training-fold data by a rule stated here (§4.6).
- Round-1 locked artefacts (`results/ANALYSIS_LOCK`, `results/*.csv`, `mirror/preds/*_s0/`) are never modified. Round-2 outputs go to `results/r2/`, `results/exploratory_r1/`, `mirror/preds/<new run>/`, `mirror/preds/r1cpnull/` and `reports/r2/`.
- Blind rule: no round-2 test metric before `results/r2/ANALYSIS_LOCK_v2.json` (enforced in code: `load_locked_inputs_v2` / `run_analyze2` raise without it; tested in `tests/test_lock_v2.py`). Training-fold metrics (inner validation, pretrain sanity) are allowed at any time.
- Budget: 70 Colab compute units at the start (user-reported, `results/r2/budget_ledger.csv`); reserve 6 units never spent on new jobs.
- The post-lock round-1 re-analysis (`results/exploratory_r1/`, WP1) was computed **before** this freeze and is labelled EXPLORATORY. It informed no element of the round-2 design below except the facts already listed in PLAN_ROUND2 §1 (the rule (d) sensitivity analysis was specified in the plan before WP1 ran).

---

## 4. Experiment design (verbatim from PLAN_ROUND2.md §4)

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

## 5. Filled numbers (computed before the freeze from the round-1 mirror; deterministic, re-derived on the VM)

### 5.1 Data and folds (from round 1)
45 `bonelesion` annotations / 42 images / 24 patients. Folds: seed 198; test images 6,714 / 6,855 / 6,758; test lesions 13 / 13 / 19 (8 lesion patients per fold); training positive images 29 / 29 / 26 with 32 / 32 / 26 lesions (n). The 10-lesion patient is **p5453** (fold-2 test; 10 of fold-0/1 training lesions = 31 %).

### 5.2 Round-2 lists (`gla r2lists --stage inner`; seeds `mkrng(20261209, fold, purpose)`)
| fold | inner val (lesion patients; negatives) | pretrain train / mini-val | S random negatives (lesion-patient images replaced) `list_sha` | mining pool `list_sha` |
|---|---|---|---|---|
| 0 | [2737, 3855, 5182, 5987] (6 lesions, 6 images) + 1,000 negatives (338 whole patients) | 12,268 / 302 | 1,000 (0 replaced) `410edac36c6f432f` | 10,520 `a89c1bfb4ebda908` |
| 1 | [1252, 2832, 4333, 5024] (5 lesions, 5 images) + 1,000 negatives (355 whole patients) | 12,137 / 302 | 1,000 (3 replaced) `ca39a962ead86589` | 10,384 `79a2072513e4932d` |
| 2 | – (no inner run) | 13,242 / 301 | 1,000 (2 replaced) `e59e681fa622034f` | 11,456 `63672a1293e4c1b3` |

Definitions fixed here: inner-val images = the annotated images of the 4 inner lesion patients + the negatives (unannotated views of those patients are not used); inner-val negatives = whole training patients, drawn in random order until ≥ 1,000 images, with no image in positives ∪ negatives ∪ hosts ∪ val and no lesion; the mini-val is drawn from whole patients without any lesion; the mining pool excludes inner-val patients, mini-val, round-1 negatives/hosts/val/positives, every image of a lesion-bearing patient and the top-up images (so top-up ∩ hard negatives = ∅). The round-1 random negatives contain 0 / 3 / 2 images of lesion-bearing patients (R keeps them unchanged; S replaces them).

### 5.3 Arm sizes per fold (images per epoch; hard negatives = 500)
| arm | fold 0 | fold 1 | fold 2 |
|---|---|---|---|
| A1 / A2 / A3 (R, round-1 lists, bit-identical: train-list SHAs reproduced by `tests/test_arm_assembly.py`) | 1,145 / 1,157 / 1,157 | 1,145 / 1,157 / 1,157 | 1,130 / 1,130 / 1,130 |
| S5, S5COCO | 1,645 | 1,645 | 1,630 |
| S9 | 1,761 | 1,761 | 1,734 |
| S5CP, S5DF, S5MX, S5HC, S5PR | 1,773 | 1,773 | 1,734 |
Synthetic sites: first 4n of `diff_order` = 128 / 128 / 104 (S5MX: 64 / 64 / 52 CP at even and DF at odd positions). If rule 4.6-3 selects E = 60, every S arm uses the first 500 of its random negatives (sizes − 500).

### 5.4 Expected precision (WP2 simulation v2, `reports/r2/stats_simulation_v2.md`)
World: real per-patient lesion counts per fold (incl. the 10-lesion patient in fold 2), 2 arms × 2 seeds, seed noise calibrated to a FROC-4 seed SD ≈ 0.07, B = 200 / 500 permutations, 150 simulated studies per Δ.

| true Δ | permutation p < 0.05 | robust rule (below) | BCa coverage | seed-inflated coverage | mean BCa width | mean seed-inflated width |
|---|---|---|---|---|---|---|
| 0.00 | 0.340 | 0.133 | 0.633 | 0.867 | 0.139 | 0.293 |
| 0.10 | 0.613 | 0.287 | 0.607 | 0.920 | 0.142 | 0.322 |
| 0.20 | 0.940 | 0.747 | 0.660 | 0.913 | 0.145 | 0.294 |
| 0.30 | 1.000 | 0.940 | 0.733 | 0.933 | 0.151 | 0.292 |

**Expected MDE (80 % power): ≈ 23 pp FROC-4** (robust rule), in line with PLAN_ROUND2 §2 (23–27 pp). Expected 95 % interval half-widths: ≈ ±0.07 (BCa, models fixed) and ≈ ±0.15 (seed-inflated).

### 5.5 Interpretation rule fixed before any round-2 result (consequence of 5.4)
The §4.5 permutation test and BCa interval are **conditional on the trained models**. The simulation shows that, for the recipe-level null ("the two training recipes are equally good"), the permutation test rejects in ≈ 34 % of null studies when training noise has SD 0.07. Therefore:
1. The tests are run exactly as in §4.4/§4.5 (fixed sequences, two families, α = 0.05; Bonferroni view at 0.025 also reported). A permutation rejection is reported as "the trained models differ on the test folds".
2. A **recipe-level claim** for H1, H2 or H3 additionally requires the seed-inflated 95 % interval to exclude 0 (`reject_robust`, evaluated with the same fixed-sequence stopping). The report headlines the robust decision and always gives both intervals.
3. Seed-inflated interval (definition fixed): SE_total² = SE_boot² + s²_seed,pooled·(1/n_X + 1/n_Y) for a contrast (s²_seed,pooled/n for an arm), s²_seed,pooled = within-arm variance of the per-seed FROC-4 pooled over all arms with ≥ 2 seeds (df = Σ(n_seeds − 1); 7 arms → 7 df when everything runs); normal 95 % quantile. (Robust-rule type-I in the simulation was 0.13 with only 2 df; with 7 df it is expected to be lower; this is stated as a limitation.)

### 5.6 Pre-specified implementation details (not visible in §4)
- **Polygon boxes** for every S synthetic source = site polygon bbox at the 1024 scale, read from `synth/fold*/cp/index.parquet` (written as sites.x0..y1 × scale by `gen/cp.py`), identical for CP/DF/harmonised/procedural at the same site.
- **Sites never synced in round 1** (`artifacts/sites`) are regenerated on the VM by `gla sites` (same seeds) and verified against the synced index boxes (`gla sites-verify`). If they do not match, CP-null and harmonisation use an ellipse inscribed in the index box as the site mask (logged as `poly_source`). The primary arms do not depend on this.
- **CP-null** (fingerprint control): at the 1024 scale, for each round-1 fingerprint site (`empty_fp` index; 100 / 98 / 99 sites), the same-shaped patch at the same relative position of one of 300 training-fold negatives (`mkrng(.., "cpnull_src")`, random order per site, ≤ 40 tries, polygon bone overlap ≥ 0.8) is Poisson-cloned (NORMAL_CLONE) into the test host.
- **Harmonised CP** (S5HC): Appendix B.3 applied to the stored 1024-scale CP composites (base SD inpainting, no LoRA, prompt "", guidance 1, 25 steps × strength), seed `derive_seed(20261209, fold, "harm|site")`; gates are computed and reported but **do not filter** (the site set stays identical to S5CP/S5DF); memorisation filter not applied.
- **Inner runs**: S5 inner-train lists, 60 epochs, `ckpt_e{10..60}.pt` copied after each 10th completed epoch (Ultralytics callback); F(e) pooled over the two inner vals with the §4.5 hit rule.
- **Hard negatives**: top 500 by max box confidence of round-1 `A1_f{f}_s0` (conf 0.001, max_det 30), ties broken by filestem; the ranking keeps ranks ≤ 600 for replacements (rule 4.6-2).
- **Budget guard**: `--budget-units` = balance at VM start − 6; spent = VM time since `logs/VM_START` × 2.73 units/h; a job starts only if spent + estimate × 1.1 ≤ budget. Failed jobs are retried once at the end of their priority group.
- **Fingerprint**: firing = any prediction with conf ≥ the arm's per-fold threshold at 0.02 / 0.05 / 0.1 FP/img overlapping the site box (IoU ≥ 0.1); between-arm comparisons paired by site (exact McNemar), per seed index.
- **Audit kit**: all 45 real lesions (the plan's 50 exceed the 45 that exist).
- **Scope**: S5PR (pri 7, procedural lesions) has no implementation at the freeze; it runs only if implemented later *and* the reserve is unused, with a DEVIATIONS entry before it runs. The unused elastic shape-augmentation keys in `configs/default.yaml` (`placement.shape_aug.elastic_*`) are documented there as unused (issue m5; kept so the config hash of round-1 manifests stays meaningful).

### 5.7 Cost projection at the freeze (`reports/r2/cost_projection.md`)
Balance 70.00 − reserve 6 − setup 10.75 = 53.25 units for the queue. Pri 1–2 (27 runs): 31.48 units (× 1.1 = 34.63) → fits; cumulative × 1.1 through pri 6 = 52.11.

## 6. Human tasks
| ID | Status at the freeze |
|---|---|
| H1 hard-negative contact sheets | produced on the VM (`artifacts/r2/mine/fold*/hn_top50_f*.png`); deadline = start of the inner runs; default keeps all 500 |
| H2 blinded audit | kit produced on the VM (`artifacts/r2/audit/`) |
| **H3 10-lesion child + unannotated views** | **pending human review.** Dossier `results/exploratory_r1/dossier_p5453.csv` + `results/exploratory_r1/p5453_sheet.png` (automatic grouping: 10 annotations in 10 groups — no two annotations share laterality, projection and a centre within 0.05); FP contact sheet `results/r2/r1_fp_lesion_patient_sheet.png` is produced on the VM (`gla r1fpsheet`; the laptop has no images). The pre-registered analyses do not depend on H3; sensitivity analyses (a), (b), (d) cover the cases. |
| H4 harmonisation grid | produced on the VM; default strength 0.35 |

## 7. Rule outputs (filled as values are produced; not deviations)
| rule | value | time / source |
|---|---|---|
| S random negatives `list_sha` f0/f1/f2 | `410edac36c6f432f` / `ca39a962ead86589` / `e59e681fa622034f` (laptop; VM must reproduce) | freeze |
| mining pool `list_sha` f0/f1/f2 | `a89c1bfb4ebda908` / `79a2072513e4932d` / `63672a1293e4c1b3` (laptop; VM must reproduce) | freeze |
| hard-negative list SHAs f0/f1/f2 (4.6-2) | pending | VM `cache/splits/r2/summary_final.json` |
| exclusions applied (4.6-2) | pending | `docs/r2_hn_exclusions.txt` (absent at the freeze) |
| pretrain sanity: fracture AP50 f0/f1/f2; init (4.6-1) | pending | `artifacts/pretrain/decision.json` |
| chosen E and negatives (4.6-3) | pending | `artifacts/r2/inner/decision.json` |
| harmonisation strength (4.6-4) | pending (default 0.35) | `artifacts/r2/harm_pilot/strength.json` |
| sites regeneration check | pending | `artifacts/sites/fold*/verify.json` |
