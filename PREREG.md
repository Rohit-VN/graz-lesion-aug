# PREREG.md — Pre-registration (freeze at git tag `prereg-v1` before the first detector training run)

**Title (working):** Does few-shot diffusion inpainting beat oversampling and copy-paste for a 45-instance rare finding? A leakage-free study on GRAZPEDWRI-DX bone lesions.
**Author:** Rohit Vinod Nair (BITS Pilani Dubai).
**Date frozen:** ____ (fill at tag time) **Git SHA:** ____

---

## 1. Background and gap
All published per-class results for the GRAZPEDWRI-DX rare classes (bone lesion, bone anomaly, soft tissue) come from random image-level splits (patient leakage). No study has generated synthetic examples of any rare GRAZ finding, and none compares generative augmentation against oversampling or copy-paste under patient-grouped evaluation. The closest prior generative work on this dataset (Norris et al., IJCARS 2026, doi 10.1007/s11548-026-03595-2) synthesised casts for fracture detection with a generator trained on external data and excluded rare classes.

## 2. Data
- GRAZPEDWRI-DX (Nagy et al., Sci Data 2022, doi 10.1038/s41597-022-01328-z), figshare article 14825193; 20,327 images, 6,091 patients.
- Target: class `bonelesion` (paper Table 1: 45 polygon objects in 42 images).
- Ground truth for evaluation: dataset-provided YOLO boxes for `bonelesion`. Polygons are used only to build masks.
- No images or lesions are excluded except for technical failures (unreadable file), which are listed.
- Images converted from 16-bit to 8-bit with a per-image 0.5–99.5 percentile linear window; resized to long side S (S fixed at gate G0 before any training: ____).

## 3. Splits (filled at freeze)
- Patient-grouped, lesion-stratified 3-fold CV (sklearn StratifiedGroupKFold; seed chosen by a balance search over 1,000 seeds; chosen seed ____).
- Per fold: test lesion annotations ____ / ____ / ____; lesion-bearing patients ____ / ____ / ____; test images ____ / ____ / ____.
- Training lists per fold: all training-fold positive images; 2,000 fixed random training-fold negatives (identical across arms); host pool of 1,500 other training-fold negatives (for synthetic sites only).
- Everything used to build synthetic data, thresholds, banks or hyperparameters comes from training-fold patients only.

## 4. Arms (per fold; n = number of training-fold lesion annotations)
| Arm | Description | Lesion presentations |
|---|---|---|
| A0 | Real only | n |
| A1 | Oversampling: each real positive image ×5 | 5n |
| A2 | Real ×1 + Poisson copy-paste of real training lesions at 4n sites | 5n |
| A3 | Real ×1 + diffusion inpainting (LoRA SD 1.5) at the same 4n sites | 5n |
| A4 | Real ×1 + CP at sites 1…2n + diffusion at sites 2n+1…4n | 5n |
| A5 | Real ×1 + diffusion at n sites (1×) | 2n |
| A6 | Real ×1 + diffusion at 10n sites (10×) | 11n |
| A7 | A3 + paired empty-inpaint images at the same 4n sites as negatives | 5n |
| A8 | Real ×1 + diffusion at 4n sites accepted by the embedding judge (only if the judge passes gate G4) | 5n |
| A9 (exploratory) | Oversampling ×5 + CP at 4n sites | 9n |

Detector for all arms: Ultralytics YOLO11s (COCO-pretrained), single class, imgsz S, fixed epochs E (fixed at gate G1 from timing only: ____), no validation-based model selection (`last.pt`), seed 0, identical hyperparameters.

Generator: SD 1.5 inpainting (`stable-diffusion-v1-5/stable-diffusion-inpainting`) + LoRA r=8, trained per fold on training-fold lesions only. Generator settings (steps, guidance, strength, prompt σ) fixed at gate G2 using training-fold-only pilot signals (pass rate, memorisation, diversity): ____.

## 5. Hypotheses
**Primary (Holm-corrected, family of 3):**
- H1: FROC-4(A3) > FROC-4(A1)
- H2: FROC-4(A3) > FROC-4(A2)
- H3: FROC-4(A3) > FROC-4(A0)

**Secondary (no multiplicity correction; reported with CIs):**
- H4 (dose): C_U = FROC-4(A3) − [FROC-4(A5) + FROC-4(A6)]/2 > 0 (interior optimum over synthetic:real ratio).
- H5 (fingerprint): firing rate on empty-inpaint regions exceeds that on the same clean regions for A3; the difference (FI) is smaller for A7 than for A3, and FROC-4(A7) ≥ FROC-4(A3) − 5 pp.
- H6 (mixing): FROC-4(A4) ≥ max(FROC-4(A2), FROC-4(A3)).
- H7 (judge): if the judge passes G4, FROC-4(A8) > FROC-4(A3).

**Stated prediction:** |FROC-4(A3) − FROC-4(A2)| < 5 pp.

## 6. Endpoints
- **Primary: FROC-4** = mean pooled out-of-fold lesion-level sensitivity at FP/image ∈ {0.01, 0.02, 0.05, 0.1}.
  - Hit: prediction IoU ≥ 0.3 with a GT box, or prediction centre inside the GT box. Extra hits on an already-detected lesion are ignored; all other predictions are false positives.
  - Each lesion annotation counts as one lesion (AP and lateral views of the same physical lesion count separately); the resulting within-patient correlation is handled by resampling patients, not lesions.
  - Operating thresholds are chosen per fold (each fold's model) at the largest confidence threshold with FP/image ≤ target in that fold's test set; detections are pooled across folds over all 45 lesions.
- **Secondary:** full FROC curve (FP/image 0.005–1.0); pooled AP50 (all OOF predictions; all-point interpolation); image-level AUROC (max confidence per image); per-fold AP50 (descriptive only); sensitivity at 0.05 FP/image by lesion-size tertile and projection (descriptive).

## 7. Statistical analysis
- 95% CIs: fold-stratified patient-cluster bootstrap (B = 10,000; patients resampled with replacement within fold; thresholds recomputed per replicate); BCa intervals with acceleration from a grouped jackknife (50 patient groups); percentile intervals also reported. Paired differences computed on the same replicates.
- p-values: paired patient-level permutation test (≥ 20,000 random swaps of arm labels per patient), two-sided; Holm correction over H1–H3 at α = 0.05.
- **Minimum detectable effect:** with ~45 pooled lesions, the 95% CI half-width at sensitivity ≈ 0.6 is ≈ ±14 pp; paired differences smaller than ~15–20 pp are unlikely to reach significance. Non-significant results will be reported as "no detectable difference at this sample size", not as evidence of equivalence. A simulation on the real fold structure (reports/stats_simulation.md) will document power before the analysis lock.
- **Blinding:** no test-fold metric is computed until the analysis lock (`results/ANALYSIS_LOCK`). Test-fold predictions may be written earlier.
- **Seeds:** primary analysis uses seed 0 for all arms; extra seeds (if any) reported as sensitivity analysis.

## 8. Controls and auxiliary analyses (reported regardless of outcome)
- Memorisation: lesion-crop copy detection with SSCD (primary) against training-fold real lesions; rejection if similarity ≥ min(τ_A, τ_B) (τ_A = 5th percentile of real-vs-augmented-self similarity; τ_B = 99th percentile of cross-patient real–real nearest-neighbour similarity). Rejection rates and the most similar pairs reported.
- Label integrity gates (change ratio, contrast within the real-lesion range, box recomputed from the difference map, bone overlap) with a full funnel table.
- Fingerprint: empty inpaints (base model, no lesion) on test-fold hosts vs the same clean regions.
- Plausibility without clinicians: FRD v1 on masked crops with real-vs-real floors; patient-grouped classifier two-sample test; equal-count forced-choice Turing test (40 real + 40 synthetic; self + peers; exact binomial CI; Fleiss κ); lesion-present label check; train-on-synthetic-test-on-real proxy.
- B12 embedding judge validation (AUC vs normal and vs artefact crops; κ vs blinded self-rating).

## 9. Stopping and deviation rules
- If the generator fails gate G2/G3 (no configuration with memorisation reject ≤ 0.3 and pass rate ≥ 0.3 after the listed remedies), the diffusion arms are abandoned and the study reports the baseline comparison plus a lesion-erasure counterfactual analysis (Fallback F1).
- If compute runs out, the analysis lock includes the minimum viable set A0–A3; missing arms are reported as not run.
- Any deviation after `prereg-v1` is logged in `docs/DEVIATIONS.md` with date and whether any test result had been seen.

## 10. Interpretation and claims
- Outputs are synthetic research training data; no clinical claim is made. Plausibility evidence is "no-clinician plausibility evidence".
- A non-significant H2 with a point estimate near zero supports "few-shot diffusion offers no detectable advantage over Poisson copy-paste at n ≈ 30", which is the expected and publishable outcome.
