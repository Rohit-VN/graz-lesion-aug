# Few-shot diffusion inpainting vs oversampling and copy-paste for a 45-instance rare finding: a leakage-free study of bone lesions in GRAZPEDWRI-DX

*Rohit Vinod Nair, BITS Pilani Dubai. Fast-track automated study (36 h). DRAFT: methods were written before the analysis lock; results sections are filled from `reports/results_tables.md` (`gla report`) after `results/ANALYSIS_LOCK`.*

> Research data only. No clinical claims. Plausibility evidence is automated, no-clinician plausibility evidence. Stable Diffusion 1.5 is used under OpenRAIL-M (no medical-advice use).

## Abstract
<!-- AUTO: filled after lock (aim, data, arms, primary FROC-4 with BCa CIs, Holm decisions, controls, conclusion) -->

## 1. Background and gap
Every published per-class result for the rare GRAZPEDWRI-DX classes comes from random image-level splits that can place images of the same patient in both training and test sets. No study has generated synthetic examples of any rare GRAZ finding, or compared generative augmentation with simple oversampling or copy-paste under patient-grouped evaluation. The closest generative work (Norris et al., IJCARS 2026) synthesises casts for fracture detection, trains its generator on external data, and excludes the rare classes. We ask whether a few-shot generator, trained per fold on about 30 real bone-lesion crops, produces synthetic lesions that help a detector more than reusing the same real lesions (oversampling) or pasting them at the same sites (copy-paste).

## 2. Data
GRAZPEDWRI-DX (Nagy et al., Sci Data 2022): 20,327 paediatric wrist radiographs from 6,091 patients. Target class `bonelesion`: **45 annotations on 42 images from 24 patients** (gate G0). The evaluation ground truth is the dataset's YOLO boxes; polygons are used only for inpainting masks. 16-bit images were windowed per image (0.5–99.5 percentiles) to 8-bit grayscale PNG and resized to long side 1024 (G0: median lesion short side 37.5 px at 1024).

## 3. Splits (no test leakage)
Patient-grouped, lesion-stratified 3-fold cross-validation (seed 198, best balance of 200 candidate seeds). Test folds hold 13 / 13 / 19 lesion annotations from 8 / 8 / 8 lesion-bearing patients and 6,714 / 6,855 / 6,758 images. For fold *f*, nothing derived from test-fold patients touches generator training, checkpoint choice, placement statistics, thresholds, reference banks, detector training lists or hyperparameters; every builder calls `assert_no_leak`, and unit tests enforce it. Training lists per fold: all training positives (n = 32 / 32 / 26 lesions), 1,000 fixed training negatives shared by all arms, and a disjoint 400-image host pool for synthetic sites.

## 4. Arms
| Arm | Training lesion presentations |
|---|---|
| A0 real only | n |
| A1 each real positive image ×5 | 5n |
| A2 real + Poisson copy-paste (OpenCV seamlessClone) of real training lesions at 4n host sites | 5n |
| **A3 real + diffusion inpainting at the same 4n sites (primary)** | 5n |

A2 and A3 use identical sites and identical site counts k per fold, so the only difference is what is placed at each site. Site placement: ORB+RANSAC registration to the source anatomy was accepted for < 1% of sites, so all sites use the automatic kernel-density fallback over training-fold lesion positions (G0).

## 5. Generator
Stable Diffusion 1.5 inpainting with a rank-8 LoRA trained per fold on that fold's training lesions only (adapted RealFill-style trainer, diffusers). Configuration fixed at gate G2 on fold-0 training data only by a pre-registered rule over {400, 800} steps × guidance {4, 7}: **800 steps, guidance 7** (the only configuration whose contrast median fell inside the real interquartile range; quick C2ST AUC 0.73, memorisation reject 3%). Per fold: 300 sites × 3 candidates, then label-integrity gates (visible change, lesion-like contrast, change inside the box, on bone), then memorisation filtering (SSCD crop similarity; reject if ≥ τ = min(τ_A, τ_B), with τ from training-fold real-real similarities, 0.610 in fold 0). One random accepted candidate per site, composited back at 1024 (INTER_AREA). Gate G3 rules: < 4n accepted → 150 extra sites once, else matched k for A2 and A3; memorisation reject > 0.5 → retrain at 300 steps.

## 6. Detector
YOLO11s (Ultralytics, COCO-pretrained), single class, imgsz 1024, 40 epochs (gate G1: 15.9 min projected per run), `last.pt`, seed 0, identical hyperparameters across arms. Blind predictions on each test fold were written before any metric was computed; the analysis was locked (gate G5, `results/ANALYSIS_LOCK`, prediction file hashes recorded) before evaluation.

## 7. Endpoints and statistics (pre-registered, tag `prereg-v1`)
**Primary FROC-4:** mean pooled out-of-fold lesion sensitivity at {0.01, 0.02, 0.05, 0.1} false positives per image. A hit is IoU ≥ 0.3 or prediction centre inside the box; extra hits on a detected lesion are ignored; all other predictions are false positives. Thresholds are set per fold; detections are pooled over all 45 lesions. **Hypotheses** (Holm, family of three): H1 A3 > A1, H2 A3 > A2, H3 A3 > A0; stated prediction |A3 − A2| < 5 pp. **Inference:** fold-stratified patient-cluster bootstrap (B = 2,000, BCa with a 50-group jackknife) for CIs on arms and paired differences; paired patient-level permutation test (5,000 swaps, two-sided); Holm at α = 0.05. **Secondary:** full FROC curve, pooled AP50, image-level AUROC, per-fold AP50 (descriptive).
**Simulation check** (synthetic predictions, no study data; `reports/stats_simulation.md`): type-I error 0.060 at Δ = 0, power 0.975 at Δ = 20 pp, BCa coverage 0.945 / 0.940. The minimum detectable difference at 45 lesions is about 15–20 pp; non-significance is reported as "no detectable difference at this sample size".

## 8. Controls
- **Memorisation:** SSCD similarity of each synthetic lesion crop to every training-fold real crop; threshold never relaxed.
- **Label integrity:** gate pass funnel per fold (Figure 3).
- **Fingerprint test:** empty inpaints (no lesion prompt) at training-fold source sites on test-fold host images versus the same clean images; firing rate difference (fingerprint index) and exact McNemar at each fold's 0.05 FP/image operating point. A detector that learned generator artefacts rather than lesions would fire more on empty inpaints.
- **C2ST:** DINOv2 embeddings, grouped 5-fold logistic regression, synthetic (A3) and copy-paste (A2) crops versus real.
- **B12 embedding judge:** score s = mean top-3 cosine to real lesions − mean top-3 cosine to host crops (leave-one-patient-out for real); validated by AUC(real vs normal) and AUC(real vs artefacts: hard paste, Gaussian blobs, empty inpaints, inverted lesions). Only if valid is the share of A3 lesions above the real-lesion threshold reported as plausibility evidence.
- **Detector-as-judge** (post-lock diagnostic): A0 confidence on synthetic boxes versus real test lesions.

## 9. Results
<!-- AUTO: generation funnel table + Figure 3 (reports/figs/funnel.png) -->
<!-- AUTO: Table 2 main FROC-4 + Figure 1 (reports/figs/froc_curves.png) -->
<!-- AUTO: Table 3 contrasts + Figure 2 (reports/figs/forest_contrasts.png) -->
<!-- AUTO: controls: fingerprint (Figure 4), C2ST, judge, detector-as-judge -->

## 10. Discussion
<!-- Written after results/ANALYSIS_LOCK. Interpretation templates fixed BEFORE any test metric was seen
     (2026-12-09, pre-lock); the post-lock author picks the branch that matches the Holm-adjusted contrasts.
     Primary contrast: A3 (diffusion 4x) vs A2 (copy-paste, same sites, same k).
     Branch S (A3 > A2, Holm p < 0.05): synthetic lesion appearance adds information beyond context/placement;
       check fingerprint test (FI CI excluding 0 would suggest part of the gain is an inpainting artefact cue) and
       C2ST (AUC near 1 = distinguishable but still useful); state effect size with BCa CI, not just p.
     Branch N (no significant A3 vs A2, CI includes 0): pre-registered publishable null — at ~45 lesions a LoRA
       inpainting generator does not beat matched copy-paste; report the MDE (~15-20 pp) so the null is read as
       "no large effect", not "no effect"; note that A2 and A3 share sites, so placement is controlled.
     Branch W (A3 < A2 significantly): synthetic lesions harm; discuss fingerprint/shortcut learning and the
       memorisation/label-integrity funnel (accepted share, tau).
     Secondary: A3 vs A0 and A3 vs A1 (is any augmentation better than real-only / oversampling?), A2 vs A0.
     Always: per-fold AP50 heterogeneity (descriptive), judge validity (B12), detector-as-judge, budget/time.
     Phrase plausibility as "automated, no-clinician plausibility evidence"; no clinical claims. -->

## 11. Limitations
- Only 45 lesion annotations from 24 patients; per-fold test sets hold 13–19 lesions, so the study can detect only large effects (MDE ≈ 15–20 pp).
- Ground-truth label noise in the source annotations; no re-annotation.
- No clinician or human-reader validation; plausibility rests on automated C2ST and embedding-judge evidence only.
- 16→8-bit conversion and 1024 resizing may remove subtle texture.
- Fast-track training length (40 epochs, one seed); results may change with longer training or more seeds.
- Single dataset, single centre; no external validation.
- Placement used a kernel-density fallback because registration rarely succeeded.
- SD 1.5 under OpenRAIL-M: research-only synthetic data.

## 12. Future work
Further arms (A4–A9: lesion-erasure counterfactuals, paired empty-inpaint negatives, mixing ratios), multiple seeds, a reader study with paediatric radiologists, Fréchet radiomics distance, external datasets.

## Conclusions
<!-- Written after lock: 3-5 bullets starting with "- " (the slides read this section). Pre-lock placeholder:
- Primary contrast A3 vs A2 (FROC-4, Holm): [pending lock]
- A3 vs real-only A0 and oversampling A1: [pending lock]
- Generator controls (memorisation, label integrity, fingerprint, C2ST): [pending lock]
-->

## Reproducibility
All code, configs, manifests (git SHA, config hash, input-list hashes, seed, GPU, times) and gate decisions (`reports/gates/G0–G5.md`, `docs/ASSUMPTIONS.md`, `docs/DEVIATIONS.md`) are in the repository.
