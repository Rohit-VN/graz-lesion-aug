# Few-shot diffusion inpainting vs oversampling and copy-paste for a 45-instance rare finding: a leakage-free study of bone lesions in GRAZPEDWRI-DX

*Rohit Vinod Nair, BITS Pilani Dubai. Fast-track automated study (36 h). Methods were written before the analysis lock; results were generated after `results/ANALYSIS_LOCK`.*

> Research data only. No clinical claims. Plausibility evidence is automated, no-clinician plausibility evidence. Stable Diffusion 1.5 is used under OpenRAIL-M (no medical-advice use).

## Abstract
**Aim.** Test whether a few-shot diffusion inpainting generator improves detection of a rare finding (bone lesions in paediatric wrist radiographs) more than reusing the same real lesions by oversampling or Poisson copy-paste. **Data.** GRAZPEDWRI-DX, 45 bone-lesion annotations from 24 patients among 20,327 images; patient-grouped 3-fold cross-validation with pooled out-of-fold evaluation (13 / 13 / 19 test lesions, about 6,800 test images per fold). **Methods.** Per fold, a rank-8 LoRA on Stable Diffusion 1.5 inpainting was trained on about 30 training-fold lesion crops; synthetic lesions passed label-integrity gates and an SSCD memorisation filter. YOLO11s detectors were trained on real data only (A0), real ×5 oversampling (A1), real + copy-paste at 4n sites (A2), and real + diffusion inpainting at the same 4n sites (A3, primary). A secondary arm, A7, adds paired empty-inpaint negatives to A3. The primary endpoint, FROC-4, is mean lesion sensitivity at 0.01–0.1 false positives per image. We used patient-cluster BCa bootstrap CIs, paired permutation tests and Holm correction (pre-registered, analysis locked before evaluation). **Results.** FROC-4 was 0.139 [95% CI 0.072, 0.272] for A0, 0.467 [0.337, 0.634] for A1, 0.378 [0.154, 0.576] for A2 and 0.361 [0.205, 0.526] for A3. No pre-registered contrast was significant after Holm correction. A3 − A2 = −0.017 [−0.150, +0.111], p_Holm = 0.82. A3 − A1 = −0.106 [−0.238, +0.049], p_Holm = 0.22. A3 − A0 = +0.222 [+0.083, +0.383], unadjusted p = 0.038, p_Holm = 0.11. The detector trained with diffusion lesions fired slightly more often on empty inpaints than on the same clean regions (fingerprint index +0.013, 4 vs 0 discordant sites of 297, McNemar p = 0.125). C2ST AUC versus real crops was 0.69 for diffusion and 0.72 for copy-paste. The embedding judge did not reach its pre-registered validity threshold. **Conclusion.** With 45 lesions, few-shot diffusion inpainting did not detectably outperform matched copy-paste or simple oversampling. This is the pre-registered null; the minimum detectable effect is about 15–20 pp. Every augmentation arm had a numerically higher FROC-4 than real-only training, and the largest gain came from oversampling.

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
| A7 (optional, secondary) A3 + empty inpaints at the same 4n sites as unlabelled hard negatives | 5n (+ 4n negatives) |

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
- **Fingerprint test:** empty inpaints (base model, empty prompt) at 100 sites per fold on test-fold host images (placements from training-fold lesions; 297 usable sites in total) versus the same clean images; firing rate difference (fingerprint index) and exact McNemar at each fold's 0.05 FP/image operating point. A detector that learned generator artefacts rather than lesions would fire more on empty inpaints. The pre-registered implementation applied a contrast filter to these sites. Because of a sign error, that filter kept only lesion-like fills (1/297 sites), so the analysis uses all sites; the deviation was logged after the lock (`docs/DEVIATIONS.md` #2) and both results are reported.
- **C2ST:** DINOv2 embeddings, grouped 5-fold logistic regression, synthetic (A3) and copy-paste (A2) crops versus real.
- **B12 embedding judge:** score s = mean top-3 cosine to real lesions − mean top-3 cosine to host crops (leave-one-patient-out for real); validated by AUC(real vs normal) and AUC(real vs artefacts: hard paste, Gaussian blobs, empty inpaints, inverted lesions). Only if valid is the share of A3 lesions above the real-lesion threshold reported as plausibility evidence.
- **Detector-as-judge** (post-lock diagnostic): A0 confidence on synthetic boxes versus real test lesions.

## 9. Results
### Generation funnel (A3 pools, per fold)

| stage | fold 0 | fold 1 | fold 2 |
|---|---|---|---|
| candidates | 900 | 900 | 900 |
| visible change | 900 | 899 | 899 |
| contrast | 597 | 433 | 401 |
| inside box | 851 | 864 | 818 |
| on bone | 854 | 861 | 853 |
| all label gates | 557 | 405 | 361 |
| accepted (gates + not memorised) | 548 | 396 | 349 |
| memorisation reject rate | 0.030 | 0.017 | 0.032 |
| sites with ≥1 accepted | 225 | 181 | 170 |
| needed (4n) | 128 | 128 | 104 |
| k used (A2 = A3) | 128 | 128 | 104 |

G3 events: none (all folds ≥ 4n, memorisation ≤ 0.5).

![Figure 3. Generation funnel per fold (label-integrity gates, memorisation filter, accepted sites).](figs/funnel.png)

### Primary endpoint: pooled out-of-fold FROC-4

| arm | FROC-4 | 95% CI (BCa) | sens@0.01 FP/img | sens@0.02 FP/img | sens@0.05 FP/img | sens@0.1 FP/img | ap50_pooled | img_auroc_pooled |
|---|---|---|---|---|---|---|---|---|
| A0 real-only | 0.139 | [0.072, 0.272] | 0.067 | 0.111 | 0.156 | 0.222 | 0.002 | 0.691 |
| A1 oversample ×5 | 0.467 | [0.337, 0.634] | 0.378 | 0.467 | 0.489 | 0.533 | 0.085 | 0.764 |
| A2 copy-paste | 0.378 | [0.154, 0.576] | 0.267 | 0.356 | 0.422 | 0.467 | 0.117 | 0.865 |
| A3 diffusion 4× | 0.361 | [0.205, 0.526] | 0.289 | 0.289 | 0.422 | 0.444 | 0.064 | 0.778 |
| A7 diffusion 4× + empty-inpaint neg. | 0.344 | [0.169, 0.529] | 0.244 | 0.356 | 0.356 | 0.422 | 0.037 | 0.800 |

![Figure 1. Pooled out-of-fold FROC curves per arm; shaded band = primary FROC-4 operating range.](figs/froc_curves.png)

### Pre-registered contrasts (paired patient permutation, Holm)

| contrast | Δ FROC-4 | 95% CI (BCa) | p (permutation) | p (Holm) | reject at 0.05 |
|---|---|---|---|---|---|
| A3 − A1 | -0.106 | [-0.238, +0.049] | 0.108 | 0.215 | no |
| A3 − A2 | -0.017 | [-0.150, +0.111] | 0.824 | 0.824 | no |
| A3 − A0 | 0.222 | [+0.083, +0.383] | 0.038 | 0.114 | no |

![Figure 2. Paired differences in FROC-4 with 95% BCa cluster-bootstrap CIs.](figs/forest_contrasts.png)

### Per-fold AP50 (descriptive)

| arm | ap50_f0 | ap50_f1 | ap50_f2 |
|---|---|---|---|
| A0 real-only | 0.012 | 0.004 | 0.002 |
| A1 oversample ×5 | 0.215 | 0.125 | 0.030 |
| A2 copy-paste | 0.260 | 0.219 | 0.010 |
| A3 diffusion 4× | 0.200 | 0.138 | 0.011 |
| A7 diffusion 4× + empty-inpaint neg. | 0.066 | 0.102 | 0.025 |

### Fingerprint test (empty inpaint vs clean region, 0.05 FP/img operating point)

Primary subset = `all` fingerprint sites; `keep_prespecified` = the pre-lock keep flag, which selected lesion-like fills because of a sign error (docs/DEVIATIONS.md #2) — transparency only.

| arm | subset | n_sites | rate_empty | rate_clean | fi | fi_lo | fi_hi | discordant_empty_only | discordant_clean_only | p_mcnemar |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | all | 297 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 1.000 |
| A0 | keep_prespecified | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 1.000 |
| A1 | all | 297 | 0.003 | 0.000 | 0.003 | 0.000 | 0.010 | 1 | 0 | 1.000 |
| A1 | keep_prespecified | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 1.000 |
| A2 | all | 297 | 0.007 | 0.000 | 0.007 | 0.000 | 0.017 | 2 | 0 | 0.500 |
| A2 | keep_prespecified | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 1.000 |
| A3 | all | 297 | 0.013 | 0.000 | 0.013 | 0.003 | 0.027 | 4 | 0 | 0.125 |
| A3 | keep_prespecified | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 1.000 |
| A7 | all | 297 | 0.020 | 0.000 | 0.020 | 0.007 | 0.037 | 6 | 0 | 0.031 |
| A7 | keep_prespecified | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 1.000 |

![Figure 4. Firing rate on empty inpaints vs the same clean regions (fingerprint test).](figs/fingerprint.png)

### B12 embedding judge and C2ST (automated, no-clinician plausibility evidence)

| fold | auc_L_vs_N | auc_L_vs_A | c2st_D_vs_L | c2st_C_vs_L | c2st_empty_vs_N | share_ge_tau_D | share_ge_tau_C | share_ge_tau_N |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.656 [0.570, 0.782] | 0.632 [0.493, 0.763] | 0.666 | 0.673 | 0.690 | 0.751 | 0.777 | 0.670 |
| 1 | 0.761 [0.648, 0.834] | 0.703 [0.528, 0.822] | 0.862 | 0.790 | 0.839 | 0.635 | 0.673 | 0.407 |
| 2 | 0.573 [0.465, 0.704] | 0.552 [0.376, 0.708] | 0.527 | 0.712 | 0.757 | 0.859 | 0.900 | 0.743 |
| mean (judge NOT valid) | 0.663 | 0.629 | 0.685 | 0.725 | 0.762 | 0.748 | 0.783 | – |

### Detector-as-judge (post-lock diagnostic, A0)

| fold | n_real | n_synth | median_conf_real | median_conf_synth | mean_conf_real | mean_conf_synth | auc_real_vs_synth |
|---|---|---|---|---|---|---|---|
| 0 | 13 | 225 | 0.002 | 0.000 | 0.002 | 0.001 | 0.663 |
| 1 | 13 | 181 | 0.000 | 0.001 | 0.013 | 0.016 | 0.481 |
| 2 | 19 | 170 | 0.000 | 0.000 | 0.001 | 0.002 | 0.512 |

## 10. Discussion
**Primary question (branch N of the pre-registered templates).** Diffusion inpainting did not detectably beat copy-paste at the same sites (A3 − A2 = −1.7 pp, 95% CI −15.0 to +11.1 pp). The point estimate lies within the stated prediction |A3 − A2| < 5 pp, but the interval is wide. At 45 lesions the minimum detectable difference is about 15–20 pp, so the result means "no large effect", not "no effect". A2 and A3 share sites and site counts in every fold. Placement and dose are therefore controlled, and the comparison isolates what is drawn at each site. In this setting, the extra appearance variation from a LoRA generator added no measurable detection value over pasting the real lesions themselves.

**Augmentation versus real-only and oversampling.** The real-only detector was weak (FROC-4 0.139; per-fold AP50 ≤ 0.012), because 26–32 positive training lesions are very few against 1,000 negatives. Every arm that showed the detector more lesion presentations reached FROC-4 0.34–0.47. The A3 − A0 gain (+22 pp) has a bootstrap CI that excludes zero, but it does not survive Holm correction (p_Holm = 0.11), so it is not a confirmed effect. Plain ×5 oversampling had the highest FROC-4 (0.467), and A3 was 10.6 pp below it (not significant). The most economical reading is that the gain comes mainly from re-weighting the rare class: a larger share of positives per epoch, not new lesion appearance. The secondary endpoints are not fully consistent with this ranking. Copy-paste had the highest pooled AP50 (0.117) and image-level AUROC (0.865), while oversampling led at the strict low-FP operating points that define FROC-4. All arms were weak in fold 2 (AP50 ≤ 0.030), so between-fold heterogeneity is large relative to between-arm differences.

**Controls.** Memorisation rejection was low (1.7–3.2% of candidates), and enough sites passed in every fold (no G3 events). The fingerprint test showed small firing excesses on empty inpaints for every augmented arm: A1 +0.3%, A2 +0.7%, A3 +1.3% and A7 +2.0%, with no clean-region firing at the 0.05 FP/image threshold. The A3 interval excludes zero (cluster-bootstrap CI 0.003–0.027), but the exact McNemar test does not reject (4 vs 0 discordant sites, p = 0.125). A7 was meant to remove such a cue with paired empty-inpaint negatives. Instead it showed the largest index (6 vs 0, unadjusted p = 0.031) and no FROC-4 gain over A3 (0.344). One possible reason: A7's negatives were not contrast-filtered, so some lesion-like empty fills were labelled as background. In absolute terms all firing rates are ≤ 2%, so any artefact shortcut is small. C2ST separated real from synthetic crops only moderately: AUC 0.69 for diffusion and 0.72 for copy-paste, which is far from the 0.95 exclusion threshold. By this measure the diffusion lesions were no easier to tell from real ones than pasted real lesions. The B12 embedding judge failed its pre-registered validity rule (mean AUC 0.66 for real vs normal and 0.63 for real vs artefacts). Its plausibility shares are therefore descriptive only and are not used as evidence. The detector-as-judge diagnostic was uninformative, because the real-only detector gave near-zero confidence to both real test lesions and synthetic lesions. All plausibility statements are automated, no-clinician plausibility evidence.

**Budget and time.** The whole pipeline ran unattended. The analysis locked at T0 + 10.8 h, with all 12 core runs and the optional A7 complete. Total Colab spend was about 29 compute units on one L4 VM at a time.

## 11. Limitations
- Only 45 lesion annotations from 24 patients; per-fold test sets hold 13–19 lesions, so the study can detect only large effects (MDE ≈ 15–20 pp).
- Ground-truth label noise in the source annotations; no re-annotation.
- No clinician or human-reader validation; plausibility rests on automated C2ST and embedding-judge evidence only.
- 16→8-bit conversion and 1024 resizing may remove subtle texture.
- Fast-track training length (40 epochs, one seed); results may change with longer training or more seeds.
- Single dataset, single centre; no external validation.
- Placement used a kernel-density fallback because registration rarely succeeded.
- The pre-registered fingerprint contrast filter was implemented with the wrong sign. The fingerprint test therefore uses all empty-inpaint sites (post-lock deviation; the n = 1 pre-specified-subset result is also reported). A7's empty negatives were not contrast-filtered.
- The embedding judge did not validate, so no automated plausibility share is claimed.
- SD 1.5 under OpenRAIL-M: research-only synthetic data.

## 12. Future work
Further arms (A4–A9: lesion-erasure counterfactuals, paired empty-inpaint negatives, mixing ratios), multiple seeds, a reader study with paediatric radiologists, Fréchet radiomics distance, external datasets.

## Conclusions
- With 45 bone lesions and patient-grouped pooled out-of-fold evaluation, few-shot LoRA diffusion inpainting did not detectably outperform copy-paste at the same sites (ΔFROC-4 −1.7 pp, 95% CI −15.0 to +11.1; p_Holm = 0.82). This is the pre-registered publishable null (minimum detectable effect about 15–20 pp).
- All augmentation arms had a numerically higher FROC-4 than real-only training (0.139). Plain ×5 oversampling was best (0.467). A3 vs A0 (+22 pp) did not survive Holm correction (p_Holm = 0.11).
- Generator controls: memorisation rejection was ≤ 3.2%; C2ST AUC was 0.69 for diffusion and 0.72 for copy-paste; the fingerprint index for A3 was small (+1.3%, McNemar p = 0.125). The embedding judge did not validate, so plausibility evidence is limited.
- For rare findings at this scale, cheap baselines (oversampling, copy-paste) should be the reference before claiming a benefit from generative augmentation.

## Reproducibility
All code, configs, manifests (git SHA, config hash, input-list hashes, seed, GPU, times) and gate decisions (`reports/gates/G0–G5.md`, `docs/ASSUMPTIONS.md`, `docs/DEVIATIONS.md`) are in the repository.

## Supplement

![Figure S1. All annotated bone lesions (real).](figs/supp_real_lesions.png)

![Figure S2. 45 random accepted synthetic lesions (A3).](figs/supp_synthetic_lesions.png)

![Figure S3. Most similar accepted synthetic lesions by SSCD, each beside its nearest real training lesion.](figs/supp_most_similar_pairs.png)

![Figure S4. Same placement site: copy-paste (A2) vs diffusion (A3).](figs/supp_cp_vs_diffusion.png)

![Figure S5. Pilot grid for the chosen generator configuration (G2).](figs/pilot/grid_s800_g7.png)

Automatic gate decisions: `reports/gates/G0.md`, `reports/gates/G1.md`, `reports/gates/G2.md`, `reports/gates/G3.md`, `reports/gates/G5.md`; assumptions `docs/ASSUMPTIONS.md`; deviations `docs/DEVIATIONS.md`.

---
## Addendum: round 2 (2026-12-14)
Round 2 (PLAN_ROUND2.md, pre-registered as PREREG_v2.md at tag `prereg-v2a`) was ended early by the user. None of its
45 planned detector runs finished, and none of H1–H3 was tested. A descriptive re-analysis of the round-1 arms
(A1/A2/A3) reproduces the results above. Details, and the list of runs not done: `reports/r2/round2_report.md`.
