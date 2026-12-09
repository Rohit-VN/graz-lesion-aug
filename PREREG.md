# PREREG.md — Pre-registration (FAST-36h). Freeze at git tag `prereg-v1` before the first detector training run.

**Title (working):** Does few-shot diffusion inpainting beat oversampling and copy-paste for a 45-instance rare finding? A leakage-free study on GRAZPEDWRI-DX bone lesions.
**Author:** Rohit Vinod Nair (BITS Pilani Dubai). **Date frozen:** 2026-12-09T16:33:08+04:00 **Git SHA:** the commit tagged `prereg-v1` (filled and tagged automatically by the pipeline at gate G0)

## 1. Gap
All published per-class results for GRAZPEDWRI-DX rare classes come from random image-level (patient-leaky) splits. No study has generated synthetic examples of any rare GRAZ finding or compared generative augmentation with oversampling or copy-paste under patient-grouped evaluation. Closest generative work: Norris et al., IJCARS 2026 (doi 10.1007/s11548-026-03595-2) — casts for fracture detection, generator trained on external data, rare classes excluded.

## 2. Data
GRAZPEDWRI-DX (Nagy et al., Sci Data 2022, doi 10.1038/s41597-022-01328-z; figshare 14825193). Target class `bonelesion` (45 polygons / 42 images per the paper). GT for evaluation = dataset YOLO boxes; polygons only for masks. No exclusions except unreadable files. 16→8-bit per-image 0.5–99.5 percentile window; long side 1024 (G0: median lesion short side 37.5 px → **1024**).

## 3. Splits (filled at freeze)
Patient-grouped, lesion-stratified 3-fold CV (seed **198** from a 200-seed balance search). Test lesion annotations per fold **13/13/19**; lesion-bearing patients **8/8/8**; test images **6714/6855/6758**. Training lists: all training positives; 1,000 fixed training negatives (identical across arms); 400-image host pool (disjoint from negatives) for synthetic sites.

## 4. Arms (n = training-fold lesion annotations)
A0 real only (n) · A1 real ×5 (5n) · A2 real + Poisson copy-paste at 4n sites (5n) · **A3 real + diffusion inpainting at the same 4n sites (5n; primary)** · A7 (optional) A3 + paired empty-inpaint negatives.
Detector: YOLO11s COCO-pretrained, single class, imgsz **1024**, 40 epochs (timing rule G1: 15.9 min projected → **40 epochs kept**), `last.pt`, seed 0, identical hyperparameters.
Generator: SD 1.5 inpainting + LoRA r=8 per fold, training-fold lesions only; steps ∈ {400, 800} × guidance ∈ {4, 7} fixed at G2 from training-fold-only pilot signals by the plan §7 rule (value recorded in reports/gates/G2.md before any detector training on A3). Adapters additionally saved at 300 steps (constant LR after warm-up, so identical to the G2/G3 300-step retry).

Placement: ORB+RANSAC registration acceptance < 1% in every fold → automatic KDE fallback (G0).

## 5. Hypotheses
Primary (Holm, family of 3): **H1** FROC-4(A3) > FROC-4(A1); **H2** FROC-4(A3) > FROC-4(A2); **H3** FROC-4(A3) > FROC-4(A0).
Secondary (descriptive, CIs): fingerprint index for A3 (and A7 if run); B12 judge validity (AUC); C2ST AUC. (No human reader study: the pipeline is fully automated; this is a stated limitation.)
Stated prediction: |FROC-4(A3) − FROC-4(A2)| < 5 pp.

## 6. Endpoints
Primary **FROC-4** = mean pooled out-of-fold lesion-level sensitivity at FP/image {0.01, 0.02, 0.05, 0.1}. Hit = IoU ≥ 0.3 or prediction centre inside GT; extra hits on a detected lesion ignored; all other predictions are FPs. Each annotation counts as one lesion (views of one lesion clustered by patient). Thresholds per fold; detections pooled over all 45 lesions.
Secondary: full FROC curve; pooled AP50; image-level AUROC; per-fold AP50 (descriptive).

## 7. Statistics
Fold-stratified patient-cluster bootstrap, B = 2,000, BCa (50-group jackknife), paired differences on the same replicates; paired patient-level permutation test, 5,000 swaps, two-sided; Holm over H1–H3 at α = 0.05. MDE ≈ 15–20 pp sensitivity at 45 lesions; non-significance is reported as "no detectable difference at this sample size". No test metric is computed before the analysis lock.

## 8. Controls (reported regardless of outcome)
Memorisation (SSCD lesion crops; reject if similarity ≥ min(τ_A, τ_B)); label-integrity gate funnel; fingerprint (empty inpaints on test-fold hosts vs the same clean images); C2ST; B12 judge AUCs; automated detector-as-judge log. All gate decisions (G0–G5) follow the automatic rules in the plan §7 and are logged in reports/gates/.

## 9. Stopping/deviations
If the generator fails G2 after one retry → Fallback (A0, A1, A2, A9 + lesion-erasure counterfactuals). If time runs out, the lock includes whatever of A0–A3 completed; missing runs are reported. Deviations after the tag → `docs/DEVIATIONS.md` before the affected analysis.

## 10. Claims
Synthetic data are research training data only (SD 1.5 is OpenRAIL-M; no medical-advice use). Plausibility evidence is "no-clinician plausibility evidence". This is a fast-track (36 h) study; scope limits are stated in the report.
