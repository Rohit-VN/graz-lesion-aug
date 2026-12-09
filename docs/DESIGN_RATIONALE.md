# DESIGN_RATIONALE.md — Why the plan looks like this

This file explains each locked decision in `GRAZ_BONE_LESION_FEWSHOT_AUG_PLAN.md` §2, the evidence behind it (from a four-run literature review, Dec 2026), the alternatives that were rejected, and the iteration log of the plan itself. Claude Code: read this when a decision seems odd before changing anything.

Status labels: **[PR]** peer-reviewed, **[PP]** preprint, **[UNV]** detail not independently verified.

---

## 1. Decisions and evidence

### D1 — Backbone: SD 1.5 inpainting
- `stable-diffusion-v1-5/stable-diffusion-inpainting` is hosted (community mirror of runwayml), CreativeML OpenRAIL-M, ungated; diffusers `AutoPipelineForInpainting`/`StableDiffusionInpaintPipeline` load it. https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting
- Stability AI removed its SD 2.x repos (incl. `stable-diffusion-2-inpainting`) from Hugging Face (reports from Nov 2025); only an unaffiliated `sd2-community` mirror remains. That breaks out-of-the-box reproduction of the SD-2-based industrial methods (DefectFill, MAGIC), so we **port their ideas** to SD 1.5.
- No public, non-gated 2D musculoskeletal radiograph generator exists (RoentGen credentialed; RadEdit gated; SKELEX encoder-only).
- FLUX-based few-shot recipes (arXiv 2605.11898 [PP]; arXiv 2611.31515 [PP]) need A100-80 GB-class memory — infeasible on Colab Pro budgets.
- Licence note: OpenRAIL-M use restrictions include not using the model to provide medical advice or interpret medical results. We generate research training data only.

### D2 — Few-shot adaptation: LoRA r=8 + rare token, lesion-weighted loss, no prior preservation
- de Wilde et al., *Medical diffusion on a budget*, MIDL 2024 [PR], arXiv 2303.13430 — general SD adapts to medical modalities cheaply; the medical domain needs more capacity than textual inversion alone ("larger embeddings and more examples"). Code: https://github.com/brambozz/medical-diffusion-on-a-budget
- DefectFill, CVPR 2025 [PR], doi 10.1109/CVPR52734.2025.01744 — LoRA r=8 on SD-2 inpainting UNet attention + text encoder, LR 2e-4/4e-5, defect-region-focused loss, best-of-N selection; no official code.
- diffusers RealFill research project (public, Apache-2.0) implements exactly this family: SD inpainting + LoRA on UNet (to_q/k/v) and text encoder (q/k/v_proj), 9-channel inpainting input, mask-weighted loss, rank/alpha/dropout args, LR 2e-4/4e-5, checkpointing; runs on 16 GB with gradient checkpointing + 8-bit Adam. https://github.com/huggingface/diffusers/tree/main/examples/research_projects/realfill — **we adapt this instead of writing a trainer from scratch** (fewer bugs). The older `dreambooth_inpaint` scripts are marked "not actively maintained".
- Ni et al., CVPRW 2025 (SyntaGen) [PR]: with LoRA, fine-tuning on prior-preservation images' ground-truth noise lowers fidelity → prior preservation is not the default.
- Memorisation risk at n≈30 (Dar et al., Nature BME 2025 [PR], doi 10.1038/s41551-025-01468-8: latent diffusion memorised ≈37.2% of patient data; 68.7% of samples were copies; augmentation reduces and over-training increases memorisation) → low rank, augmentation, step count chosen against a memorisation gate.

### D3 — Local crop inpainting + feathered composite
- Traffic-sign SD 1.5 inpainting preprint, arXiv 2609.02348 [PP]: crop ≈3× box → 512 → inpaint → paste back; compared hard-paste and Poisson copy-paste vs diffusion with YOLO. Caveat: its generator was trained on 1.67 M in-house pairs (not few-shot).
- MAGIC, CVPR 2026 Findings [PR], arXiv 2507.02314 — few-shot mask-guided anomaly inpainting; names background-fidelity loss and mask–content misalignment as chronic failure modes; uses Gaussian prompt perturbation (σ=1.0 best in their setting), spatially adaptive guidance, and context-aware mask alignment. Code: https://github.com/SpatialAILab/MAGIC (SD-2-based).
- **Why spatially adaptive guidance is not in the default:** with a feathered composite, pixels outside the mask are taken from the host, so outside-mask guidance cannot affect the training image. A single in-mask CFG value is tuned in the pilot instead (cheaper, fewer moving parts). Prompt perturbation is kept as a pilot option because it affects in-mask diversity.
- Native-resolution generation (two-resolution design): avoids training/generating on heavily upsampled low-res crops and guarantees every arm's images pass through the identical final downscale (no resampling fingerprint).
- PCaPaint, arXiv 2609.37350 [PP]: latent inpainting can learn to reproduce healthy tissue instead of lesion; noise-filled masked conditioning mitigates → kept as the G2 remedy, and the G-change/G-contrast gates detect the failure.

### D4 — Placement by registration (MAGIC-style relocation), calibrated bone overlap
- A KDE in a normalised radius/ulna frame (Run 4's suggestion) needs per-bone segmentation we do not have without clinicians; zero-shot SAM needs per-bone prompts (Sci Rep 2025, s41598-025-16860-2 [PR]).
- Registration (ORB + RANSAC similarity) of a real lesion image to a same-projection host transfers the **real anatomical site** into a new patient — the radiograph analogue of MAGIC's keypoint-based mask alignment — with no segmentation model. KDE over normalised bone-bbox coordinates is the fallback.
- Bone-overlap threshold is calibrated on real lesions (P10) rather than the fixed 80% of the original plan: lucent lesions can fall outside an intensity-based bone mask.
- MedDiff-FT, MICCAI 2025 [PR], doi 10.1007/978-3-032-04965-0_29 (code https://github.com/JianhaoXie1/MedDiff-FT): SD fine-tuning on ~30 medical image–mask pairs with a stochastic mask generator and quality filtering — supports polygon shape augmentation; gains were modest (≈ +1% Dice average).
- LeFusion, ICLR 2025 [PR], arXiv 2403.14066: hand-crafted masks differ from real ones → we reuse real GRAZ polygons with bounded augmentation.
- RAM-W600 (formerly RAM-W1K), arXiv 2507.05193 [PP], CC BY 4.0 wrist-bone masks (adult RA): optional reference if the Otsu mask proves poor.

### D5 — N candidates, mandatory gates, random choice among passers
- Félix et al., arXiv 2611.31515 [PP]: LoRA inpainting with integrity gates (changed-pixel ratio ≥ 0.15 at > 5 grey levels, edit locality); filtering did not give consistent gains; FID/KID/LPIPS did not track detector changes → gates are for **label correctness**, not quality ranking.
- DriftRemover, IJCAI 2025 [PR]: generated labels vs actual anomalies had IoU 49.55% (prior method) / 63.96% (theirs) in a manual audit → recompute boxes from the difference map.
- Fang et al., WACV 2024 [PR]: loose synthetic boxes reduce AP50 at 30-shot.
- Choosing the best-scoring candidate would (a) inject the judge into A3 and (b) reduce diversity; NODE21 shows diversity mattered more than realism → **uniform random choice among gate-passers**.

### D6/D7 — Baselines and the primary synthetic arm
- NODE21, IEEE TMI 2024 [PR], doi 10.1109/TMI.2024.3382042: Poisson-blended nodule insertion ≈ GAN inpainting; combining generators beat more of one; synthetic gains significant at 10–75% real data, not at 100%.
- Ghiasi et al., Simple Copy-Paste, CVPR 2021 [PR], arXiv 2012.07177: copy-paste alone under-performs repeat-factor sampling on rare-class AP; RFS + CP best (+2.4 AP, +8.7 APr on LVIS).
- LeFusion: copy-paste ≈ or > standard conditional diffusion; only the histogram-controlled variant won.
- MATS, arXiv 2610.41159 [PP]: naive copy-paste hurt pancreatic-tumour segmentation (Dice 58.4→44.5 with nnU-Net v2) → Poisson blending + gates are mandatory.
- Matched-presentation design (A1 = ×5 = same lesion count as the 4× arms) isolates *content* (repetition vs CP vs diffusion) from *quantity*. Fixing A3 as the primary synthetic arm avoids "best of many arms" selection bias. A9 (Ghiasi-style RFS+CP) is kept as exploratory.

### D8 — Detector: YOLO11s, single class, fixed epochs, no val-based selection
- Comparability with GRAZ literature (YOLOv8/9/11 family). With ~5 lesions in any internal validation split, checkpoint selection would be noise → `val=False`, fixed epochs, `last.pt`.
- Resolution ≥ 1024: PMSL-YOLO (Frontiers in Medicine 2026 [PR], PMC13755247) — progressive training up to 1024 improved VinBigData detection; small lesions need resolution.
- Ultralytics `copy_paste` requires polygon labels and is disabled during `close_mosaic` epochs → offline CP instead.

### D9/D10 — Splits and evaluation
- Varoquaux, NeuroImage 2018 [PR], doi 10.1016/j.neuroimage.2017.06.061: small samples → large error bars; fold standard errors underestimate them → pool OOF predictions, bootstrap over patients.
- Christodoulou et al., MICCAI 2024 [PR], doi 10.1007/978-3-031-72117-5_12: CIs rarely reported; differences usually inside CIs → mandatory CIs.
- Published GRAZ rare-class APs (bone lesion 51.4–59.8% AP50 val) all use the Ju et al. image-level 70/20/10 split (e.g., FCE-YOLOv8, IET Image Processing 2026 [PR], doi 10.1049/ipr2.70269) → not comparable to patient-grouped results; say so.
- Blind evaluation + analysis lock: prevents iterative peeking with a tiny test set.

### D11 — Plausibility without clinicians
- FRD, Medical Image Analysis 2026 [PR], doi 10.1016/j.media.2026.103943; code `pip install frd-score` (Apache-2.0; supports masks; install pyradiomics from GitHub first). In a reader study FRD correlated with radiologist realism in the correct direction; RadFID did not.
- Woodland et al., MICCAI 2024 [PR], doi 10.1007/978-3-031-72390-2_9: medical-feature FDs inconsistent with human judgment → no FID realism claims.
- Jang et al., Sci Rep 2023 [PR] (s41598-023-28175-1): Turing-test design; low inter-reader κ even among radiologists → expect low κ, use an equal-count constraint.
- arXiv 2409.16002 [PP]: realism ≠ utility → plausibility metrics are reported, not used as success criteria.

### D12 — B12 judge (the user's idea), modified
- Alaa et al., ICML 2022 [PR], arXiv 2102.08921: α-precision/authenticity → two-sided band (plausible but not copied).
- He et al., ICLR 2023 [PR], arXiv 2210.07574 (code https://github.com/CVMI-Lab/SyntheticData): CLIP-filter baseline — natural-image CLIP is not grounded for radiograph lesions.
- CLIP score vs radiologists: Pearson 0.780 but ICC 0.609 with +0.237 bias (J. Imaging 2026 [PR]) → no CLIP-score gate.
- MSK-LLaVA / MSK-SigLIP, arXiv 2611.39669 [PP] (v1 1 Dec 2026): abstract reports linear-probe fracture AUC 0.97 on GRAZPEDWRI-DX; weights licence unverified → optional encoder only.
- Encoders used: DINOv2-base (Apache-2.0), RAD-DINO (licence: check at download — MIT on current card, MSRLA on older revisions), SKELEX (CC BY-NC-ND 4.0, inference only).

### D13 — Compute
- Colab Pro: 100 units/month. Measured (third-party, March 2026, fluctuating): T4 1.19 u/h, L4 1.71 u/h, A100-40 5.40 u/h → L4 gives the most work per unit for SD-LoRA and YOLO at 1024.
- Google Colab CLI (released 5 June 2026; Apache-2.0; https://github.com/googlecolab/google-colab-cli): provisions T4/L4/A100/H100 runtimes from a local terminal, `exec`/`run` scripts, upload/download, `drivemount` (interactive), `usage`; Google ships an agent skill (`skills/colab-operator/SKILL.md`). Linux/macOS only.
- Kaggle: T4×2 (P100 retired 15 Sept 2026), ~30 GPU-h/week, 12 h sessions; batch "versions" are non-interactive.

---

## 2. Alternatives considered and rejected

| Alternative | Why rejected |
|---|---|
| SD-2 inpainting (DefectFill/MAGIC native) | Official weights removed; unaffiliated mirror only; SD 1.5 ecosystem complete and public |
| FLUX.1-Fill / FLUX.2 LoRA | Needs A100-80 GB-class memory; beyond Colab Pro units |
| Full DreamBooth / full fine-tuning | Memorisation risk at n≈30; storage; time |
| Textual inversion only | Medical domain needs more capacity (de Wilde); kept out of the plan (cut-first) |
| Whole-image generation | No reliable boxes; alters normal anatomy |
| GAN/CycleGAN (Norris-style) | Needs paired/unpaired large sets; Norris found real > synthetic |
| Otsu-only placement with fixed 80% bone overlap | Lucent lesions fall outside intensity masks; uncalibrated |
| Inverted-U over inpainting strength as the main hypothesis | Theory (Beyond Real Data, arXiv 2510.08095 [PP]) predicts the U over synthetic:real **ratio**; strength only sharpens it; Real-Fake does not predict a strength optimum |
| Pick "best synthetic arm" vs baseline | Selection bias; replaced by pre-registered A3 |
| Validation-based early stopping | ~5 lesions in any validation split → noise |
| FID / RadFID realism claims | Woodland; FRD reader study |
| CLIP-score judge | Poor grounding for radiograph lesions; ICC 0.609 |
| VAE round-trip of every arm's images (fingerprint control) | Alters real data for all arms; replaced by paired empty-inpaint negatives (A7) + fingerprint test set (cleaner, testable) |

---

## 3. Iteration log of this plan

**v1 (Run 4 synthesis pipeline)** → **v2:**
1. Spatially adaptive guidance removed from default (no effect outside the mask after compositing); single CFG tuned in the pilot.
2. Placement: KDE in a radius/ulna frame → registration-based relocation (needs no bone segmentation); KDE as fallback.
3. Bone overlap threshold calibrated on real lesions instead of fixed 80%.
4. Matched lesion presentations: A1 defined as ×5 so that A1, A2, A3 all have 5n presentations.
5. Primary synthetic arm fixed in advance (A3) instead of "best synthetic arm".
6. Paired sites across CP / diffusion / empty-inpaint; nested diffusion ratios → lower variance in contrasts.
7. Fingerprint control: paired empty-inpaint hard negatives (A7) + test-fold fingerprint sets, instead of a VAE round-trip on every arm.
8. Two-resolution pipeline (generate at native resolution; one identical downscale for all images).
9. Memorisation: if rejection > 50%, reduce LoRA steps — never relax thresholds.
10. Per-fold FROC thresholds with fold-stratified patient bootstrap.
11. Random choice among gate-passing candidates (not max score).
12. Trainer: adapt diffusers RealFill (maintained, SD-inpainting LoRA with masked loss) rather than the unmaintained dreambooth_inpaint scripts or a from-scratch loop.

**v2 → v3 (feasibility & robustness pass):**
13. Execution via Google Colab CLI from local Claude Code (Mode A) with detached, resumable jobs; Mode B (Claude Code inside the Colab terminal) as fallback; liveness test before long jobs.
14. L4 chosen as default GPU from units-per-run arithmetic; A100 dropped.
15. Kaggle lane updated: T4×2 only (P100 retired), CPU-bound data loading checked at G1.
16. Blind evaluation + analysis lock + fold-0 inner-split adequacy pilot (catches label/scale bugs without touching test data).
17. Oversampling via distinct symlink names (no duplicate paths in `train.txt`).
18. SD safety checker disabled; grayscale→RGB replication; adapters saved instead of merged pipelines.
19. Statistics simulation on the real fold structure before lock (empirical MDE and CI coverage).
20. Seeds: primary seed 0 for all arms; extra seeds only as sensitivity analysis (no box fusion).
21. Site pairing defined on the diffusion-accepted order; CP/empty substitutions logged.
22. Pilot sweep split into two stages (12 + 8 configs on 30–40 sites) — cut pilot GPU time from ≈ 2 h to ≈ 50 min.
23. Generation time re-estimated (≈ 2 s per candidate on L4 → ≈ 1.4 h per fold); budget table updated (~41 L4-h, ~70 units); no distilled samplers after G2.
24. Border handling: placements need only an 8 px margin; crops are reflect-padded at inference (padding is outside the mask, so it never reaches the composite).
25. Fingerprint test-set placements use the same registration procedure (training-fold source lesions into test-fold hosts) instead of a separate KDE path.
26. Judge scope clarified: applied after the mandatory gates; G-memo is the copy ceiling; the judge adds only the plausibility edge.
27. PREREG states that AP/lateral views of the same lesion are separate annotations clustered by patient.

---

## 4. Reference list (with links)

Dataset and prior work
- Nagy E. et al. A pediatric wrist trauma X-ray dataset (GRAZPEDWRI-DX) for machine learning. Sci Data 9:222 (2022). doi 10.1038/s41597-022-01328-z. Data: https://figshare.com/articles/dataset/GRAZPEDWRI-DX/14825193
- Norris et al. IJCARS 2026, doi 10.1007/s11548-026-03595-2 (PubMed 41857342); medRxiv doi 10.1101/2025.09.18.25336124.
- Ju R.-Y. et al. FCE-YOLOv8. IET Image Processing 20(1):e70269 (2026). doi 10.1049/ipr2.70269. Code: https://github.com/RuiyangJu/FCE-YOLOv8
- Ju R.-Y., Cai W. Sci Rep 13:20077 (2023). doi 10.1038/s41598-023-47460-7. Code: https://github.com/RuiyangJu/Bone_Fracture_Detection_YOLOv8

Generation
- de Wilde B. et al. Medical diffusion on a budget. MIDL 2024. arXiv 2303.13430.
- Song et al. DefectFill. CVPR 2025. doi 10.1109/CVPR52734.2025.01744; arXiv 2503.13985.
- Choi et al. MAGIC. CVPR 2026 Findings. arXiv 2507.02314. https://github.com/SpatialAILab/MAGIC
- Xie et al. MedDiff-FT. MICCAI 2025. doi 10.1007/978-3-032-04965-0_29. https://github.com/JianhaoXie1/MedDiff-FT
- Zhang et al. LeFusion. ICLR 2025. arXiv 2403.14066. https://github.com/M3DV/LeFusion
- Li et al. Traffic-sign SD 1.5 inpainting. arXiv 2609.02348 [PP].
- PCaPaint. arXiv 2609.37350 [PP]. MATS. arXiv 2610.41159 [PP].
- Tang et al. RealFill (diffusers research project). https://github.com/huggingface/diffusers/tree/main/examples/research_projects/realfill

Synthetic data utility, selection, memorisation
- Sogancioglu E. et al. NODE21. IEEE TMI 43(8):2839–2853 (2024). doi 10.1109/TMI.2024.3382042.
- Ghiasi G. et al. Simple Copy-Paste. CVPR 2021. arXiv 2012.07177.
- Félix et al. arXiv 2611.31515 [PP]. Shidani et al. Beyond Real Data. arXiv 2510.08095 [PP]. arXiv 2605.11898 [PP].
- Dar S.U.H. et al. Nature Biomedical Engineering 10:458–472 (2026; online Aug 2025). doi 10.1038/s41551-025-01468-8.
- Pizzi E. et al. SSCD. CVPR 2022. arXiv 2202.10261. https://github.com/facebookresearch/sscd-copy-detection (MIT)
- Alaa A. et al. How Faithful is your Synthetic Data? ICML 2022. arXiv 2102.08921.
- He R. et al. Is synthetic data from generative models ready for image recognition? ICLR 2023. arXiv 2210.07574.

Evaluation and plausibility
- Varoquaux G. NeuroImage 180:68–77 (2018). doi 10.1016/j.neuroimage.2017.06.061.
- Christodoulou E. et al. MICCAI 2024. doi 10.1007/978-3-031-72117-5_12.
- Konz N., Osuala R. et al. FRD. Medical Image Analysis 110:103943 (2026). doi 10.1016/j.media.2026.103943. https://github.com/RichardObi/frd-score
- Woodland M. et al. MICCAI 2024. doi 10.1007/978-3-031-72390-2_9. https://github.com/mckellwoodland/fid-med-eval
- Jang M. et al. Sci Rep 13:2356 (2023). https://www.nature.com/articles/s41598-023-28175-1

Tools
- Ultralytics YOLO (AGPL-3.0): https://docs.ultralytics.com/modes/train/
- Google Colab CLI: https://github.com/googlecolab/google-colab-cli
- Claude Code setup: https://code.claude.com/docs/en/setup
- SD 1.5 inpainting mirror: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting

---

## 5. Fast-track (36 h) compression — what changed and why

The user has ~1.5 days. The FAST-36h plan keeps everything needed to answer the primary question rigorously and drops what costs days:
- **Arms:** A0–A3 only (+A7 optional). These four answer H1–H3; dose (A5/A6), mixing (A4), judge-filtered (A8) and RFS+CP (A9) are future work (A9 only in the fallback).
- **Detector:** 40 epochs, 1,000 negatives, close_mosaic 5 (≈ 25–35 min/run on L4) → 12 runs fit one night. Same for all arms, so comparisons stay fair; absolute sensitivity may be lower than with longer training (stated as a limitation).
- **Generator:** 800 LoRA steps max (checkpoints 400/800), 2×2 mini-sweep (steps × guidance) on 20 sites; strength fixed at 1.0, no prompt perturbation. Fewer steps also lowers memorisation risk at n≈30.
- **Pools:** 300 sites × 3 candidates per fold (need ≥ 4n ≈ 120 accepted).
- **Execution:** one unattended on-VM queue overnight (laptop not needed); no Kaggle lane (data upload alone would cost an hour).
- **Statistics:** B = 2,000 bootstrap, 5,000 permutations (enough for CIs/p at this n; documented).
- **B12 judge:** validation only (AUC on DINOv2) — the user's idea is still tested and reported, without an extra training arm.
- **Human rating:** one 15-min forced-choice self test (20+20) + label check; the 48-h-apart κ protocol and peer raters are dropped (cannot fit in 36 h).
- **Kept intact:** patient-grouped folds, leakage assertions, PREREG tag before training, blind evaluation + lock, matched presentations, same-site pairing, memorisation and fingerprint controls, pooled OOF FROC with cluster bootstrap.

## 6. Full automation (AUTO-36h) — what replaced the human steps
- **Drive mount (interactive) → laptop mirror:** VM works in `/content/gla`; outputs are tarred and pulled with `colab download` after every job; restore pushes them back. Raw data is re-downloadable from figshare, so it is never mirrored.
- **Human gates → pre-registered automatic rules** (plan §7) with quantitative criteria; every decision written to `reports/gates/`.
- **G2 visual check → automatic plausibility criteria:** memorisation ≤ 0.30, pass ≥ 0.30, contrast within the real IQR, seam score ≤ P95 of copy-paste seams, quick C2ST AUC ≤ 0.95; one automatic retry chosen by the failing criterion; else fallback.
- **Turing/rating tests → C2ST + B12 judge AUC + detector-as-judge log** (stated limitation: no human reader).
- **Interactive Claude Code → `scripts/autopilot.sh`** (headless `claude -p` loop with state in `docs/STATE.md`; permission prompts skipped, bounded by a deny list).
- **Residual risk:** Colab OAuth expiry or Claude usage limits. The loop backs off on limits (20 min) and flags auth expiry in STATE while continuing laptop-side work.
