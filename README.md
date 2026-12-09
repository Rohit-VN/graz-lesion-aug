# graz-lesion-aug

Few-shot generative augmentation for the rare **bone lesion** class (45 annotations) in GRAZPEDWRI-DX pediatric wrist radiographs: SD 1.5 inpainting + LoRA (per fold) vs oversampling vs Poisson copy-paste, evaluated with patient-grouped 3-fold CV, pooled out-of-fold FROC, cluster bootstrap and permutation tests, plus fingerprint, memorisation and no-clinician plausibility controls.

Start here:
- `KICKOFF.md` — how to start Claude Code on this plan
- `CLAUDE.md` — operating rules for Claude Code
- `GRAZ_BONE_LESION_FEWSHOT_AUG_PLAN.md` — phases P0–P12, gates G0–G5, timeline, budget
- `PREREG.md` — frozen hypotheses and analysis plan
- `docs/DESIGN_RATIONALE.md` — evidence, alternatives, iteration log, references
- `docs/IMPLEMENTATION_NOTES.md` — code skeletons for the error-prone parts

Data: GRAZPEDWRI-DX (Nagy et al., Sci Data 2022, doi 10.1038/s41597-022-01328-z; figshare 14825193). Generator weights: `stable-diffusion-v1-5/stable-diffusion-inpainting` (CreativeML OpenRAIL-M). Detector: Ultralytics YOLO11 (AGPL-3.0). Research use only; not a medical device; no clinical claims.
