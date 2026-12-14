---
title: GRAZ bone-lesion diffusion augmentation demo
emoji: 🦴
colorFrom: blue
colorTo: gray
sdk: gradio
app_file: app.py
license: mit
short_description: Few-shot diffusion augmentation for pediatric bone lesions
---

# Few-shot diffusion augmentation for rare bone lesions (research demo)

**Research demo, not for clinical use.** Compares the fold-0 YOLO11s bone-lesion detectors of all five arms: A0 real only, A1 oversampling x5, A2 Poisson copy-paste, A3 LoRA-adapted SD 1.5 inpainting synthetic lesions (primary), A7 A3 plus empty-inpaint negatives. Boxes are drawn at each arm's 0.1 FP/image operating point from the locked fold-0 predictions.

- Code: https://github.com/Rohit-VN/graz-lesion-aug
- Weights: https://huggingface.co/Rohit-VN/graz-lesion-models (downloaded at startup)
- Data: GRAZPEDWRI-DX, Nagy et al. 2022, *Scientific Data* 9:222, CC BY 4.0. Example images are derived from this dataset.
