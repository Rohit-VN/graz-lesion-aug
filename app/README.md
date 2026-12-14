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

**Research demo, not for clinical use.** Compares fold-0 YOLO11s bone-lesion detectors trained on real data only (A0) and with LoRA-adapted SD 1.5 inpainting synthetic lesions (A3). Boxes are drawn at each arm's 0.1 FP/image operating point from the locked fold-0 predictions.

- Code: https://github.com/Rohit-VN/graz-lesion-aug
- Weights: https://huggingface.co/Rohit-VN/graz-lesion-models (downloaded at startup)
- Data: GRAZPEDWRI-DX, Nagy et al. 2022, *Scientific Data* 9:222, CC BY 4.0. Example images are derived from this dataset.
