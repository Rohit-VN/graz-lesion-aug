"""Gradio demo: few-shot diffusion augmentation for bone-lesion detection (GRAZPEDWRI-DX).

Runs the fold-0 YOLO11s detectors of all five arms (A0 real only, A1 oversampling, A2 copy-paste, A3 diffusion,
A7 diffusion + empty-inpaint negatives) side by side on CPU. Boxes are drawn at each arm's operating point of 0.1 false
positives per image, computed from the locked fold-0 out-of-fold test predictions. Research demo, not for clinical use.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
MODEL_REPO = os.environ.get("GLA_MODEL_REPO", "Rohit-VN/graz-lesion-models")
LOCAL_WEIGHTS = os.environ.get("GLA_LOCAL_WEIGHTS")  # dev only: dir with <arm>/last.pt
GITHUB = "https://github.com/Rohit-VN/graz-lesion-aug"
ARMS = {"A0": "A0 - real only", "A1": "A1 - real oversampled x5", "A2": "A2 - real + Poisson copy-paste",
        "A3": "A3 - real + diffusion (4x, primary)", "A7": "A7 - A3 + empty-inpaint negatives"}
THR = json.loads((HERE / "assets" / "thresholds_fold0_0.1fp.json").read_text())
COLORS = {"A0": (255, 80, 80), "A1": (255, 170, 40), "A2": (120, 220, 90), "A3": (60, 200, 255), "A7": (200, 120, 255)}


def _weights(arm: str) -> str:
    if LOCAL_WEIGHTS:
        return str(Path(LOCAL_WEIGHTS) / arm / "last.pt")
    from huggingface_hub import hf_hub_download
    return hf_hub_download(MODEL_REPO, f"fold0/{arm}/last.pt")


from ultralytics import YOLO  # noqa: E402

MODELS = {a: YOLO(_weights(a)) for a in ARMS}


def _prep(img) -> Image.Image:
    im = (Image.fromarray(img) if isinstance(img, np.ndarray) else img).convert("L")
    s = 1024 / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
    return im


def _run(arm: str, im: Image.Image) -> tuple[Image.Image, list[dict]]:
    thr = float(THR[arm])
    r = MODELS[arm].predict(im.convert("RGB"), imgsz=1024, conf=thr, iou=0.6, max_det=30,
                            device="cpu", verbose=False)[0]
    out = im.convert("RGB")
    d = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    rows = []
    for (x0, y0, x1, y1), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
        d.rectangle([x0, y0, x1, y1], outline=COLORS[arm], width=3)
        d.text((x0, max(0, y0 - 12)), f"{c:.3f}", fill=COLORS[arm], font=font)
        rows.append(dict(arm=arm, conf=round(c, 4), x0=round(x0), y0=round(y0), x1=round(x1), y1=round(y1)))
    return out, rows


def detect(img):
    if img is None:
        raise gr.Error("Pick an example or upload a radiograph.")
    im = _prep(img)
    imgs, rows = [], []
    for a in ARMS:
        o, r = _run(a, im)
        imgs.append(o)
        rows += r
    df = pd.DataFrame(rows, columns=["arm", "conf", "x0", "y0", "x1", "y1"])
    return (*imgs, df)


EXAMPLES = sorted(str(p) for p in (HERE / "examples").glob("*.png"))
SYNTH = sorted(str(p) for p in (HERE / "synthetic").glob("*.png"))[:8]
DISCLAIMER = ("**Research demo, not for clinical use.** Data: GRAZPEDWRI-DX "
              "(Nagy et al. 2022, *Scientific Data*, CC BY 4.0). "
              f"Code: [{GITHUB.split('github.com/')[1]}]({GITHUB}). Models: "
              f"[{MODEL_REPO}](https://huggingface.co/{MODEL_REPO}).")

with gr.Blocks(title="Few-shot diffusion augmentation for pediatric bone lesions") as demo:
    gr.Markdown("# Few-shot diffusion augmentation for rare bone lesions in pediatric wrist radiographs")
    gr.Markdown(DISCLAIMER)
    with gr.Tab("Detect"):
        gr.Markdown(
            "Fold-0 YOLO11s detectors of all five arms, CPU. Boxes are shown at each arm's **0.1 false positives "
            "per image** threshold from the locked fold-0 predictions ("
            + ", ".join(f"{a} conf >= {THR[a]:.4f}" for a in ARMS) + "). "
            "Examples: `test_host_*` are lesion-free radiographs of fold-0 **test** patients (diffusion empty-inpaint "
            "controls, so they contain no lesion and any box is a false positive); `synthetic_A3_*` are A3 "
            "synthetic training images with an inserted lesion (A3 saw them in training).")
        with gr.Row():
            inp = gr.Image(label="Radiograph", type="numpy", image_mode="L", height=420)
            with gr.Column():
                btn = gr.Button("Run all arms (A0, A1, A2, A3, A7)", variant="primary")
                gr.Examples(EXAMPLES, inputs=inp, label="Examples")
        outs = []
        with gr.Row():
            for a in ("A0", "A1", "A2"):
                outs.append(gr.Image(label=ARMS[a], height=420))
        with gr.Row():
            for a in ("A3", "A7"):
                outs.append(gr.Image(label=ARMS[a], height=420))
        tbl = gr.Dataframe(label="Detections")
        btn.click(detect, inp, outs + [tbl], api_name="detect")
    with gr.Tab("Generated lesions"):
        gr.Markdown("Synthetic lesions from the fold-0 LoRA-adapted SD 1.5 inpainting model "
                    "(accepted after label-integrity and memorisation gates; box = target site, 2x zoom).")
        gr.Gallery(SYNTH, columns=4, height="auto", label="A3 synthetic examples (fold 0)")
        gr.Image(str(HERE / "assets" / "supp_cp_vs_diffusion.png"), label="Copy-paste vs diffusion")
    with gr.Tab("Results"):
        gr.Markdown("Pooled out-of-fold results, patient-grouped 3-fold CV (FROC-4 with 95% cluster-bootstrap CI). "
                    "A0 real only; A1 oversampling x5; A2 Poisson copy-paste; A3 diffusion 4x; A7 see repo.")
        tab = pd.read_csv(HERE / "assets" / "main_table.csv")
        gr.Dataframe(tab.round(3), label="results/main_table.csv")
        gr.Image(str(HERE / "assets" / "froc_curves.png"), label="FROC curves")

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"))
