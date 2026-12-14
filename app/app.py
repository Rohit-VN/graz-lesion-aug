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


EX_META = json.loads((HERE / "assets" / "examples.json").read_text())
EX_BY_HASH = {}  # pixel hash -> example metadata (filenames are lost on upload, pixels are not)


def _key(im: Image.Image) -> str:
    import hashlib
    return hashlib.md5(np.asarray(im.convert("L")).tobytes()).hexdigest()


for _n, _m in EX_META.items():
    _p = HERE / "examples" / _n
    if _p.exists():
        EX_BY_HASH[_key(_prep(Image.open(_p)))] = dict(_m, name=_n)


def _hit(box, gt) -> bool:
    """Study hit rule: IoU >= 0.3 or prediction centre inside the ground-truth box."""
    ix = max(0.0, min(box[2], gt[2]) - max(box[0], gt[0])); iy = max(0.0, min(box[3], gt[3]) - max(box[1], gt[1]))
    inter = ix * iy
    union = (box[2] - box[0]) * (box[3] - box[1]) + (gt[2] - gt[0]) * (gt[3] - gt[1]) - inter
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return (union > 0 and inter / union >= 0.3) or (gt[0] <= cx <= gt[2] and gt[1] <= cy <= gt[3])


def _run(arm: str, im: Image.Image, gt=()) -> tuple[Image.Image, list[dict]]:
    thr = float(THR[arm])
    r = MODELS[arm].predict(im.convert("RGB"), imgsz=1024, conf=thr, iou=0.6, max_det=30,
                            device="cpu", verbose=False)[0]
    out = im.convert("RGB")
    d = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    rows = []
    for g in gt:
        d.rectangle(g, outline=(255, 230, 0), width=2)
        d.text((g[0], g[3] + 3), "ground truth", fill=(255, 230, 0), font=font)
    for (x0, y0, x1, y1), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
        d.rectangle([x0, y0, x1, y1], outline=COLORS[arm], width=3)
        d.text((x0, max(0, y0 - 12)), f"{c:.3f}", fill=COLORS[arm], font=font)
        hit = any(_hit((x0, y0, x1, y1), g) for g in gt)
        rows.append(dict(arm=arm, conf=round(c, 4), x0=round(x0), y0=round(y0), x1=round(x1), y1=round(y1),
                         result=("hit (lesion)" if hit else "false positive") if gt is not None else "-"))
    return out, rows


def detect(img):
    if img is None:
        raise gr.Error("Pick an example or upload a radiograph.")
    im = _prep(img)
    meta = EX_BY_HASH.get(_key(im))
    gt = meta["gt"] if meta else None
    imgs, rows = [], []
    for a in ARMS:
        o, r = _run(a, im, gt or [])
        if gt is None:
            for x in r:
                x["result"] = "unknown (no ground truth)"
        imgs.append(o)
        rows += r
    df = pd.DataFrame(rows, columns=["arm", "conf", "x0", "y0", "x1", "y1", "result"])
    if meta is None:
        summ = "Uploaded image: no ground truth available, boxes cannot be scored."
    elif not gt:
        n_fp = len(df)
        summ = (f"**{meta['kind']}** (`{meta['filestem']}`). No lesion, so every box is a false positive "
                f"({n_fp} in total across the five arms).")
    else:
        live = {a: bool(((df.arm == a) & (df.result == "hit (lesion)")).any()) for a in ARMS}
        locked = meta.get("locked_found_at_0p1fp", {})
        lines = [f"**{meta['kind']}** (`{meta['filestem']}`, lesion {', '.join(meta['lesion_ids'])}); "
                 "yellow box = ground truth.", "", "| arm | found now | found in locked study results |",
                 "|---|---|---|"]
        lines += [f"| {a} | {'yes' if live[a] else 'no'} | {'yes' if locked.get(a) else 'no'} |" for a in ARMS]
        summ = "\n".join(lines)
    return (*imgs, df, summ)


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
            "Examples: real radiographs of fold-0 **test** patients (never used to train any arm or generator): "
            "`real_test_lesion_*` contain an annotated bone lesion (yellow box), chosen to cover each locked "
            "outcome (found by all arms, missed by A0 only, found only by A1, found only by the synthetic arms "
            "A2/A3/A7, missed by all); `real_test_no_lesion` has none. These 5 lesions are a hand-picked "
            "illustration; the evidence is the pooled 45-lesion result in the Results tab.")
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
        summ = gr.Markdown()
        tbl = gr.Dataframe(label="Detections")
        btn.click(detect, inp, outs + [tbl, summ], api_name="detect")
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
