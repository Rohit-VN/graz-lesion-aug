"""SD 1.5 inpainting on native crops: crop (~3x box) -> 512 -> inpaint -> back to crop size -> feathered composite
inside the mask -> host native -> long side 1024 (same resize as the cache).

Used for (a) empty inpaints (base model, prompt "", guidance 1.0) on training sites + test-fold fingerprint sites,
(b) LoRA diffusion candidates (gen/pool.py)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from gla.gen.composite import feather_composite
from gla.masks.bone import poly_mask


def _k(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


@dataclass
class Crop:
    x0: int
    y0: int
    side: int


def crop_box(poly: np.ndarray, H: int, W: int, gcfg) -> Crop:
    poly = np.asarray(poly).reshape(-1, 2)
    x0, y0 = poly.min(0); x1, y1 = poly.max(0)
    side = int(np.clip(gcfg.crop_factor * max(x1 - x0, y1 - y0), gcfg.crop_min_native, gcfg.crop_max_native))
    side = min(side, H, W)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cx0 = int(np.clip(round(cx - side / 2), 0, W - side)); cy0 = int(np.clip(round(cy - side / 2), 0, H - side))
    return Crop(cx0, cy0, side)


def prepare(host8: np.ndarray, poly, gcfg):
    """Returns crop geometry, host crop (native), lesion mask crop (native, bool), 512 RGB PIL image, 512 mask PIL."""
    from PIL import Image
    H, W = host8.shape
    c = crop_box(poly, H, W, gcfg)
    hc = host8[c.y0:c.y0 + c.side, c.x0:c.x0 + c.side]
    m = poly_mask(host8.shape, poly)[c.y0:c.y0 + c.side, c.x0:c.x0 + c.side]
    R = gcfg.resolution
    s = R / c.side
    im512 = cv2.resize(hc, (R, R), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    md = cv2.dilate(m.astype(np.uint8), _k(gcfg.inference.mask_dilate_px_native))
    m512 = cv2.resize(md * 255, (R, R), interpolation=cv2.INTER_NEAREST)
    m512 = cv2.dilate(m512, _k(max(1, 2 * s)))  # a little slack for the latent grid
    return c, hc, m, Image.fromarray(np.repeat(im512[..., None], 3, 2)), Image.fromarray(m512)


def finish(host8: np.ndarray, c: Crop, hc: np.ndarray, m: np.ndarray, gen_pil, gcfg):
    """gen 512 RGB -> gray -> crop size -> feathered composite inside mask -> full native composite."""
    g = np.asarray(gen_pil.convert("RGB")).astype(np.float32).mean(2)
    g = np.clip(g + 0.5, 0, 255).astype(np.uint8)
    g = cv2.resize(g, (c.side, c.side), interpolation=cv2.INTER_AREA if c.side < g.shape[0] else cv2.INTER_CUBIC)
    ic = gcfg.inference
    comp_c = feather_composite(hc, g, m, dil=int(ic.mask_dilate_px_native), sigma=float(ic.feather_sigma_px_native), clip=6)
    out = host8.copy()
    out[c.y0:c.y0 + c.side, c.x0:c.x0 + c.side] = comp_c
    return out, comp_c


class Inpainter:
    def __init__(self, cfg, lora_dir: Path | None = None, device: str = "cuda"):
        import torch
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionInpaintPipeline
        self.cfg = cfg; g = cfg.generator
        pipe = StableDiffusionInpaintPipeline.from_pretrained(g.model_id, torch_dtype=torch.float16, safety_checker=None,
                                                              requires_safety_checker=False)
        if lora_dir is not None:
            from peft import PeftModel
            pipe.unet = PeftModel.from_pretrained(pipe.unet, str(Path(lora_dir) / "unet_lora")).merge_and_unload()
            pipe.text_encoder = PeftModel.from_pretrained(pipe.text_encoder, str(Path(lora_dir) / "te_lora")).merge_and_unload()
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, algorithm_type="dpmsolver++")
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe.to(device, torch.float16)
        self.device = device

    def run(self, images, masks, prompt: str, guidance: float, seeds: list[int], steps: int | None = None,
            strength: float = 1.0):
        import torch
        g = self.cfg.generator
        gens = [torch.Generator(self.device).manual_seed(int(s)) for s in seeds]
        with torch.inference_mode():
            out = self.pipe(prompt=[prompt] * len(images), negative_prompt=[""] * len(images) if guidance > 1 else None,
                            image=images, mask_image=masks, height=g.resolution, width=g.resolution, strength=strength,
                            guidance_scale=guidance, num_inference_steps=int(steps or g.inference.steps),
                            generator=gens).images
        return out
