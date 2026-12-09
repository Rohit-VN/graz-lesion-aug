# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# MODIFIED BY gla (graz-lesion-aug), 2026-12-09: derived from diffusers
# examples/research_projects/realfill/train_realfill.py. Kept: SD-inpainting UNet input layout
# [noisy, mask, masked-image latents], peft LoRA on UNet attention + CLIP text encoder, RealFill random-rectangle
# masks (make_mask), weighted epsilon-MSE loss. Changed: single-GPU loop without accelerate/hub/validation;
# LesionCropDataset (few-shot lesion crops, mask mix lesion/rects/full, augmentations, caption dropout);
# loss weight 1 + lambda * M_lesion normalised by weight sum; adapters saved at fixed steps only.
"""Few-shot LoRA adaptation of SD-1.5 inpainting on training-fold bone-lesion crops (one fold)."""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from gla.masks.bone import poly_mask


def make_mask(images, resolution, times=30):
    """RealFill random-rectangle mask (1 = region to fill)."""
    mask, times = torch.ones_like(images[0:1, :, :]), np.random.randint(1, times)
    min_size, max_size, margin = np.array([0.03, 0.25, 0.01]) * resolution
    max_size = min(max_size, resolution - margin * 2)
    for _ in range(times):
        width = np.random.randint(int(min_size), int(max_size))
        height = np.random.randint(int(min_size), int(max_size))
        x_start = np.random.randint(int(margin), resolution - int(margin) - width + 1)
        y_start = np.random.randint(int(margin), resolution - int(margin) - height + 1)
        mask[:, y_start: y_start + height, x_start: x_start + width] = 0
    mask = 1 - mask if random.random() < 0.5 else mask
    return mask


class LesionCropDataset(torch.utils.data.Dataset):
    def __init__(self, lesions, native_dir, tokenizer, gcfg, seed):
        self.rows = list(lesions.itertuples())
        self.nd = Path(native_dir); self.tok = tokenizer; self.g = gcfg
        self.rng = np.random.default_rng(seed)
        self.imgs = {r.filestem: cv2.imread(str(self.nd / f"{r.filestem}.png"), cv2.IMREAD_GRAYSCALE) for r in self.rows}

    def __len__(self):
        return 10_000

    def _crop(self, r):
        a = self.g.augment; R = self.g.resolution
        img = self.imgs[r.filestem]
        poly = np.asarray(json.loads(r.poly), np.float64)
        x0, y0 = poly.min(0); x1, y1 = poly.max(0)
        side = float(np.clip(self.g.crop_factor * max(x1 - x0, y1 - y0), self.g.crop_min_native, self.g.crop_max_native))
        side *= self.rng.uniform(*a.scale)
        cx = (x0 + x1) / 2 + self.rng.uniform(-a.translate_frac, a.translate_frac) * side
        cy = (y0 + y1) / 2 + self.rng.uniform(-a.translate_frac, a.translate_frac) * side
        ang = self.rng.uniform(-a.rot_deg, a.rot_deg)
        s = R / side
        M = cv2.getRotationMatrix2D((cx, cy), ang, s)
        M[0, 2] += R / 2 - cx; M[1, 2] += R / 2 - cy
        crop = cv2.warpAffine(img, M, (R, R), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT)
        p2 = poly @ M[:, :2].T + M[:, 2]
        m = poly_mask((R, R), p2).astype(np.uint8)
        d = int(self.rng.integers(2, 9))
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)))
        if a.hflip and self.rng.random() < 0.5:
            crop, m = crop[:, ::-1].copy(), m[:, ::-1].copy()
        gma = self.rng.uniform(*a.gamma)
        crop = (255 * (crop / 255.0) ** gma + 0.5).clip(0, 255).astype(np.uint8)
        return crop, m > 0

    def __getitem__(self, i):
        r = self.rows[int(self.rng.integers(len(self.rows)))]
        crop, m_les = self._crop(r)
        img = torch.from_numpy(np.repeat(crop[None], 3, 0).copy()).float() / 127.5 - 1.0
        u = self.rng.random(); mm = self.g.mask_mix
        if u < mm.lesion_polygon:
            mt = torch.from_numpy(m_les[None].astype(np.float32))
        elif u < mm.lesion_polygon + mm.random_rects:
            mt = make_mask(img, self.g.resolution).float()
        else:
            mt = torch.ones(1, *m_les.shape)
        cond = img * (mt < 0.5)
        w = 1.0 + float(self.g.lesion_loss_weight) * torch.from_numpy(m_les[None].astype(np.float32))
        prompt = "" if self.rng.random() < 0.1 else self.g.prompt
        ids = self.tok(prompt, padding="max_length", max_length=self.tok.model_max_length, truncation=True,
                       return_tensors="pt").input_ids[0]
        return {"images": img, "conditioning_images": cond, "masks": mt, "weightings": w, "input_ids": ids}


def _winit(seed):
    def f(w):
        info = torch.utils.data.get_worker_info()
        info.dataset.rng = np.random.default_rng(seed + 1000 * (w + 1))
        np.random.seed(seed + w)
        random.seed(seed + w)
    return f


def train_lora(cfg, lesions, native_dir, out_dir: Path, seed: int, max_steps: int, save_steps, log=print):
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    from transformers import CLIPTextModel, CLIPTokenizer
    g = cfg.generator; lc = g.lora
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    dev = "cuda"
    mid = g.model_id
    tok = CLIPTokenizer.from_pretrained(mid, subfolder="tokenizer")
    sched = DDPMScheduler.from_pretrained(mid, subfolder="scheduler")
    te = CLIPTextModel.from_pretrained(mid, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(mid, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(mid, subfolder="unet")
    unet = get_peft_model(unet, LoraConfig(r=lc.rank, lora_alpha=lc.alpha, lora_dropout=lc.dropout,
                                           target_modules=list(lc.unet_targets)))
    te = get_peft_model(te, LoraConfig(r=lc.rank, lora_alpha=lc.alpha, lora_dropout=lc.dropout,
                                       target_modules=list(lc.te_targets)))
    vae.requires_grad_(False)
    vae.to(dev, torch.bfloat16); unet.to(dev); te.to(dev)
    unet.base_model.model.enable_gradient_checkpointing()
    opt = torch.optim.AdamW([{"params": [p for p in unet.parameters() if p.requires_grad], "lr": g.lr_unet},
                             {"params": [p for p in te.parameters() if p.requires_grad], "lr": g.lr_te}],
                            betas=(0.9, 0.999), weight_decay=1e-2, eps=1e-8)
    warm = int(g.warmup_steps)
    lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)))
    ds = LesionCropDataset(lesions, native_dir, tok, g, seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=int(g.batch_size), num_workers=4, shuffle=False,
                                     worker_init_fn=_winit(seed))
    unet.train(); te.train()
    step = 0; t0 = time.time(); losses = []
    save_steps = sorted(int(s) for s in save_steps)
    it = iter(dl)
    while step < max_steps:
        b = next(it)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                lat = vae.encode(b["images"].to(dev, torch.bfloat16)).latent_dist.sample() * vae.config.scaling_factor
                cl = vae.encode(b["conditioning_images"].to(dev, torch.bfloat16)).latent_dist.sample() * vae.config.scaling_factor
            size = lat.shape[-2:]
            masks = F.interpolate(b["masks"].to(dev), size=size)
            w = F.interpolate(b["weightings"].to(dev), size=size, mode="area")
            noise = torch.randn_like(lat)
            t = torch.randint(0, sched.config.num_train_timesteps, (lat.shape[0],), device=dev).long()
            noisy = sched.add_noise(lat, noise, t)
            ehs = te(b["input_ids"].to(dev))[0]
            pred = unet(torch.cat([noisy, masks.to(noisy.dtype), cl], 1), t, ehs).sample
        assert sched.config.prediction_type == "epsilon"
        loss = (w * F.mse_loss(pred.float(), noise.float(), reduction="none")).sum() / (w.sum() * pred.shape[1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in list(unet.parameters()) + list(te.parameters()) if p.requires_grad], 1.0)
        opt.step(); lr_sched.step(); opt.zero_grad(set_to_none=True)
        step += 1; losses.append(float(loss))
        if step % 50 == 0:
            log(f"step {step}/{max_steps} loss {np.mean(losses[-50:]):.4f} {(time.time() - t0) / step:.2f}s/step")
        if step in save_steps:
            d = Path(out_dir) / f"step{step}"
            unet.save_pretrained(str(d / "unet_lora")); te.save_pretrained(str(d / "te_lora"))
            (d / "DONE").write_text(json.dumps(dict(step=step, loss=float(np.mean(losses[-50:])),
                                                    minutes=(time.time() - t0) / 60)))
            log(f"saved {d}")
    return dict(steps=step, minutes=(time.time() - t0) / 60, final_loss=float(np.mean(losses[-50:])))


def run_lora(cfg, fold: int, steps: int | None = None, save_steps=None, tag: str = "", force: bool = False):
    from gla.data import store
    from gla.utils.config import P
    from gla.utils.leak import assert_no_leak
    from gla.utils.manifest import Manifest
    from gla.utils.seeds import derive_seed
    out = P(cfg, "artifacts_dir", "lora", f"fold{fold}{tag}")
    steps = int(steps or cfg.generator.max_steps_pilot)
    save_steps = list(save_steps or cfg.generator.checkpoint_steps)
    if all((out / f"step{s}" / "DONE").exists() for s in save_steps) and not force:
        print(f"lora fold{fold}{tag} DONE, skip"); return
    les = store.train_lesions(cfg, fold)
    assert_no_leak(fold, les.patient_id.values, "lora")
    man = Manifest(out, "lora", cfg, fold=fold, seed=derive_seed(cfg.global_seed, fold, "lora"),
                   inputs=dict(lesion_ids=les.lesion_id.tolist()))
    res = train_lora(cfg, les, P(cfg, "cache_dir", "native8"), out, derive_seed(cfg.global_seed, fold, "lora"), steps,
                     save_steps, log=lambda s: print(s, flush=True))
    man.add(**res).write()
