"""Memorisation control (SSCD primary, DINOv2 secondary) and crop embeddings.
tau_A = P5 of sim(real_i, aug_k(real_i)) over 20 augmentations; tau_B = P99 of cross-patient NN similarity among
training-fold real lesions. Reject a candidate if max SSCD sim to the bank >= min(tau_A, tau_B)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

SSCD_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def lesion_crop(img8: np.ndarray, box, margin: float = 0.5, min_side: int = 32) -> np.ndarray:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    side = max(min_side, max(w, h) * (1 + 2 * margin))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    H, W = img8.shape
    a0, b0 = int(round(cx - side / 2)), int(round(cy - side / 2)); a1, b1 = int(round(cx + side / 2)), int(round(cy + side / 2))
    pad = max(0, -a0, -b0, a1 - W, b1 - H)
    if pad:
        img8 = cv2.copyMakeBorder(img8, pad, pad, pad, pad, cv2.BORDER_REFLECT); a0 += pad; a1 += pad; b0 += pad; b1 += pad
    return img8[b0:b1, a0:a1].copy()


class Encoder:
    def __init__(self, kind: str, cache_dir: Path, device: str = "cuda"):
        import torch
        self.kind = kind; self.dev = device
        if kind == "sscd":
            p = Path(cache_dir) / "sscd_disc_mixup.torchscript.pt"
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                torch.hub.download_url_to_file(SSCD_URL, str(p))
            self.m = torch.jit.load(str(p), map_location=device).eval()
            self.size = 320
        elif kind == "dinov2":
            from transformers import AutoModel
            self.m = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
            self.size = 224
        else:
            raise ValueError(kind)

    def __call__(self, crops: list[np.ndarray], bs: int = 64) -> np.ndarray:
        import torch
        out = []
        for i in range(0, len(crops), bs):
            x = np.stack([cv2.resize(c, (self.size, self.size), interpolation=cv2.INTER_AREA if c.shape[0] > self.size
                                     else cv2.INTER_CUBIC) for c in crops[i:i + bs]]).astype(np.float32) / 255.0
            x = np.repeat(x[..., None], 3, -1)
            x = (x - MEAN) / STD
            t = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.dev)
            with torch.inference_mode():
                if self.kind == "sscd":
                    e = self.m(t)
                else:
                    e = self.m(pixel_values=t).pooler_output
            e = torch.nn.functional.normalize(e.float(), dim=1)
            out.append(e.cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)


def augment(crop: np.ndarray, rng) -> np.ndarray:
    h, w = crop.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-10, 10), rng.uniform(0.9, 1.1))
    M[:, 2] += rng.uniform(-0.05, 0.05, 2) * np.array([w, h])
    x = cv2.warpAffine(crop, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    x = (255 * (x / 255.0) ** rng.uniform(0.9, 1.1)).clip(0, 255).astype(np.uint8)
    s = rng.uniform(0, 1)
    if s > 0.05:
        x = cv2.GaussianBlur(x, (0, 0), s)
    return x


def build_bank(cfg, fold: int, enc_sscd: Encoder, enc_dino: Encoder | None = None, force: bool = False) -> dict:
    """Training-fold real lesion crops (+ flips) -> embeddings + tau_A/tau_B. Saved to artifacts/banks/fold{f}/memo.npz."""
    from gla.data import store
    from gla.utils.config import P
    from gla.utils.io import write_json
    from gla.utils.leak import assert_no_leak
    from gla.utils.seeds import rng as mkrng
    out = P(cfg, "artifacts_dir", "banks", f"fold{fold}")
    f = out / "memo.npz"
    if f.exists() and not force:
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    les = store.train_lesions(cfg, fold)
    assert_no_leak(fold, les.patient_id.values, "memo bank")
    nd = P(cfg, "cache_dir", "native8")
    crops, pats = [], []
    for r in les.itertuples():
        im = cv2.imread(str(nd / f"{r.filestem}.png"), cv2.IMREAD_GRAYSCALE)
        crops.append(lesion_crop(im, (r.x0, r.y0, r.x1, r.y1))); pats.append(r.patient_id)
    rng = mkrng(cfg.global_seed, fold, "memo_aug")
    E = enc_sscd(crops); Ef = enc_sscd([c[:, ::-1].copy() for c in crops])
    n_aug = int(cfg.gates.memo_aug_copies)
    sims_aug = []
    for i, c in enumerate(crops):
        ea = enc_sscd([augment(c, rng) for _ in range(n_aug)])
        sims_aug.extend((ea @ E[i]).tolist())
    pats = np.array(pats)
    S = E @ np.concatenate([E, Ef]).T
    pp = np.concatenate([pats, pats])
    nn = [S[i][pp != pats[i]].max() for i in range(len(E)) if (pp != pats[i]).any()]
    tau_A = float(np.quantile(sims_aug, cfg.gates.memo_tauA_quantile))
    tau_B = float(np.quantile(nn, cfg.gates.memo_tauB_quantile)) if nn else 1.0
    d = dict(E=np.concatenate([E, Ef]), pats=pp, lesion_ids=np.array(les.lesion_id.tolist() * 2),
             tau_A=tau_A, tau_B=tau_B, tau=min(tau_A, tau_B))
    if enc_dino is not None:
        Ed = enc_dino(crops); Edf = enc_dino([c[:, ::-1].copy() for c in crops])
        d["E_dino"] = np.concatenate([Ed, Edf])
    out.mkdir(parents=True, exist_ok=True)
    np.savez(f, **d)
    write_json(out / "memo_tau.json", dict(tau_A=tau_A, tau_B=tau_B, tau=min(tau_A, tau_B), n=len(E),
                                           sims_aug_q=np.quantile(sims_aug, [0.05, 0.5]).tolist(),
                                           nn_cross_q=np.quantile(nn, [0.5, 0.99]).tolist() if nn else None))
    return d
