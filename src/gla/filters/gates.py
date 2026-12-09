"""Label-integrity gates on native composites (thresholds calibrated on training-fold real lesions only).
G-change, G-contrast, G-box (label = box of changed region), G-bone, G-outside (assert). Memorisation: memo.py."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi


def _k(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def contrast_stat(img8: np.ndarray, mask: np.ndarray) -> float:
    """c = (median(ring) - median(inside)) / (IQR(ring) + 1); ring = dil(mask,k) minus dil(mask,2), k = 0.5 eq. radius (>=4)."""
    m = mask.astype(np.uint8)
    a = m.sum()
    if a == 0:
        return float("nan")
    k = max(4.0, 0.5 * np.sqrt(a / np.pi))
    ring = (cv2.dilate(m, _k(k)) > 0) & ~(cv2.dilate(m, _k(2)) > 0)
    ins = img8[m > 0]; rg = img8[ring]
    if rg.size < 5:
        return float("nan")
    q75, q25 = np.percentile(rg, [75, 25])
    return float((np.median(rg) - np.median(ins)) / (q75 - q25 + 1.0))


def seam_score(img8: np.ndarray, host8: np.ndarray, mask: np.ndarray) -> float:
    """Mean gradient magnitude on a 2-px ring at the mask boundary, normalised by the host's gradient magnitude there."""
    m = mask.astype(np.uint8)
    ring = (cv2.dilate(m, _k(1)) > 0) & ~(cv2.erode(m, _k(1)) > 0)
    def g(x):
        x = x.astype(np.float32)
        return np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3))
    gi, gh = g(img8)[ring], g(host8)[ring]
    return float(gi.mean() / (gh.mean() + 1.0)) if ring.any() else float("nan")


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


@dataclass
class GateResult:
    r_in: float
    contrast: float
    box: tuple
    box_iou: float
    bone_overlap: float
    outside_max: int
    seam: float
    p_change: bool = False
    p_contrast: bool = False
    p_box: bool = False
    p_bone: bool = False
    passed: bool = False

    def dict(self):
        d = asdict(self); d["box"] = list(map(float, self.box)); return d


def evaluate(comp8: np.ndarray, host8: np.ndarray, mask: np.ndarray, bone: np.ndarray, calib: dict, gc) -> GateResult:
    """comp8/host8/mask/bone: native-resolution arrays (crops allowed, same frame). calib: contrast_lo/hi, tau_bone."""
    m = mask > 0
    D = np.abs(comp8.astype(np.int16) - host8.astype(np.int16))
    outside = ~(cv2.dilate(m.astype(np.uint8), _k(6)) > 0)
    omax = int(D[outside].max()) if outside.any() else 0
    ch = D > gc.change_delta
    r_in = float(ch[m].mean()) if m.any() else 0.0
    c = contrast_stat(comp8, m)
    reg = ch & (cv2.dilate(m.astype(np.uint8), _k(2)) > 0)
    lab, n = ndi.label(reg)
    ys, xs = np.where(m)
    mbox = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
    if n:
        sizes = ndi.sum(reg, lab, range(1, n + 1))
        big = lab == (int(np.argmax(sizes)) + 1)
        big = ndi.binary_fill_holes(big)
        by, bx = np.where(big)
        box = (float(bx.min()), float(by.min()), float(bx.max() + 1), float(by.max() + 1))
        bov = float((big & bone).sum() / max(1, big.sum()))
    else:
        box, bov = mbox, 0.0
    iou = box_iou(box, mbox)
    r = GateResult(r_in=r_in, contrast=c, box=box, box_iou=iou, bone_overlap=bov, outside_max=omax,
                   seam=seam_score(comp8, host8, m))
    r.p_change = r_in >= gc.change_ratio_min
    r.p_contrast = bool(np.isfinite(c) and calib["contrast_lo"] <= c <= calib["contrast_hi"])
    r.p_box = iou >= gc.box_iou_min
    r.p_bone = bov >= calib["tau_bone"]
    r.passed = r.p_change and r.p_contrast and r.p_box and r.p_bone and omax == 0
    return r


def calibrate(cfg, fold: int, force: bool = False) -> dict:
    """Training-fold real-lesion calibration: contrast P5/P50/P95, tau_bone (from placement.json)."""
    import json
    from gla.data import store
    from gla.masks.bone import poly_mask
    from gla.utils.config import P
    from gla.utils.io import write_json
    from gla.utils.leak import assert_no_leak
    out = P(cfg, "artifacts_dir", "sites", f"fold{fold}", "calib.json")
    if out.exists() and not force:
        return json.loads(out.read_text())
    les = store.train_lesions(cfg, fold)
    assert_no_leak(fold, les.patient_id.values, "calibrate")
    nd = P(cfg, "cache_dir", "native8")
    cs = []
    for r in les.itertuples():
        im = cv2.imread(str(nd / f"{r.filestem}.png"), cv2.IMREAD_GRAYSCALE)
        cs.append(contrast_stat(im, poly_mask(im.shape, json.loads(r.poly))))
    cs = np.array([c for c in cs if np.isfinite(c)])
    q = cfg.gates.contrast_quantiles
    pl = json.loads(P(cfg, "artifacts_dir", "sites", f"fold{fold}", "placement.json").read_text())
    d = dict(contrast_lo=float(np.quantile(cs, q[0])), contrast_hi=float(np.quantile(cs, q[1])),
             contrast_median=float(np.median(cs)), contrast_q25=float(np.quantile(cs, 0.25)),
             contrast_q75=float(np.quantile(cs, 0.75)), contrast_real=cs.round(4).tolist(), tau_bone=pl["tau_bone"])
    write_json(out, d)
    return d
