"""Bone mask: CLAHE -> multi-Otsu top class -> close -> fill holes -> largest components."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi


def bone_mask(img8: np.ndarray, clahe_clip: float = 2.0, clahe_tile: int = 8, classes: int = 3,
              close_radius_frac: float = 0.005, keep_frac: float = 0.05) -> np.ndarray:
    """Returns a bool mask of bone pixels (same size as img8)."""
    from skimage.filters import threshold_multiotsu
    cl = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_tile, clahe_tile)).apply(img8)
    sm = cv2.GaussianBlur(cl, (0, 0), max(1.0, 0.002 * max(img8.shape)))
    try:
        th = threshold_multiotsu(sm, classes=classes)
        m = sm > th[-1]
    except ValueError:
        m = sm > np.percentile(sm, 70)
    r = max(1, int(round(close_radius_frac * max(img8.shape))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        keep = np.where(sizes >= keep_frac * sizes.max())[0] + 1
        m = np.isin(lab, keep)
    return m


def poly_mask(shape_hw, poly: np.ndarray) -> np.ndarray:
    m = np.zeros(shape_hw, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly)).astype(np.int32).reshape(-1, 1, 2)], 1)
    return m.astype(bool)


def overlap(poly_m: np.ndarray, bone_m: np.ndarray) -> float:
    a = poly_m.sum()
    return float((poly_m & bone_m).sum() / a) if a else 0.0


def bone_native(native8: np.ndarray, mcfg, S: int = 512) -> np.ndarray:
    """Bone mask computed on the CLAHE'd long-side-S image, upsampled (nearest) to native resolution."""
    h, w = native8.shape
    s = S / max(h, w)
    im = cv2.resize(native8, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    c = cv2.createCLAHE(2.0, (8, 8)).apply(im)
    m = bone_mask(c, mcfg.clahe_clip, mcfg.clahe_tile, mcfg.multiotsu_classes, mcfg.close_radius_frac)
    return cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
