"""Compositing helpers: feathered composite inside the mask (exact host outside), Poisson copy-paste."""
from __future__ import annotations

import cv2
import numpy as np


def _k(r: int):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def feather_composite(host8: np.ndarray, gen8: np.ndarray, mask: np.ndarray, dil: int = 2, sigma: float = 2.0,
                      clip: int = 6) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    a = cv2.GaussianBlur(cv2.dilate(m, _k(dil)).astype(np.float32), (0, 0), sigma)
    lim = cv2.dilate(m, _k(clip))
    a *= lim.astype(np.float32)
    out = a * gen8.astype(np.float32) + (1 - a) * host8.astype(np.float32)
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    outside = lim == 0
    out[outside] = host8[outside]
    assert np.array_equal(out[outside], host8[outside])
    return out


def poisson_paste(src_patch8: np.ndarray, src_mask: np.ndarray, host8: np.ndarray, center_xy) -> np.ndarray:
    s3, d3 = cv2.merge([src_patch8] * 3), cv2.merge([host8] * 3)
    m = (src_mask > 0).astype(np.uint8) * 255
    out = cv2.seamlessClone(s3, d3, m, (int(center_xy[0]), int(center_xy[1])), cv2.NORMAL_CLONE)
    return out[..., 0]
