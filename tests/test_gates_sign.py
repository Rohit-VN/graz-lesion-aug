"""PLAN_ROUND2 §6.1: contrast sign and the corrected empty-inpaint keep flag."""
import cv2
import numpy as np

from gla.filters.gates import contrast_stat
from gla.gen.empty import empty_keep

CALIB = dict(contrast_lo=-1.98, contrast_hi=-0.32, contrast_median=-1.23)   # fold-0 real-lesion calibration (round 1)


def _disc(inside: int, bg: int = 100, r: int = 12):
    rng = np.random.default_rng(0)
    img = np.clip(bg + rng.normal(0, 3, (96, 96)), 0, 255).astype(np.uint8)
    m = np.zeros((96, 96), np.uint8); cv2.circle(m, (48, 48), r, 1, -1)
    img[m > 0] = inside
    return img, m.astype(bool)


def test_bright_disc_has_negative_contrast():
    img, m = _disc(160)
    assert contrast_stat(img, m) < 0


def test_corrected_keep_rejects_bright_and_keeps_dark_or_neutral():
    bright, m = _disc(160); dark, _ = _disc(60); neutral, _ = _disc(100)
    assert not empty_keep(contrast_stat(bright, m), CALIB)
    assert empty_keep(contrast_stat(dark, m), CALIB)
    assert empty_keep(contrast_stat(neutral, m), CALIB)
    assert not empty_keep(float("nan"), CALIB)
