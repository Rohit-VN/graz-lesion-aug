"""PLAN_ROUND2 §6.9: harmonised CP blend leaves pixels outside the feathered mask untouched; no model change -> no
change at all."""
import cv2
import numpy as np

from gla.gen.r2extras import feather_alpha, harmonise_blend


def _case(seed=0):
    rng = np.random.default_rng(seed)
    hc = rng.integers(0, 256, (200, 200)).astype(np.uint8)
    m = np.zeros((200, 200), np.uint8); cv2.ellipse(m, (100, 100), (25, 15), 0, 0, 360, 1, -1)
    return hc, m.astype(bool)


def test_outside_feathered_mask_unchanged():
    hc, m = _case()
    den = np.random.default_rng(1).uniform(0, 255, (512, 512)).astype(np.float32)
    rt = np.random.default_rng(2).uniform(0, 255, (512, 512)).astype(np.float32)
    out = harmonise_blend(hc, den, rt, m, dil=3, sigma=2.0)
    a = feather_alpha(m, 3, 2.0)
    assert (a == 0).any() and (a > 0).any()
    assert np.array_equal(out[a == 0], hc[a == 0])
    assert not np.array_equal(out[m], hc[m])          # something changed inside


def test_identity_when_denoised_equals_vae_roundtrip():
    hc, m = _case(3)
    rt = np.random.default_rng(4).uniform(0, 255, (512, 512)).astype(np.float32)
    out = harmonise_blend(hc, rt.copy(), rt, m, dil=3, sigma=2.0)
    assert np.array_equal(out, hc)


def test_cpnull_paste_changes_only_near_site():
    from gla.gen.r2extras import cpnull_one, ellipse_in_box
    yy, xx = np.mgrid[0:300, 0:200]
    host = (60 + 120 * (np.abs(xx - 100) < 50)).astype(np.uint8)       # bright vertical "bone" band
    donor = (60 + 120 * (np.abs(xx - 100) < 60) + (yy % 7)).astype(np.uint8)
    poly = ellipse_in_box(90, 140, 110, 160)
    out, ov = cpnull_one(host, donor, poly, bone_min=0.5)
    assert out is not None and ov >= 0.5
    far = np.ones_like(host, bool); far[120:180, 70:130] = False
    assert np.array_equal(out[far], host[far])
