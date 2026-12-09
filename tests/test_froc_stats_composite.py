import numpy as np
import pandas as pd
import pytest
from gla.eval.froc import match, sens_at_fp
from gla.eval.stats import cluster_weights, holm
from gla.gen.composite import feather_composite


def test_froc_toy():
    gts = pd.DataFrame(dict(filestem=["a", "b"], x0=[10, 10], y0=[10, 10], x1=[20, 20], y1=[20, 20]))
    preds = pd.DataFrame(dict(filestem=["a", "a", "b", "c", "b"],
                              x0=[11, 50, 30, 0, 12], y0=[11, 50, 30, 0, 12], x1=[21, 60, 40, 5, 18], y1=[21, 60, 40, 5, 18],
                              conf=[0.9, 0.8, 0.7, 0.6, 0.5]))
    li = match(preds, gts)
    assert li.tolist() == [0, -1, -1, -1, 1]
    n_img = 4
    w = np.ones(len(preds))
    s, thr = sens_at_fp(preds.conf.values, li, w, np.ones(2), n_img, [0.0, 0.25, 0.5, 0.75, 1.0])
    # FP rates in order: 0 (0.9 TP), .25 (0.8), .5 (0.7), .75 (0.6), .75 (0.5 TP)
    assert s.tolist() == [0.5, 0.5, 0.5, 1.0, 1.0]


def test_bootstrap_identity_weights():
    r = np.random.default_rng(0)
    n = 40
    conf = r.random(n); li = np.where(r.random(n) < 0.3, r.integers(0, 5, n), -1)
    img_pat = r.integers(0, 8, n)
    w = cluster_weights(np.arange(8), None, identity=True)
    pw = np.array([w[p] for p in img_pat])
    s1, _ = sens_at_fp(conf, li, np.ones(n), np.ones(5), 10, [0.1, 0.5, 1])
    s2, _ = sens_at_fp(conf, li, pw, np.ones(5), 10.0, [0.1, 0.5, 1])
    assert np.allclose(s1, s2)
    wb = cluster_weights(np.arange(8), np.random.default_rng(1))
    assert sum(wb.values()) == 8


def test_composite_outside_exact():
    r = np.random.default_rng(0)
    host = r.integers(0, 256, (128, 128), dtype=np.uint8)
    gen = r.integers(0, 256, (128, 128), dtype=np.uint8)
    m = np.zeros((128, 128), np.uint8); m[50:70, 40:80] = 1
    out = feather_composite(host, gen, m)
    import cv2
    lim = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    assert np.array_equal(out[lim == 0], host[lim == 0])
    assert not np.array_equal(out[m > 0], host[m > 0])


def test_holm():
    h = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"] == pytest.approx(0.03) and h["c"] == pytest.approx(0.06) and h["b"] == pytest.approx(0.06)
