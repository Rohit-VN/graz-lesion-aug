"""Lesion matching and weighted FROC (supports patient-cluster bootstrap weights)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _iou(b, B):
    ix = np.clip(np.minimum(b[2], B[:, 2]) - np.maximum(b[0], B[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[3], B[:, 3]) - np.maximum(b[1], B[:, 1]), 0, None)
    inter = ix * iy
    ua = (b[2] - b[0]) * (b[3] - b[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter
    return np.where(ua > 0, inter / np.maximum(ua, 1e-12), 0.0)


def match(preds: pd.DataFrame, gts: pd.DataFrame, hit_iou: float = 0.3, centre_hit: bool = True) -> np.ndarray:
    """preds: filestem,x0,y0,x1,y1,conf ; gts: filestem,x0,y0,x1,y1 (row order = lesion index).
    Returns lesion_idx per prediction (-1 = false positive). Same coordinate system required."""
    out = np.full(len(preds), -1, dtype=np.int64)
    if len(preds) == 0 or len(gts) == 0:
        return out
    g = gts.reset_index(drop=True)
    gi = {s: idx.values for s, idx in g.groupby("filestem").groups.items()} if len(g) else {}
    P = preds[["x0", "y0", "x1", "y1"]].to_numpy(float)
    G = g[["x0", "y0", "x1", "y1"]].to_numpy(float)
    for k, s in enumerate(preds.filestem.values):
        idx = gi.get(s)
        if idx is None:
            continue
        idx = np.asarray(idx)
        Gs = G[idx]
        iou = _iou(P[k], Gs)
        ok = iou >= hit_iou
        if centre_hit:
            cx, cy = (P[k, 0] + P[k, 2]) / 2, (P[k, 1] + P[k, 3]) / 2
            ok |= (Gs[:, 0] <= cx) & (cx <= Gs[:, 2]) & (Gs[:, 1] <= cy) & (cy <= Gs[:, 3])
        if ok.any():
            cand = np.where(ok)[0]
            out[k] = idx[cand[np.argmax(iou[cand])]]
    return out


def first_hit_index(conf, lesion_idx, n_les):
    order = np.argsort(-conf, kind="stable")
    li = lesion_idx[order]
    first = np.full(n_les, np.iinfo(np.int64).max)
    tp = np.where(li >= 0)[0]
    u, idx = np.unique(li[tp], return_index=True)
    first[u] = tp[idx]
    return order, first


def sens_at_fp(conf, lesion_idx, pred_w, les_w, n_img_w, targets):
    """Weighted sensitivity at FP/image targets. conf, lesion_idx (-1=FP), pred_w = weight of each
    prediction's image; les_w = lesion weights; n_img_w = weighted image count. Returns (sens, thresholds)."""
    conf = np.asarray(conf, float); lesion_idx = np.asarray(lesion_idx); pred_w = np.asarray(pred_w, float)
    les_w = np.asarray(les_w, float)
    order, first = first_hit_index(conf, lesion_idx, len(les_w))
    c = conf[order]
    fp = (lesion_idx[order] < 0) * pred_w[order]
    fp_rate = np.cumsum(fp) / max(n_img_w, 1e-12)
    last_of_tie = np.r_[c[1:] != c[:-1], True] if len(c) else np.array([], bool)
    sens, thr = [], []
    for t in targets:
        ok = np.where(last_of_tie & (fp_rate <= t))[0]
        k = ok.max() if ok.size else -1
        sens.append(float((les_w * (first <= k)).sum() / max(les_w.sum(), 1e-12)))
        thr.append(float(c[k]) if k >= 0 else np.inf)
    return np.array(sens), np.array(thr)


def detected_weight(conf, lesion_idx, pred_w, les_w, n_img_w, targets):
    """Numerator form for pooling across folds: returns (detected lesion weight per target, total lesion weight)."""
    s, _ = sens_at_fp(conf, lesion_idx, pred_w, les_w, n_img_w, targets)
    tot = float(np.asarray(les_w, float).sum())
    return s * tot, tot
