"""Exploratory 2-seed ensemble per arm (PLAN_ROUND2 §4.5 / WP2.6): weighted boxes fusion over the seeds' boxes.

Uses `ensemble-boxes` (MIT, ZFTurbo). Boxes are normalised by the image W, H at the 1024 prediction scale
(images.parquet native size × scale1024) and de-normalised after fusion; at most `max_det` boxes per image are kept.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ensemble_wbf(preds_list: list[pd.DataFrame], sizes: pd.DataFrame, iou_thr: float = 0.55,
                 skip_box_thr: float = 0.001, max_det: int = 30) -> pd.DataFrame:
    """preds_list: per seed, columns key|filestem, x0, y0, x1, y1, conf (1024 scale).
    sizes: columns filestem, W, H (1024-scale image size). Returns fused predictions with column `key`."""
    from ensemble_boxes import weighted_boxes_fusion
    ps = [p.rename(columns={"filestem": "key"}) for p in preds_list]
    sz = sizes.set_index("filestem")
    keys = sorted(set().union(*[set(p.key) for p in ps])) if ps else []
    groups = [dict(tuple(p.groupby("key"))) for p in ps]
    rows = []
    for k in keys:
        W, H = float(sz.at[k, "W"]), float(sz.at[k, "H"])
        boxes, scores, labels = [], [], []
        for g in groups:
            d = g.get(k)
            if d is None or len(d) == 0:
                boxes.append(np.zeros((0, 4))); scores.append(np.zeros(0)); labels.append(np.zeros(0)); continue
            b = d[["x0", "y0", "x1", "y1"]].to_numpy(float) / np.array([W, H, W, H])
            boxes.append(np.clip(b, 0, 1)); scores.append(d.conf.to_numpy(float)); labels.append(np.zeros(len(d)))
        if sum(len(s) for s in scores) == 0:
            continue
        fb, fs, _ = weighted_boxes_fusion(boxes, scores, labels, iou_thr=iou_thr, skip_box_thr=skip_box_thr)
        order = np.argsort(-fs, kind="stable")[:max_det]
        for i in order:
            x0, y0, x1, y1 = fb[i] * np.array([W, H, W, H])
            rows.append((k, float(x0), float(y0), float(x1), float(y1), float(fs[i])))
    return pd.DataFrame(rows, columns=["key", "x0", "y0", "x1", "y1", "conf"])


def image_sizes_1024(images: pd.DataFrame) -> pd.DataFrame:
    """filestem, W, H at the 1024 cache scale from images.parquet (native_w/h × scale1024, rounded like resize_long)."""
    W = np.round(images.native_w.to_numpy(float) * images.scale1024.to_numpy(float))
    H = np.round(images.native_h.to_numpy(float) * images.scale1024.to_numpy(float))
    return pd.DataFrame(dict(filestem=images.filestem.values, W=W, H=H))
