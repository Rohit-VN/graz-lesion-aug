"""Contact sheets for human task H3 that need test images (VM only; laptop has no images)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from gla.data import store
from gla.filters.memo import lesion_crop
from gla.utils.config import P

TILE = 180


def _tile(img, box, label, color=(0, 255, 255)):
    c = lesion_crop(img, box, margin=1.0) if img is not None else np.zeros((TILE, TILE), np.uint8)
    t = cv2.cvtColor(cv2.resize(c, (TILE, TILE), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    cv2.putText(t, label[:28], (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return t


def fp_lesion_patient_sheet(cfg, csv: Path) -> Path:
    """One row per top FP (unannotated view of a lesion patient): FP crop | that patient's annotated lesions."""
    tp = pd.read_csv(csv)
    les = store.lesions(cfg); imgs = store.images(cfg).set_index("filestem")
    cache = P(cfg, "cache_dir", f"img{cfg.data.cache_long_side}")
    rows, width = [], 6
    for r in tp.itertuples():
        im = cv2.imread(str(cache / f"{r.filestem}.png"), cv2.IMREAD_GRAYSCALE)
        tiles = [_tile(im, (r.x0, r.y0, r.x1, r.y1), f"FP {r.arm} f{r.fold} {r.conf:.2f}", (0, 0, 255))]
        for q in les[les.patient_id == r.patient_id].head(width - 1).itertuples():
            s = float(imgs.scale1024.loc[q.filestem])
            li = cv2.imread(str(cache / f"{q.filestem}.png"), cv2.IMREAD_GRAYSCALE)
            tiles.append(_tile(li, (q.x0 * s, q.y0 * s, q.x1 * s, q.y1 * s), f"{q.lesion_id} p{q.projection}{q.laterality}"))
        while len(tiles) < width:
            tiles.append(np.zeros_like(tiles[0]))
        rows.append(np.hstack(tiles))
    out = P(cfg, "results_dir", "r2", "r1_fp_lesion_patient_sheet.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows))
    return out
