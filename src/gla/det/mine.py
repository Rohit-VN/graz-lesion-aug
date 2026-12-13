"""Hard-negative mining (PLAN_ROUND2 WP3.2): round-1 A1_f{f}_s0 predicts the training-fold mining pool (imgsz 1024,
conf 0.001, max_det 30); each image is scored by its max box confidence; the ranking (top 600 kept, so exclusions can
be replaced from ranks 501+) and a contact sheet of the top 50 (crops of 3× the top box) are written to
artifacts/r2/mine/fold{f}/. Training-side only (the pool has no test patient and no lesion-bearing patient)."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd

from gla.data import store
from gla.utils.config import P
from gla.utils.io import file_sha, write_json, write_parquet
from gla.utils.leak import assert_no_leak

N_KEEP = 600


def rank_pool(preds: pd.DataFrame, pool: list[str], n_keep: int = N_KEEP) -> pd.DataFrame:
    """Max confidence per pool image (0 if no box), descending; ties broken by filestem for determinism."""
    mx = preds.groupby("key").conf.max() if len(preds) else pd.Series(dtype=float)
    top = preds.sort_values("conf", ascending=False).drop_duplicates("key").set_index("key") if len(preds) else None
    df = pd.DataFrame(dict(filestem=pool))
    df["score"] = df.filestem.map(mx).fillna(0.0).astype(float)
    df = df.sort_values(["score", "filestem"], ascending=[False, True]).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    df = df.head(n_keep).copy()
    for c in ("x0", "y0", "x1", "y1"):
        df[c] = df.filestem.map(top[c]) if top is not None else np.nan
    return df


def contact_sheet(ranking: pd.DataFrame, cache_dir, out_png, n: int = 50, tile: int = 160) -> None:
    tiles = []
    for r in ranking.head(n).itertuples():
        im = cv2.imread(str(cache_dir / f"{r.filestem}.png"), cv2.IMREAD_GRAYSCALE)
        if im is None or not np.isfinite(r.x0):
            t = np.zeros((tile, tile), np.uint8)
        else:
            cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            side = max(24, 3 * max(r.x1 - r.x0, r.y1 - r.y0))
            x0 = int(max(0, cx - side / 2)); y0 = int(max(0, cy - side / 2))
            c = im[y0:int(y0 + side), x0:int(x0 + side)]
            t = cv2.resize(c, (tile, tile), interpolation=cv2.INTER_CUBIC) if c.size else np.zeros((tile, tile), np.uint8)
        t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
        cv2.putText(t, f"#{r.rank} {r.score:.2f}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(t, r.filestem[:22], (3, tile - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % 10:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out_png), np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)]))


def run_mine(cfg, fold: int, force: bool = False) -> dict:
    from gla.data.r2lists import load_r2
    from gla.det.yolo import predict_split
    out = P(cfg, "artifacts_dir", "r2", "mine", f"fold{fold}")
    if (out / "ranking.parquet").exists() and not force:
        print(f"mine f{fold} DONE, skip"); return json.loads((out / "mine.json").read_text())
    run = P(cfg, "runs_dir", f"A1_f{fold}_s0")
    w = run / "weights" / "last.pt"
    pool = load_r2(cfg, fold, "mine_pool")["pool"]
    imgs = store.images(cfg).set_index("filestem")
    store.lists(cfg, fold)
    assert_no_leak(fold, imgs.patient_id.loc[pool].values, "mine pool")
    les_p = set(store.lesions(cfg).patient_id)
    assert not any(int(imgs.patient_id.loc[s]) in les_p for s in pool), "lesion-patient image in the mining pool"
    pq = predict_split(cfg, run, fold, "mine_pool", out_dir=out / "preds")
    rk = rank_pool(pd.read_parquet(pq), pool)
    write_parquet(out / "ranking.parquet", rk)
    contact_sheet(rk, P(cfg, "cache_dir", f"img{cfg.data.cache_long_side}"), out / f"hn_top50_f{fold}.png")
    info = dict(fold=fold, model=str(w), model_sha=file_sha(w, 64), n_pool=len(pool), top500_min_score=float(rk.score.iloc[499]),
                top_score=float(rk.score.iloc[0]))
    write_json(out / "mine.json", info)
    return info
