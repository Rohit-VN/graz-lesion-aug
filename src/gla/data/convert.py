"""16-bit -> 8-bit (0.5-99.5 percentile window); native 8-bit copies + long-side-1024 cache."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def to8bit(img16: np.ndarray, p=(0.5, 99.5)) -> np.ndarray:
    lo, hi = np.percentile(img16, p)
    x = (img16.astype(np.float32) - lo) / max(float(hi - lo), 1.0)
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def resize_long(img: np.ndarray, S: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = S / max(h, w)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp), s


def _one(args):
    src, dst_native, dst_cache, S, p = args[:5]
    want_native = args[5] if len(args) > 5 else True
    from gla.utils.io import write_png
    out = {"filestem": Path(src).stem}
    if not want_native and Path(dst_cache).exists():
        h, w = cv2.imread(src, cv2.IMREAD_UNCHANGED).shape[:2] if Path(src).exists() else (0, 0)
        out.update(native_h=h, native_w=w, scale1024=S / max(h, w) if h else np.nan, bitdepth=-1, skipped=True)
        return out
    if Path(dst_native).exists() and Path(dst_cache).exists():
        im = cv2.imread(dst_native, cv2.IMREAD_GRAYSCALE)
        h, w = im.shape
        out.update(native_h=h, native_w=w, scale1024=S / max(h, w), bitdepth=-1, skipped=True)
        return out
    im = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    if im is None:
        out.update(error="unreadable")
        return out
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    bd = 16 if im.dtype == np.uint16 else 8
    im8 = to8bit(im, p) if bd == 16 else im
    if want_native:
        write_png(Path(dst_native), im8)
    c, s = resize_long(im8, S)
    write_png(Path(dst_cache), c)
    out.update(native_h=im8.shape[0], native_w=im8.shape[1], scale1024=s, bitdepth=bd, skipped=False)
    return out


def convert_all(images_dir: Path, stems: list[str], native_dir: Path, cache_dir: Path, S: int = 1024,
                p=(0.5, 99.5), workers: int | None = None, native_stems: set | None = None) -> pd.DataFrame:
    """img1024 for every stem; native 8-bit copies only for `native_stems` (None = all, round-1 behaviour)."""
    native_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(images_dir / f"{s}.png"), str(native_dir / f"{s}.png"), str(cache_dir / f"{s}.png"), S, tuple(p),
             native_stems is None or s in native_stems) for s in stems]
    workers = workers or os.cpu_count() or 2
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_one, jobs, chunksize=32))
    return pd.DataFrame(res)
