"""Atomic writes, hashing, small IO helpers."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def _atomic(path: Path, write_fn, suffix: str = "") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=suffix)
    os.close(fd)
    try:
        write_fn(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def write_text(path: Path, text: str) -> None:
    def w(t):
        Path(t).write_text(text)
    _atomic(path, w)


def write_json(path: Path, obj) -> None:
    write_text(path, json.dumps(obj, indent=2, sort_keys=True, default=str))


def write_parquet(path: Path, df) -> None:
    _atomic(path, lambda t: df.to_parquet(t, index=False), suffix=".parquet")


def write_png(path: Path, img: np.ndarray) -> None:
    import cv2
    assert img.dtype == np.uint8 and img.ndim == 2, (img.dtype, img.shape)

    def w(t):
        ok = cv2.imwrite(t, img)
        if not ok:
            raise IOError(f"cv2.imwrite failed: {path}")
    _atomic(path, w, suffix=".png")


def file_sha(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def list_sha(items) -> str:
    return hashlib.sha256("\n".join(map(str, items)).encode()).hexdigest()[:16]
