"""Deterministic seeds from (global_seed, fold, purpose)."""
from __future__ import annotations

import hashlib

import numpy as np


def derive_seed(global_seed: int, fold: int | None, purpose: str) -> int:
    key = f"{global_seed}|{fold}|{purpose}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def rng(global_seed: int, fold: int | None, purpose: str) -> np.random.Generator:
    return np.random.default_rng(derive_seed(global_seed, fold, purpose))
