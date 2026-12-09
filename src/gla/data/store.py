"""Shared loaders for meta tables and fold lists (paths from cfg)."""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from gla.utils.config import P
from gla.utils.leak import load_folds


def images(cfg) -> pd.DataFrame:
    return pd.read_parquet(P(cfg, "cache_dir", "meta", "images.parquet"))


def lesions(cfg) -> pd.DataFrame:
    return pd.read_parquet(P(cfg, "cache_dir", "meta", "lesions.parquet"))


def folds(cfg) -> pd.DataFrame:
    f = P(cfg, "cache_dir", "splits", "folds.parquet")
    load_folds(f)
    return pd.read_parquet(f)


def lists(cfg, fold: int) -> dict:
    folds(cfg)  # registers folds for the leak guard
    return json.loads(P(cfg, "cache_dir", "splits", f"fold{fold}.json").read_text())


def train_lesions(cfg, fold: int) -> pd.DataFrame:
    L = lists(cfg, fold)
    les = lesions(cfg)
    return les[les.filestem.isin(L["positives"])].reset_index(drop=True)


def test_lesions(cfg, fold: int) -> pd.DataFrame:
    L = lists(cfg, fold)
    les = lesions(cfg)
    return les[les.filestem.isin(L["test"])].reset_index(drop=True)
