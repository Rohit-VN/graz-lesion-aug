"""Config loading: configs/default.yaml + paths file ($GLA_PATHS)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

REPO = Path(__file__).resolve().parents[3]


def repo_path(*p: str) -> Path:
    return REPO.joinpath(*p)


def load_config(overrides: list[str] | None = None) -> DictConfig:
    cfg = OmegaConf.load(repo_path("configs", "default.yaml"))
    paths_file = os.environ.get("GLA_PATHS", "configs/paths_auto.yaml")
    pf = Path(paths_file)
    if not pf.is_absolute():
        pf = repo_path(paths_file)
    cfg.paths = OmegaConf.load(pf)
    cfg.arms = OmegaConf.load(repo_path("configs", "arms.yaml"))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg


def config_hash(cfg: DictConfig) -> str:
    d = OmegaConf.to_container(cfg, resolve=False)
    d.pop("paths", None)
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def root(cfg: DictConfig) -> Path:
    return Path(cfg.paths.vm_root)


def P(cfg: DictConfig, key: str, *sub: str) -> Path:
    """Path helper: P(cfg, 'cache_dir', 'meta', 'images.parquet')."""
    return Path(cfg.paths[key]).joinpath(*sub)
