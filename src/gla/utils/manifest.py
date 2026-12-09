"""Run manifests (git SHA, config hash, input hashes, seed, GPU, times, units)."""
from __future__ import annotations

import os
import platform
import subprocess
import time
from pathlib import Path

from .config import REPO, config_hash
from .io import write_json


def git_sha() -> str:
    f = REPO / "GIT_SHA"
    if f.exists():
        return f.read_text().strip()
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"


def gpu_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class Manifest:
    def __init__(self, out_dir: Path, step: str, cfg, fold=None, seed=None, inputs: dict | None = None, units: dict | None = None):
        self.out_dir = Path(out_dir)
        self.d = dict(step=step, fold=fold, seed=seed, git_sha=git_sha(), config_hash=config_hash(cfg),
                      inputs=inputs or {}, units=units or {}, host=platform.node(), gpu=gpu_name(),
                      start=time.strftime("%Y-%m-%dT%H:%M:%S%z"), pid=os.getpid())
        self._t0 = time.time()

    def add(self, **kw):
        self.d.update(kw)
        return self

    def write(self, name: str = "manifest.json"):
        self.d["end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.d["minutes"] = round((time.time() - self._t0) / 60, 2)
        write_json(self.out_dir / name, self.d)
