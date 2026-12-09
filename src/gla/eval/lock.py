"""G5 analysis lock + locked input loading + F6 runner (laptop side, on the mirror: GLA_PATHS=configs/paths_mirror.yaml).

Blind rule: test predictions may exist before the lock, but nothing here computes a test metric unless
results/ANALYSIS_LOCK exists and the hashes of the locked prediction files still match.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from gla.data import store
from gla.eval.analysis import FoldArm, FoldTruth, fingerprint, fold_threshold, primary_analysis, to_json
from gla.utils.config import P, repo_path
from gla.utils.io import file_sha, write_json, write_text
from gla.utils.leak import assert_only_test, load_folds
from gla.utils.manifest import git_sha

LOCK = repo_path("results", "ANALYSIS_LOCK")
CORE_ARMS = ("A0", "A1", "A2", "A3")


def _t0() -> dt.datetime:
    return dt.datetime.fromisoformat(repo_path("results", "T0.txt").read_text().strip()).astimezone(dt.timezone.utc)


def run_names(queue_file: str, optional: bool = False) -> list[tuple[str, int, str]]:
    q = OmegaConf.load(queue_file)
    jobs = list(q.jobs) + (list(q.get("optional_jobs", [])) if optional else [])
    return [(j.arm, int(j.fold), f"{j.arm}_f{j.fold}_s{j.seed}") for j in jobs]


def run_status(cfg, queue_file: str) -> tuple[list, list, list]:
    done, missing, opt_done = [], [], []
    for arm, fold, name in run_names(queue_file):
        d = P(cfg, "preds_dir", name)
        (done if (d / "DONE").exists() and (d / "test.parquet").exists() else missing).append(name)
    core = set(n for *_, n in run_names(queue_file))
    for arm, fold, name in run_names(queue_file, optional=True):
        d = P(cfg, "preds_dir", name)
        if name not in core and (d / "DONE").exists() and (d / "test.parquet").exists():
            opt_done.append(name)
    return done, missing, opt_done


def try_lock(cfg, queue_file: str = "configs/queue_overnight.yaml", now: dt.datetime | None = None,
             deadline_h: float = 22.0) -> dict | None:
    """G5: lock when all core jobs are DONE (preds synced), or at T0 + deadline_h with whatever is DONE."""
    if LOCK.exists():
        return json.loads(LOCK.read_text())
    now = now or dt.datetime.now(dt.timezone.utc)
    done, missing, opt_done = run_status(cfg, queue_file)
    hours = (now - _t0()).total_seconds() / 3600
    if missing and hours < deadline_h:
        return None
    runs = {}
    for name in done + opt_done:
        d = P(cfg, "preds_dir", name)
        runs[name] = {f.name: file_sha(f, 64) for f in sorted(d.glob("*.parquet"))}
    lock = dict(time_utc=now.strftime("%Y-%m-%dT%H:%MZ"), hours_since_t0=round(hours, 2), git_sha=git_sha(),
                reason="all core runs DONE" if not missing else f"deadline T0+{deadline_h}h", runs=runs,
                missing=missing, optional_included=opt_done)
    write_json(LOCK, lock)
    return lock


def _truth(cfg, fold: int) -> FoldTruth:
    L = store.lists(cfg, fold)
    imgs = store.images(cfg).set_index("filestem")
    test = L["test"]
    assert_only_test(fold, imgs.patient_id.loc[test].values, "analysis truth")
    les = store.test_lesions(cfg, fold).copy()
    sc = imgs.scale1024.loc[les.filestem].to_numpy(float)
    for c in ("x0", "y0", "x1", "y1"):
        les[c] = les[c].to_numpy(float) * sc
    return FoldTruth(fold=fold, images=pd.DataFrame(dict(filestem=test, patient_id=imgs.patient_id.loc[test].values)),
                     lesions=les[["filestem", "patient_id", "x0", "y0", "x1", "y1"]])


def load_locked_inputs(cfg, arms=CORE_ARMS):
    if not LOCK.exists():
        raise PermissionError("results/ANALYSIS_LOCK missing: no test metric before the lock (blind rule)")
    lock = json.loads(LOCK.read_text())
    load_folds(P(cfg, "cache_dir", "splits", "folds.parquet"))
    truths = [_truth(cfg, f) for f in range(3)]
    arm_preds, fp = {}, {}
    for a in arms:
        names = [f"{a}_f{f}_s0" for f in range(3)]
        if not all(n in lock["runs"] for n in names):
            print(f"arm {a}: incomplete at lock ({[n for n in names if n not in lock['runs']]}) -> excluded")
            continue
        ps = []
        for n in names:
            f = P(cfg, "preds_dir", n, "test.parquet")
            if file_sha(f, 64) != lock["runs"][n]["test.parquet"]:
                raise RuntimeError(f"{f} changed after the lock")
            ps.append(pd.read_parquet(f))
        arm_preds[a] = ps
        fp[a] = [(P(cfg, "preds_dir", n, "fp_empty.parquet"), P(cfg, "preds_dir", n, "fp_clean.parquet")) for n in names]
    return lock, truths, arm_preds, fp


def run_f6(cfg, out_dir: Path | None = None, B: int | None = None, n_perm: int | None = None, seed: int = 0) -> dict:
    out_dir = Path(out_dir or repo_path("results"))
    lock, truths, arm_preds, fp = load_locked_inputs(cfg, arms=CORE_ARMS + ("A7",))
    res = primary_analysis(arm_preds, truths, cfg.eval, seed=seed, B=B, n_perm=n_perm)
    res["main"].to_csv(out_dir / "main_table.csv", index=False)
    res["contrasts"].to_csv(out_dir / "contrasts.csv", index=False)
    res["curves"].to_csv(out_dir / "froc_curves.csv", index=False)
    # fingerprint at each fold's 0.05 FP/image operating point
    fps = []
    for a, files in fp.items():
        sites = []; e = []; c = []; thr = []
        for f, (fe, fc) in enumerate(files):
            idx_p = P(cfg, "artifacts_dir", "synth", f"fold{f}", "empty_fp", "index.parquet")
            if not (fe.exists() and fc.exists() and idx_p.exists()):
                break
            st = pd.read_parquet(idx_p)
            if "keep" in st.columns:
                st = st[st.keep]
            sites.append(st.reset_index(drop=True)); e.append(pd.read_parquet(fe)); c.append(pd.read_parquet(fc))
            thr.append(fold_threshold(res["arms"][a][f], truths[f], 0.05))
        if len(sites) == 3:
            fps.append(dict(arm=a, **fingerprint(e, c, sites, thr, seed=seed)))
    pd.DataFrame(fps).to_csv(out_dir / "fingerprint.csv", index=False)
    write_json(out_dir / "f6_manifest.json", dict(git_sha=git_sha(), lock_time=lock["time_utc"], seed=seed,
                                                    B=B or cfg.eval.bootstrap_B, n_perm=n_perm or cfg.eval.permutations,
                                                    arms=list(arm_preds), missing=lock["missing"],
                                                    finished=dt.datetime.now(dt.timezone.utc).isoformat()))
    write_text(out_dir / "f6_results.json", to_json(res))
    return res
