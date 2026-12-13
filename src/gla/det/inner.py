"""Inner runs and the epoch rule (PLAN_ROUND2 §4.6-3, WP6.6). Training-side data only.

`gla inner-eval`: inner-val predictions of the fold-0 and fold-1 inner S5 runs at checkpoints 10, 20, …, 60 ->
F(e) = inner-val FROC-4 pooled over the two inner vals. `gla inner-decide`: E = 60 (negatives 500 random + 500 hard)
if mean(F50, F60) − mean(F30, F40) ≥ 0.07, else E = 40 -> artifacts/r2/inner/decision.json.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from gla.data import store
from gla.eval.analysis import FoldArm, FoldTruth, pooled_sens
from gla.utils.config import P
from gla.utils.io import write_json
from gla.utils.leak import assert_no_leak

INNER_FOLDS = (0, 1)
CKPTS = (10, 20, 30, 40, 50, 60)
THRESH = 0.07


def inner_truth(cfg, fold: int) -> FoldTruth:
    from gla.data.r2lists import load_r2
    iv = load_r2(cfg, fold, "inner")
    imgs = store.images(cfg).set_index("filestem")
    stems = iv["positives"] + iv["negatives"]
    store.lists(cfg, fold)
    assert_no_leak(fold, imgs.patient_id.loc[stems].values, "inner truth")
    les = store.lesions(cfg)
    les = les[les.filestem.isin(iv["positives"])].copy()
    sc = imgs.scale1024.loc[les.filestem].to_numpy(float)
    for c in ("x0", "y0", "x1", "y1"):
        les[c] = les[c].to_numpy(float) * sc
    return FoldTruth(fold=fold, images=pd.DataFrame(dict(filestem=stems, patient_id=imgs.patient_id.loc[stems].values)),
                     lesions=les[["filestem", "patient_id", "x0", "y0", "x1", "y1"]])


def inner_run_name(fold: int) -> str:
    return f"S5_f{fold}_inner_s0"


def run_inner_eval(cfg) -> dict:
    from gla.det.yolo import predict_checkpoints
    targets = list(cfg.eval.fp_targets_primary)
    truths = [inner_truth(cfg, f) for f in INNER_FOLDS]
    preds = {}
    for f in INNER_FOLDS:
        rd = P(cfg, "runs_dir", inner_run_name(f))
        preds[f] = predict_checkpoints(cfg, rd, f, "inner_val")
    F = {}
    for e in CKPTS:
        if not all(e in preds[f] for f in INNER_FOLDS):
            continue
        fas = [FoldArm.build(pd.read_parquet(preds[f][e]), t) for f, t in zip(INNER_FOLDS, truths)]
        F[e] = float(pooled_sens(fas, truths, [np.ones(len(t.patients)) for t in truths], targets).mean())
    res = dict(F=F, n_lesions=[len(t.lesions) for t in truths], n_images=[len(t.images) for t in truths])
    write_json(P(cfg, "artifacts_dir", "r2", "inner", "inner_eval.json"), res)
    print(json.dumps(res, indent=1))
    return res


def decide_epochs(F: dict) -> dict:
    F = {int(k): float(v) for k, v in F.items()}
    need = (30, 40, 50, 60)
    if not all(e in F for e in need):
        return dict(E=40, n_random=1000, reason=f"missing checkpoints {[e for e in need if e not in F]} -> default E = 40")
    gain = (F[50] + F[60]) / 2 - (F[30] + F[40]) / 2
    if gain >= THRESH:
        return dict(E=60, n_random=500, gain=gain, reason=f"mean(F50,F60) - mean(F30,F40) = {gain:.3f} >= {THRESH}")
    return dict(E=40, n_random=1000, gain=gain, reason=f"mean(F50,F60) - mean(F30,F40) = {gain:.3f} < {THRESH}")


def run_inner_decide(cfg) -> dict:
    ev = json.loads(P(cfg, "artifacts_dir", "r2", "inner", "inner_eval.json").read_text())
    d = decide_epochs(ev["F"])
    d.update(F=ev["F"], rule="4.6-3", negatives="500 random + 500 hard" if d["E"] == 60 else "1000 random + 500 hard",
             note="checkpoints inside a 60-epoch run approximate a 40-epoch run (LR schedule, close_mosaic); accepted",
             time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    write_json(P(cfg, "artifacts_dir", "r2", "inner", "decision.json"), d)
    print(json.dumps(d, indent=1))
    return d
