"""Round-2 analysis runner (PLAN_ROUND2 §4.5, WP8 `gla analyze2`) and helpers shared with the round-1 exploratory
re-analysis (WP1): sensitivity analyses (a)–(d), between-arm fingerprint at several thresholds, 2-seed WBF ensemble.

Blind rule: `run_analyze2` loads test predictions only through `load_locked_inputs_v2`, which raises without
results/r2/ANALYSIS_LOCK_v2.json.
"""
from __future__ import annotations

import datetime as dt
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from gla.eval.analysis import FoldArm, FoldTruth, fires, fold_threshold, primary_analysis_seeds, to_json
from gla.utils.config import P, repo_path
from gla.utils.io import write_json, write_text
from gla.utils.manifest import git_sha

PRIMARY_FAMILIES = [[("S5", "A1")], [("S5DF", "S9"), ("S5DF", "S5CP")]]   # Q1 (H1) ; Q2 (H2 -> H3)
SECONDARY = [("S5CP", "S9"), ("S9", "S5"), ("S5", "S5COCO"), ("S5MX", "S5CP"), ("S5MX", "S5DF"), ("S5HC", "S5CP"),
             ("A3", "A2"), ("A3", "A1")]
FP_TARGETS_FINGERPRINT = (0.02, 0.05, 0.1)


# ------------------------------------------------------------------------------------------ sensitivity truths
def dominant_patient(truths: list[FoldTruth]) -> int:
    """Patient with the most lesion annotations across folds (the 10-lesion child)."""
    les = pd.concat([t.lesions for t in truths])
    return int(les.groupby("patient_id").size().idxmax())


def sensitivity_truths(truths: list[FoldTruth]) -> dict[str, tuple[list[FoldTruth], dict]]:
    """name -> (truths, hit-rule overrides) for the pre-specified sensitivity analyses (a), (b), (d); (c) is a
    hit-rule change on the unmodified truths."""
    dp = dominant_patient(truths)
    return {
        "a_patient_weighted": ([t.patient_weighted() for t in truths], {}),
        f"b_without_patient_{dp}": ([t.drop_patients([dp]) for t in truths], {}),
        "c_iou0.5_no_centre": (truths, dict(hit_iou=0.5, centre_hit=False)),
        "d_drop_unannotated_lesion_patient_views": ([t.drop_images(t.unannotated_lesion_patient_views()) for t in truths], {}),
    }


def unannotated_view_counts(truths: list[FoldTruth]) -> pd.DataFrame:
    rows = []
    for t in truths:
        lp = set(t.lesions.patient_id)
        im = t.images[t.images.patient_id.isin(lp)]
        rows.append(dict(fold=t.fold, lesion_patients=len(lp), test_images_of_lesion_patients=len(im),
                         annotated_images=int(im.filestem.isin(set(t.lesions.filestem)).sum()),
                         unannotated_images=int((~im.filestem.isin(set(t.lesions.filestem))).sum())))
    return pd.DataFrame(rows)


def fp_split_lesion_patient_views(fa: FoldArm, truth: FoldTruth, thr: float) -> tuple[int, int]:
    """(#FP at conf ≥ thr on unannotated images of lesion patients, #FP on all other images)."""
    un = set(truth.unannotated_lesion_patient_views())
    stems = truth.images.filestem.values
    m = (fa.conf >= thr) & (fa.lesion < 0)
    on_un = np.array([stems[i] in un for i in fa.img[m]], bool)
    return int(on_un.sum()), int((~on_un).sum())


# ------------------------------------------------------------------------------------------- fingerprint
def fingerprint_between_arms(fp_preds: dict, sites: list[pd.DataFrame], thresholds: dict, control: str,
                             targets=FP_TARGETS_FINGERPRINT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """fp_preds: {arm: [preds per fold keyed by site_id]}; thresholds: {arm: {target: [thr per fold]}}.
    Returns (rates: arm, control, target, n_sites, rate) and (pairs: arm_x, arm_y, control, target, x_only, y_only,
    p_mcnemar exact, paired by site)."""
    fire = {}
    rates = []
    for a, pl in fp_preds.items():
        for t in targets:
            f = np.concatenate([fires(p, s, th) for p, s, th in zip(pl, sites, thresholds[a][t])])
            fire[(a, t)] = f
            rates.append(dict(arm=a, control=control, target=t, n_sites=len(f), rate=float(f.mean()) if len(f) else np.nan))
    pairs = []
    for t in targets:
        for x, y in itertools.combinations(sorted(fp_preds), 2):
            fx, fy = fire[(x, t)], fire[(y, t)]
            b10 = int((fx & ~fy).sum()); b01 = int((~fx & fy).sum())
            p = binomtest(b10, b10 + b01, 0.5).pvalue if b10 + b01 else 1.0
            pairs.append(dict(arm_x=x, arm_y=y, control=control, target=t, x_only=b10, y_only=b01, p_mcnemar=float(p)))
    return pd.DataFrame(rates), pd.DataFrame(pairs)


def arm_thresholds(fold_arms: list[FoldArm], truths: list[FoldTruth], targets=FP_TARGETS_FINGERPRINT) -> dict:
    return {t: [fold_threshold(fa, tr, t) for fa, tr in zip(fold_arms, truths)] for t in targets}


def fp_sites(cfg, control: str) -> list[pd.DataFrame] | None:
    """Site tables (site_id, host_patient, box at 1024 scale) for a fingerprint control, per fold."""
    kind = {"empty": "empty_fp", "clean": "empty_fp", "cpnull": "cpnull"}[control]
    out = []
    for f in range(3):
        p = P(cfg, "artifacts_dir", "synth", f"fold{f}", kind, "index.parquet")
        if not p.exists():
            return None
        out.append(pd.read_parquet(p).reset_index(drop=True))
    return out


# --------------------------------------------------------------------------------------------- analyze2
def run_analyze2(cfg, out_dir: Path | None = None, B: int | None = None, n_perm: int | None = None,
                 n_perm_secondary: int | None = None, seed: int = 0, log=print) -> dict:
    from gla.eval.lock import load_locked_inputs_v2
    lock, truths, arm_preds, fp = load_locked_inputs_v2(cfg)        # raises without the v2 lock (blind rule)
    out = Path(out_dir or repo_path("results", "r2")); out.mkdir(parents=True, exist_ok=True)
    ecfg = cfg.eval
    kw = dict(seed=seed, B=B, n_perm=n_perm, n_perm_secondary=n_perm_secondary, log=log)
    res = primary_analysis_seeds(arm_preds, truths, ecfg, sequence=PRIMARY_FAMILIES, contrasts=SECONDARY, **kw)
    for k in ("main", "contrasts", "seeds", "curves", "per_fold"):
        res[k].to_csv(out / f"{k}_v2.csv", index=False)
    write_json(out / "seed_variance_v2.json", res["seed_inflated_ci"])
    # sensitivity analyses (a)-(d): primary families + secondaries, secondary permutation count
    sens = []
    for name, (tr, hit) in sensitivity_truths(truths).items():
        r = primary_analysis_seeds(arm_preds, tr, ecfg, sequence=PRIMARY_FAMILIES, contrasts=SECONDARY, seed=seed, B=B,
                                   n_perm=n_perm_secondary or 2000, n_perm_secondary=n_perm_secondary, **hit)
        sens.append(r["contrasts"].assign(analysis=name))
        r["main"].assign(analysis=name).to_csv(out / f"sensitivity_main_{name}.csv", index=False)
    pd.concat(sens).to_csv(out / "sensitivity_v2.csv", index=False)
    # fingerprint across arms (per seed index), 3 thresholds, 3 controls
    fr, fpairs = [], []
    for control in ("empty", "cpnull", "clean"):
        sites = fp_sites(cfg, control)
        if sites is None:
            log(f"fingerprint {control}: site index missing -> skipped"); continue
        split = {"empty": "fp_empty", "cpnull": "fp_cpnull", "clean": "fp_clean"}[control]
        for s in sorted({s for a in fp for s in fp[a]}):
            pr, th = {}, {}
            for a in fp:
                if s in fp[a] and all(split in d and Path(d[split]).exists() for d in fp[a][s]):
                    pr[a] = [pd.read_parquet(d[split]) for d in fp[a][s]]
                    th[a] = arm_thresholds(res["arms"][a][sorted(fp[a]).index(s)], truths)
            if pr:
                r1, r2 = fingerprint_between_arms(pr, sites, th, control)
                fr.append(r1.assign(seed=s)); fpairs.append(r2.assign(seed=s))
    if fr:
        pd.concat(fr).to_csv(out / "fingerprint_v2.csv", index=False)
        pd.concat(fpairs).to_csv(out / "fingerprint_pairs_v2.csv", index=False)
    # exploratory 2-seed WBF ensemble
    try:
        from gla.data import store
        from gla.eval.ensemble import ensemble_wbf, image_sizes_1024
        sizes = image_sizes_1024(store.images(cfg))
        ens = {a: {0: [ensemble_wbf([v[s][f] for s in sorted(v)], sizes) for f in range(3)]}
               for a, v in arm_preds.items() if len(v) >= 2}
        if ens:
            r = primary_analysis_seeds(ens, truths, ecfg, seed=seed, with_ci=False)
            r["main"].to_csv(out / "ensemble_v2_exploratory.csv", index=False)
    except ImportError as e:
        log(f"ensemble skipped: {e}")
    audit = repo_path("results", "r2", "audit.csv")
    write_json(out / "analyze2_manifest.json", dict(git_sha=git_sha(), lock_time=lock["time_utc"], seed=seed,
                                                    B=B or ecfg.bootstrap_B, n_perm=n_perm or ecfg.permutations,
                                                    arms={a: sorted(v) for a, v in arm_preds.items()},
                                                    missing=lock["missing"], audit_present=audit.exists(),
                                                    finished=dt.datetime.now(dt.timezone.utc).isoformat()))
    write_text(out / "analyze2_results.json", to_json({k: v for k, v in res.items() if k != "arms"}))
    return res
