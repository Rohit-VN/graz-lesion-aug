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
             deadline_h: float = 22.0, require_post_done: bool = True) -> dict | None:
    """G5: lock when all core jobs are DONE (preds synced), or at T0 + deadline_h with whatever is DONE."""
    if LOCK.exists():
        return json.loads(LOCK.read_text())
    now = now or dt.datetime.now(dt.timezone.utc)
    done, missing, opt_done = run_status(cfg, queue_file)
    hours = (now - _t0()).total_seconds() / 3600
    if missing and hours < deadline_h:
        return None
    # DEVIATIONS #1: also wait for the on-VM post-queue chain (empty pools -> fp_empty re-prediction, judge, optional
    # A7) unless the deadline is reached; its marker is synced from /content/gla/logs/POST_DONE.
    if require_post_done and not P(cfg, "logs_dir", "POST_DONE").exists() and hours < deadline_h:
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
    # fingerprint at each fold's 0.05 FP/image operating point.
    # subset "all" (primary; 7-day plan P11.8) = every fingerprint site; "keep_prespecified" = the keep flag written
    # by gla empty (contrast <= real median). Real-lesion contrast is negative in this dataset, so that flag selects
    # the MOST lesion-like empty fills (sign error, DEVIATIONS #2) -> reported for transparency only.
    fps = []
    for a, files in fp.items():
        for subset in ("all", "keep_prespecified"):
            sites = []; e = []; c = []; thr = []
            for f, (fe, fc) in enumerate(files):
                idx_p = P(cfg, "artifacts_dir", "synth", f"fold{f}", "empty_fp", "index.parquet")
                if not (fe.exists() and fc.exists() and idx_p.exists()):
                    break
                st = pd.read_parquet(idx_p)
                if subset == "keep_prespecified" and "keep" in st.columns:
                    st = st[st.keep]
                sites.append(st.reset_index(drop=True)); e.append(pd.read_parquet(fe)); c.append(pd.read_parquet(fc))
                thr.append(fold_threshold(res["arms"][a][f], truths[f], 0.05))
            if len(sites) == 3:
                fps.append(dict(arm=a, subset=subset, **fingerprint(e, c, sites, thr, seed=seed)))
    pd.DataFrame(fps).to_csv(out_dir / "fingerprint.csv", index=False)
    if "A0" in res["arms"]:
        detector_as_judge(cfg, res["arms"]["A0"], truths).to_csv(out_dir / "detector_as_judge.csv", index=False)
    write_json(out_dir / "f6_manifest.json", dict(git_sha=git_sha(), lock_time=lock["time_utc"], seed=seed,
                                                    B=B or cfg.eval.bootstrap_B, n_perm=n_perm or cfg.eval.permutations,
                                                    arms=list(arm_preds), missing=lock["missing"],
                                                    finished=dt.datetime.now(dt.timezone.utc).isoformat()))
    write_text(out_dir / "f6_results.json", to_json(res))
    return res


def detector_as_judge(cfg, a0_arms: list[FoldArm], truths: list[FoldTruth]) -> pd.DataFrame:
    """Post-lock diagnostic (never used for filtering): A0 fold-f max confidence inside each accepted synthetic box
    (preds on synth_diff) vs A0 max confidence on each real test-fold lesion (0 if never hit)."""
    from sklearn.metrics import roc_auc_score
    from gla.eval.froc import match
    rows = []
    for f, (fa, tr) in enumerate(zip(a0_arms, truths)):
        pf = P(cfg, "preds_dir", f"A0_f{f}_s0", "synth_diff.parquet")
        ip = P(cfg, "artifacts_dir", "synth", f"fold{f}", "diff", "index.parquet")
        if not (pf.exists() and ip.exists()):
            continue
        idx = pd.read_parquet(ip).reset_index(drop=True)
        pr = pd.read_parquet(pf).rename(columns={"key": "filestem"})
        gt = idx.rename(columns={"site_id": "filestem"})[["filestem", "x0", "y0", "x1", "y1"]]
        li = match(pr, gt, cfg.eval.hit_iou, cfg.eval.centre_hit)
        syn = np.zeros(len(idx)); np.maximum.at(syn, li[li >= 0], pr.conf.to_numpy()[li >= 0])
        real = np.zeros(len(tr.lesions)); m = fa.lesion >= 0
        np.maximum.at(real, fa.lesion[m], fa.conf[m])
        y = np.r_[np.ones(len(real)), np.zeros(len(syn))]
        rows.append(dict(fold=f, n_real=len(real), n_synth=len(syn), median_conf_real=float(np.median(real)),
                         median_conf_synth=float(np.median(syn)), mean_conf_real=float(real.mean()),
                         mean_conf_synth=float(syn.mean()),
                         auc_real_vs_synth=float(roc_auc_score(y, np.r_[real, syn])) if len(real) and len(syn) else np.nan))
    return pd.DataFrame(rows)


# ================================================================================== ROUND 2 lock (PLAN_ROUND2 WP2.7)
LOCK_V2 = repo_path("results", "r2", "ANALYSIS_LOCK_v2.json")
R1_REVERIFY = ("A1", "A2", "A3")
R1_CPNULL_DIR = "r1cpnull"   # fp_cpnull of round-1 s0 weights: preds/r1cpnull/<run>/ (round-1 preds dirs stay untouched)


def r2_pred_path(cfg, name: str, fn: str, round1: bool = False) -> Path:
    if round1 and fn == "fp_cpnull.parquet":
        return P(cfg, "preds_dir", R1_CPNULL_DIR, name, fn)
    return P(cfg, "preds_dir", name, fn)


def r2_jobs(queue_file: str) -> list[dict]:
    """All runs listed in the round-2 queue (every priority group), as dicts arm/fold/seed/pri/name."""
    q = OmegaConf.load(queue_file)
    out = []
    for g in q.groups:
        for j in g.jobs:
            out.append(dict(arm=str(j.arm), fold=int(j.fold), seed=int(j.seed), pri=int(g.pri),
                            name=f"{j.arm}_f{j.fold}_s{j.seed}"))
    return out


def _r2_job_states(cfg) -> dict:
    p = P(cfg, "logs_dir", "queue_r2_status.json")
    if p.exists():
        try:
            return {r["name"]: r for r in json.loads(p.read_text()).get("jobs", [])}
        except (ValueError, KeyError):
            return {}
    return {}


def try_lock_v2(cfg, queue_file: str = "configs/queue_r2.yaml", now: dt.datetime | None = None,
                force: bool = False) -> dict | None:
    """Write results/r2/ANALYSIS_LOCK_v2.json once the VM queue is finished (QUEUE_R2_DONE synced) or when forced
    (deadline). Records SHA-256 of test.parquet and fp_*.parquet of every queue run present, every missing run with
    its reason (BUDGET / FAILED / STOPPED / NOT_RUN), and re-verifies round-1 A1/A2/A3_f*_s0 against the v1 lock."""
    if LOCK_V2.exists():
        return json.loads(LOCK_V2.read_text())
    if not force and not P(cfg, "logs_dir", "QUEUE_R2_DONE").exists():
        return None
    now = now or dt.datetime.now(dt.timezone.utc)
    states = _r2_job_states(cfg)
    runs, missing = {}, []
    for j in r2_jobs(queue_file):
        d = P(cfg, "preds_dir", j["name"])
        if (d / "DONE").exists() and (d / "test.parquet").exists():
            runs[j["name"]] = {f.name: file_sha(f, 64) for f in sorted(d.glob("*.parquet"))
                               if f.name == "test.parquet" or f.name.startswith("fp_")}
        else:
            st = states.get(j["name"], {}).get("state", "NOT_RUN")
            missing.append(dict(name=j["name"], pri=j["pri"], reason=st if st != "ok" else "NOT_SYNCED"))
    v1 = json.loads(LOCK.read_text()) if LOCK.exists() else {"runs": {}}
    r1 = {}
    for a in R1_REVERIFY:
        for f in range(3):
            n = f"{a}_f{f}_s0"
            files = {}
            for fn, h in v1["runs"].get(n, {}).items():
                if fn == "test.parquet" or fn.startswith("fp_"):
                    got = file_sha(P(cfg, "preds_dir", n, fn), 64)
                    if got != h:
                        raise RuntimeError(f"round-1 {n}/{fn} changed since the v1 lock")
                    files[fn] = got
            cpn = P(cfg, "preds_dir", R1_CPNULL_DIR, n, "fp_cpnull.parquet")
            if files and cpn.exists():
                files["fp_cpnull.parquet"] = file_sha(cpn, 64)
            if files:
                r1[n] = files
    lock = dict(time_utc=now.strftime("%Y-%m-%dT%H:%MZ"), git_sha=git_sha(), queue=queue_file,
                reason="queue finished" if P(cfg, "logs_dir", "QUEUE_R2_DONE").exists() else "forced (deadline)",
                runs=runs, round1_reverified=r1, missing=missing)
    write_json(LOCK_V2, lock)
    return lock


def load_locked_inputs_v2(cfg):
    """Returns (lock, truths, arm_preds {arm: {seed: [f0, f1, f2]}}, fp {arm: {seed: [{split: path} per fold]}}).
    Refuses without results/r2/ANALYSIS_LOCK_v2.json (blind rule); every file is re-hashed against the lock.
    An (arm, seed) enters only if all three folds are locked."""
    if not LOCK_V2.exists():
        raise PermissionError("results/r2/ANALYSIS_LOCK_v2.json missing: no round-2 test metric before the lock")
    lock = json.loads(LOCK_V2.read_text())
    load_folds(P(cfg, "cache_dir", "splits", "folds.parquet"))
    truths = [_truth(cfg, f) for f in range(3)]
    allruns = dict(lock["runs"]); allruns.update(lock.get("round1_reverified", {}))
    r1names = set(lock.get("round1_reverified", {}))
    by = {}
    for name in allruns:
        arm, f, s = name.rsplit("_", 2)
        by.setdefault(arm, {}).setdefault(int(s[1:]), {})[int(f[1:])] = name
    arm_preds, fp = {}, {}
    for arm, seeds in sorted(by.items()):
        for s, folds in sorted(seeds.items()):
            if sorted(folds) != [0, 1, 2]:
                print(f"{arm} seed {s}: folds {sorted(folds)} locked -> excluded (incomplete)")
                continue
            ps, fps = [], []
            for f in range(3):
                n = folds[f]
                r1 = n in r1names
                for fn, h in allruns[n].items():
                    if file_sha(r2_pred_path(cfg, n, fn, r1), 64) != h:
                        raise RuntimeError(f"{n}/{fn} changed after the v2 lock")
                ps.append(pd.read_parquet(r2_pred_path(cfg, n, "test.parquet", r1)))
                fps.append({fn[:-8]: r2_pred_path(cfg, n, fn, r1) for fn in allruns[n] if fn.startswith("fp_")})
            arm_preds.setdefault(arm, {})[s] = ps
            fp.setdefault(arm, {})[s] = fps
    return lock, truths, arm_preds, fp
