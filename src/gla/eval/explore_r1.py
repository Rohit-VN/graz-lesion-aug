"""WP1 — round-1 exploratory re-analysis (laptop, mirror paths). EXPLORATORY — post-lock, not pre-registered.

`gla r1explore` writes results/exploratory_r1/ (CSV + figures + README). Inputs are the round-1 locked predictions
(load_locked_inputs re-verifies their hashes against results/ANALYSIS_LOCK); nothing round-1 is overwritten.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from gla.data import store
from gla.eval.analysis import (FoldArm, fold_detected, fold_threshold, pooled_sens, primary_analysis_seeds)
from gla.eval.analysis_r2 import (arm_thresholds, dominant_patient, fingerprint_between_arms,
                                  fp_split_lesion_patient_views, sensitivity_truths, unannotated_view_counts)
from gla.utils.config import P, repo_path
from gla.utils.io import write_json, write_text
from gla.utils.manifest import git_sha

ARMS = ("A0", "A1", "A2", "A3", "A7")
R1_CONTRASTS = [("A3", "A1"), ("A3", "A2"), ("A3", "A0")]
README = """# results/exploratory_r1 — EXPLORATORY — post-lock, not pre-registered

Round-1 re-analysis (PLAN_ROUND2 WP1) of the locked round-1 predictions (hashes re-verified against
results/ANALYSIS_LOCK). None of these numbers replaces the pre-registered round-1 tables in results/*.csv.
The test folds were seen in round 1; every analysis here is post hoc.

Files: per_fold_froc4.csv · per_fold_curves.csv + per_fold_froc.png · lesion_hits.csv · sensitivity_main.csv /
sensitivity_contrasts.csv (patient-weighted, without the 10-lesion patient, IoU≥0.5 without centre rule,
rule (d) unannotated views dropped; BCa CIs) · voc_ap50.csv · crossover.csv · dossier_p{pid}.csv + p{pid}_sheet.png ·
cp_fallback.csv · fingerprint_between_arms.csv / fingerprint_pairs.csv · unannotated_views.csv /
unannotated_fp_split.csv / top_fp_lesion_patients.csv · checks.json · reproduction_check.json (if run)
"""


def _truths_with_ids(cfg):
    """FoldTruth list (as the locked analysis) + lesion_id per truth lesion row (same order)."""
    from gla.eval.lock import _truth
    truths, ids = [], []
    for f in range(3):
        truths.append(_truth(cfg, f))
        ids.append(store.test_lesions(cfg, f).lesion_id.tolist())
    return truths, ids


def _per_fold_curves(arms_f: dict, truths, targets) -> pd.DataFrame:
    rows = []
    for a, fas in arms_f.items():
        for fa, t in zip(fas, truths):
            s = pooled_sens([fa], [t], [np.ones(len(t.patients))], targets)
            rows += [dict(arm=a, fold=t.fold, fp_per_img=x, sens=float(v)) for x, v in zip(targets, s)]
    return pd.DataFrame(rows)


def _fig_per_fold(curves: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (f, g) in zip(axs, curves.groupby("fold")):
        for a, h in g.groupby("arm"):
            ax.plot(h.fp_per_img, h.sens, marker="o", ms=3, label=a)
        ax.set_xscale("log"); ax.set_title(f"fold {f}"); ax.set_xlabel("FP per image"); ax.grid(alpha=0.3)
    axs[0].set_ylabel("lesion sensitivity")
    axs[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("Round 1 per-fold FROC (EXPLORATORY, post-lock)")
    fig.tight_layout(); fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def lesion_hits(arms_f: dict, truths, ids, targets) -> pd.DataFrame:
    rows = []
    for k, t in enumerate(truths):
        for li in range(len(t.lesions)):
            r = dict(lesion_id=ids[k][li], patient_id=int(t.lesions.patient_id.iloc[li]), fold=t.fold,
                     filestem=t.lesions.filestem.iloc[li])
            for a, fas in arms_f.items():
                fa = fas[k]
                m = fa.lesion == li
                mx = float(fa.conf[m].max()) if m.any() else 0.0
                r[f"{a}_maxconf"] = mx
                for tg in targets:
                    thr = fold_threshold(fa, t, tg)
                    r[f"{a}_det@{tg}"] = bool(m.any() and mx >= thr)
            rows.append(r)
    return pd.DataFrame(rows)


def dossier(cfg, pid: int, out_dir: Path) -> tuple[pd.DataFrame, Path | None]:
    les = store.lesions(cfg); img = store.images(cfg).set_index("filestem")
    d = les[les.patient_id == pid].copy()
    d["study"] = img.study.loc[d.filestem].values
    d["timehash"] = img.timehash.loc[d.filestem].values
    d["cx_norm"] = ((d.x0 + d.x1) / 2 / d.width).round(4)
    d["cy_norm"] = ((d.y0 + d.y1) / 2 / d.height).round(4)
    # greedy grouping: same laterality + projection, centre within 0.05 (normalised) -> probably the same lesion
    d = d.sort_values(["laterality", "projection", "timehash", "lesion_id"]).reset_index(drop=True)
    grp = -np.ones(len(d), int); g = 0
    for i in range(len(d)):
        if grp[i] >= 0:
            continue
        grp[i] = g
        for j in range(i + 1, len(d)):
            if grp[j] < 0 and d.laterality[j] == d.laterality[i] and d.projection[j] == d.projection[i] and \
                    np.hypot(d.cx_norm[j] - d.cx_norm[i], d.cy_norm[j] - d.cy_norm[i]) <= 0.05:
                grp[j] = g
        g += 1
    d["probable_same_lesion_group"] = grp
    cols = ["lesion_id", "filestem", "study", "projection", "laterality", "timehash", "cx_norm", "cy_norm",
            "x0", "y0", "x1", "y1", "probable_same_lesion_group"]
    d = d[cols]
    sheet = None
    sup = P(cfg, "artifacts_dir", "supp", "real")
    tiles = []
    for r in d.itertuples():
        im = cv2.imread(str(sup / f"{r.lesion_id}.png"), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        t = cv2.cvtColor(cv2.resize(im, (200, 200), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
        t = np.vstack([t, np.zeros((46, 200, 3), np.uint8)])
        cv2.putText(t, f"{r.lesion_id} grp{r.probable_same_lesion_group}", (4, 216), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(t, f"st{r.study} p{r.projection} {r.laterality} c({r.cx_norm:.2f},{r.cy_norm:.2f})", (4, 238),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
        tiles.append(t)
    if tiles:
        while len(tiles) % 5:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = out_dir / f"p{pid}_sheet.png"
        cv2.imwrite(str(sheet), np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]))
    return d, sheet


def cp_fallback(cfg) -> pd.DataFrame:
    rows = []
    for f in range(3):
        b = P(cfg, "artifacts_dir", "synth", f"fold{f}")
        idx = pd.read_parquet(b / "cp" / "index.parquet")
        order = set(json.loads((b / "diff_order.json").read_text()))
        same = [s for s in idx.site_id if (b / "cp" / f"{s}.png").read_bytes() == (b / "hardpaste" / f"{s}.png").read_bytes()]
        rows.append(dict(fold=f, n_sites=len(idx), cp_equals_hardpaste=len(same),
                         in_diff_order=len(set(same) & order), sites=";".join(same)))
    return pd.DataFrame(rows)


def run_r1explore(cfg, out_dir: Path | None = None, B: int = 2000, n_perm: int = 2000, seed: int = 0,
                  log=print) -> dict:
    from gla.eval.lock import load_locked_inputs
    out = Path(out_dir or repo_path("results", "exploratory_r1")); out.mkdir(parents=True, exist_ok=True)
    write_text(out / "README.md", README)
    ecfg = cfg.eval
    lock, truths, arm_preds, fp = load_locked_inputs(cfg, arms=ARMS)      # hash-verified, refuses without lock
    _, ids = _truths_with_ids(cfg)
    targets = list(ecfg.fp_targets_primary); curve_t = list(ecfg.fp_targets_curve)
    checks = {}
    # 1. per-fold FROC-4 + curves (point estimates)
    base = primary_analysis_seeds(arm_preds, truths, ecfg, seed=seed, with_ci=False)
    arms_f = {a: v[0] for a, v in base["arms"].items()}
    pf = base["per_fold"]; pf.to_csv(out / "per_fold_froc4.csv", index=False)
    locked_main = pd.read_csv(repo_path("results", "main_table.csv")).set_index("arm")
    for a in arms_f:
        g = pf[pf.arm == a]
        num = np.array([[r[f"det@{t}"] for t in targets] for _, r in g.iterrows()]).sum(0)
        pooled = float((num / g.n_les.sum()).mean())
        checks[f"per_fold_identity_{a}"] = dict(pooled_from_folds=pooled, locked=float(locked_main.at[a, "froc4"]),
                                                ok=abs(pooled - float(locked_main.at[a, "froc4"])) < 1e-9)
    curves = _per_fold_curves(arms_f, truths, curve_t); curves.to_csv(out / "per_fold_curves.csv", index=False)
    _fig_per_fold(curves, out / "per_fold_froc.png")
    # 2. per-lesion hit table
    lesion_hits(arms_f, truths, ids, targets).to_csv(out / "lesion_hits.csv", index=False)
    # 3/4/9d. sensitivity analyses with BCa CIs (+ permutation p, exploratory)
    sm, sc = [], []
    for name, (tr, hit) in sensitivity_truths(truths).items():
        log(f"sensitivity {name}")
        r = primary_analysis_seeds(arm_preds, tr, ecfg, contrasts=R1_CONTRASTS, seed=seed, B=B, n_perm_secondary=n_perm,
                                   **hit)
        sm.append(r["main"].assign(analysis=name)); sc.append(r["contrasts"].assign(analysis=name))
    sm = pd.concat(sm); sm.to_csv(out / "sensitivity_main.csv", index=False)
    pd.concat(sc).to_csv(out / "sensitivity_contrasts.csv", index=False)
    # 4. VOC AP50 vs lenient AP50 (standard hit rule) and under IoU>=0.5 without centre rule
    voc = base["main"][["arm", "froc4", "ap50_lenient_pooled", "ap50_voc_pooled"] +
                       [c for c in base["main"].columns if c.startswith("ap50_voc_f")]]
    c_main = sm[sm.analysis == "c_iou0.5_no_centre"].set_index("arm")
    voc = voc.assign(froc4_iou05=voc.arm.map(c_main.froc4), ap50_voc_iou05=voc.arm.map(c_main.ap50_voc_pooled))
    voc.to_csv(out / "voc_ap50.csv", index=False)
    # 5. crossover: detected lesions (of 45) per arm at each FP target
    cross = base["curves"].assign(detected=lambda d: (d.sens * sum(len(t.lesions) for t in truths)).round().astype(int))
    cross.pivot(index="fp_per_img", columns="arm", values="detected").reset_index().to_csv(out / "crossover.csv", index=False)
    # 6. dossier of the 10-lesion patient
    pid = dominant_patient(truths)
    dos, sheet = dossier(cfg, pid, out); dos.to_csv(out / f"dossier_p{pid}.csv", index=False)
    # 7. CP fallback count
    cp_fallback(cfg).to_csv(out / "cp_fallback.csv", index=False)
    # 8. between-arm fingerprint on existing fp predictions (empty inpaints + clean), 0.02/0.05/0.1 thresholds
    sites = [pd.read_parquet(P(cfg, "artifacts_dir", "synth", f"fold{f}", "empty_fp", "index.parquet")).reset_index(drop=True)
             for f in range(3)]
    th = {a: arm_thresholds(arms_f[a], truths) for a in arms_f}
    fr, fpp = [], []
    for control, idx in (("empty", 0), ("clean", 1)):
        pr = {a: [pd.read_parquet(files[idx]) for files in fp[a]] for a in fp}
        r1, r2 = fingerprint_between_arms(pr, sites, th, control)
        fr.append(r1); fpp.append(r2)
    pd.concat(fr).to_csv(out / "fingerprint_between_arms.csv", index=False)
    pd.concat(fpp).to_csv(out / "fingerprint_pairs.csv", index=False)
    # 9. unannotated views of lesion patients
    unannotated_view_counts(truths).to_csv(out / "unannotated_views.csv", index=False)
    rows = []
    d_main = sm[sm.analysis == "d_drop_unannotated_lesion_patient_views"].set_index("arm")
    for a, fas in arms_f.items():
        for tg in (0.05, 0.1):
            u = o = 0
            for fa, t in zip(fas, truths):
                uu, oo = fp_split_lesion_patient_views(fa, t, fold_threshold(fa, t, tg)); u += uu; o += oo
            rows.append(dict(arm=a, target=tg, fp_unannotated_lesion_patient_views=u, fp_other_images=o))
    split = pd.DataFrame(rows)
    split["froc4_locked"] = split.arm.map(locked_main.froc4)
    split["froc4_rule_d"] = split.arm.map(d_main.froc4)
    split["delta_rule_d"] = split.froc4_rule_d - split.froc4_locked
    split.to_csv(out / "unannotated_fp_split.csv", index=False)
    big = sorted(set(split.loc[split.delta_rule_d.abs() >= 0.05, "arm"]))
    checks["rule_d_changes_froc4_by_0.05"] = dict(arms=big, flag=bool(big))
    # top-confidence FPs on lesion-patient images (contact sheet made on the VM: `gla r1fpsheet`; images not on laptop)
    tops = []
    for a, fas in arms_f.items():
        for fa, t in zip(fas, truths):
            un = set(t.unannotated_lesion_patient_views())
            stems = t.images.filestem.values; pats = t.images.patient_id.values
            for i in np.where(fa.lesion < 0)[0]:
                st = stems[fa.img[i]]
                if st in un:
                    tops.append(dict(arm=a, fold=t.fold, filestem=st, patient_id=int(pats[fa.img[i]]), conf=float(fa.conf[i])))
    tp = pd.DataFrame(tops)
    if len(tp):
        tp = tp.sort_values("conf", ascending=False).drop_duplicates(["filestem"]).head(24)
        fpall = {a: [pd.read_parquet(P(cfg, "preds_dir", f"{a}_f{f}_s0", "test.parquet")) for f in range(3)] for a in arms_f}
        boxes = []
        for r in tp.itertuples():
            p = fpall[r.arm][r.fold]; p = p[(p.key == r.filestem) & (np.isclose(p.conf, r.conf))].iloc[0]
            boxes.append((p.x0, p.y0, p.x1, p.y1))
        tp[["x0", "y0", "x1", "y1"]] = np.array(boxes)
        les = pd.concat([t.lesions.assign(lesion_id=i) for t, i in zip(truths, ids)])
        tp["patient_lesion_ids"] = tp.patient_id.map(les.groupby("patient_id").lesion_id.agg(lambda s: ";".join(s)))
    tp.to_csv(out / "top_fp_lesion_patients.csv", index=False)
    write_json(out / "checks.json", checks)
    man = dict(git_sha=git_sha(), lock_time=lock["time_utc"], B=B, n_perm=n_perm, seed=seed, dominant_patient=pid,
               dossier_sheet=str(sheet) if sheet else None, finished=dt.datetime.now(dt.timezone.utc).isoformat())
    write_json(out / "manifest.json", man)
    return dict(checks=checks, dominant_patient=pid, sheet=str(sheet) if sheet else None, rule_d_flag=big)


def reproduction_check(cfg, out_dir: Path | None = None) -> dict:
    """WP2 acceptance: single-seed primary_analysis_seeds (BCa ties off, Holm over the round-1 family) reproduces
    results/main_table.csv and results/contrasts.csv to 1e-9 (B = 2000, 5000 permutations, seed 0 as in F6)."""
    from gla.eval.lock import load_locked_inputs
    out = Path(out_dir or repo_path("results", "exploratory_r1"))
    _, truths, arm_preds, _ = load_locked_inputs(cfg, arms=ARMS)
    r = primary_analysis_seeds(arm_preds, truths, cfg.eval, contrasts=R1_CONTRASTS, seed=0, bca_ties=False,
                               holm_contrasts=True, n_perm_secondary=int(cfg.eval.permutations))
    mt = pd.read_csv(repo_path("results", "main_table.csv")).set_index("arm")
    ct = pd.read_csv(repo_path("results", "contrasts.csv")).set_index("contrast")
    m = r["main"].set_index("arm"); c = r["contrasts"].set_index("contrast")
    md = {f"{a}.{k}": abs(float(m.at[a, k2]) - float(mt.at[a, k]))
          for a in mt.index for k, k2 in (("froc4", "froc4"), ("froc4_lo", "froc4_lo"), ("froc4_hi", "froc4_hi"),
                                          ("ap50_pooled", "ap50_lenient_pooled"), ("img_auroc_pooled", "img_auroc_pooled"))}
    cd = {f"{x}.{k}": abs(float(c.at[x, k]) - float(ct.at[x, k])) for x in ct.index
          for k in ("diff", "lo", "hi", "p_perm", "p_holm")}
    res = dict(max_abs_diff_main=max(md.values()), max_abs_diff_contrasts=max(cd.values()),
               ok=max(md.values()) < 1e-9 and max(cd.values()) < 1e-9, main=md, contrasts=cd)
    write_json(out / "reproduction_check.json", res)
    return res
