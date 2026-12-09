"""F5: B12 embedding judge validation + C2ST (DINOv2-base), training-fold material only (runs on the gpu VM).

All crops are taken from the 1024 training images (the scale the detector sees), so real, normal, artefact and
synthetic crops share one resampling path. Per fold f:
  L = real training-fold lesion crops; N = 300 normal crops at training placement sites on the unedited hosts;
  A = 100 artefacts (25 hard-paste CP, 25 Gaussian blobs, 25 empty inpaints, 25 intensity-inverted real lesions);
  D = accepted diffusion crops (A3 pool), C = Poisson CP crops.
Judge score s = mean top-3 cos to L − mean top-3 cos to N (leave-one-patient-out for L members, leave-one-host-
patient-out for N members). τ_p = P10 of real L scores. Outputs artifacts/judge/fold{f}/{emb.npz,scores.parquet} and
results/judge.json (per fold + mean AUCs with patient-cluster bootstrap CIs, C2ST AUCs, share of D / C ≥ τ_p).
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd

from gla.data import store
from gla.filters.memo import lesion_crop
from gla.utils.config import P
from gla.utils.io import write_json, write_parquet
from gla.utils.leak import assert_no_leak
from gla.utils.manifest import Manifest
from gla.utils.seeds import derive_seed


def _read(path):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert im is not None, path
    return im


def gaussian_blob(crop: np.ndarray, rng) -> np.ndarray:
    """Dark sharp-edged ellipse (artefact class): random size within the central half of the crop."""
    out = crop.copy(); h, w = out.shape
    ax = (int(rng.uniform(0.12, 0.3) * w), int(rng.uniform(0.12, 0.3) * h))
    m = np.zeros_like(out); cv2.ellipse(m, (w // 2, h // 2), ax, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    out[m > 0] = np.clip(out[m > 0].astype(float) * rng.uniform(0.4, 0.7), 0, 255).astype(np.uint8)
    return out


def fold_crops(cfg, fold: int) -> pd.DataFrame:
    """Returns DataFrame(kind, group, item, crop) for one fold (training patients only)."""
    jc = cfg.judge
    rng = np.random.default_rng(derive_seed(cfg.global_seed, fold, "judge"))
    imgs = store.images(cfg).set_index("filestem")
    cache = P(cfg, "cache_dir", f"img{cfg.data.cache_long_side}")
    synth = P(cfg, "artifacts_dir", "synth", f"fold{fold}")
    rows = []
    les = store.train_lesions(cfg, fold)
    assert_no_leak(fold, les.patient_id.values, "judge L")
    for r in les.itertuples():
        sc = float(imgs.scale1024.loc[r.filestem])
        c = lesion_crop(_read(cache / f"{r.filestem}.png"), (r.x0 * sc, r.y0 * sc, r.x1 * sc, r.y1 * sc))
        rows.append(("L", f"p{r.patient_id}", r.lesion_id, c))
    sites = pd.read_parquet(P(cfg, "artifacts_dir", "sites", f"fold{fold}", "sites.parquet"))
    assert_no_leak(fold, sites.host_patient.values, "judge N")
    ns = sites.iloc[rng.permutation(len(sites))[: int(jc.normal_bank)]]
    normals = []
    for s in ns.itertuples():
        sc = float(imgs.scale1024.loc[s.host_filestem])
        c = lesion_crop(_read(cache / f"{s.host_filestem}.png"), (s.x0 * sc, s.y0 * sc, s.x1 * sc, s.y1 * sc))
        normals.append(c); rows.append(("N", f"p{s.host_patient}", s.site_id, c))
    na = int(jc.artefacts) // 4
    for kind, sub in (("A_hardpaste", "hardpaste"), ("A_empty", "empty"), ("D", "diff"), ("C", "cp")):
        ip = synth / sub / "index.parquet"
        if not ip.exists():
            print(f"judge fold{fold}: {ip} missing", flush=True); continue
        idx = pd.read_parquet(ip)
        assert_no_leak(fold, idx.host_patient.values, f"judge {kind}")
        if kind.startswith("A"):
            idx = idx.iloc[rng.permutation(len(idx))[:na]]
        for q in idx.itertuples():
            c = lesion_crop(_read(synth / sub / f"{q.site_id}.png"), (q.x0, q.y0, q.x1, q.y1))
            rows.append((kind, f"p{q.host_patient}", q.site_id, c))
    for j in rng.permutation(len(normals))[:na]:
        rows.append(("A_blob", "blob", f"blob{j}", gaussian_blob(normals[j], rng)))
    Lc = [r for r in rows if r[0] == "L"]
    for j in range(na):
        k, g, it, c = Lc[j % len(Lc)]
        rows.append(("A_invert", g, f"inv{it}_{j}", 255 - c))
    return pd.DataFrame(rows, columns=["kind", "group", "item", "crop"])


def judge_scores(E: np.ndarray, kind: np.ndarray, group: np.ndarray, topk: int = 3) -> np.ndarray:
    """s = mean top-k cos to L − mean top-k cos to N, excluding bank members of the same group (patient)."""
    L = np.where(kind == "L")[0]; N = np.where(kind == "N")[0]
    S_L = E @ E[L].T; S_N = E @ E[N].T
    same_L = group[:, None] == group[L][None, :]; same_N = group[:, None] == group[N][None, :]
    S_L = np.where(same_L, -np.inf, S_L); S_N = np.where(same_N, -np.inf, S_N)

    def topmean(S):
        k = min(topk, S.shape[1])
        part = -np.sort(-S, axis=1)[:, :k]
        part = np.where(np.isfinite(part), part, np.nan)
        return np.nanmean(part, axis=1)
    return topmean(S_L) - topmean(S_N)


def auc_ci(pos: np.ndarray, neg: np.ndarray, gpos: np.ndarray, gneg: np.ndarray, B: int = 1000, seed: int = 0):
    """AUC (pos > neg) with a cluster bootstrap over groups (pos and neg groups resampled separately)."""
    from sklearn.metrics import roc_auc_score
    def auc(p, n):
        return float(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n])) if len(p) and len(n) else np.nan
    a = auc(pos, neg)
    rng = np.random.default_rng(seed)
    up, ip = np.unique(gpos, return_inverse=True); un, inn = np.unique(gneg, return_inverse=True)
    bp = [np.where(ip == i)[0] for i in range(len(up))]; bn = [np.where(inn == i)[0] for i in range(len(un))]
    bs = []
    for _ in range(B):
        sp = np.concatenate([bp[i] for i in rng.integers(0, len(up), len(up))])
        sn = np.concatenate([bn[i] for i in rng.integers(0, len(un), len(un))])
        bs.append(auc(pos[sp], neg[sn]))
    lo, hi = np.nanquantile(bs, [0.025, 0.975])
    return a, float(lo), float(hi)


def run_judge(cfg, folds=(0, 1, 2), force: bool = False, log=print) -> dict:
    from gla.gen.pool import c2st_auc
    from gla.filters.memo import Encoder
    out_all = P(cfg, "results_dir", "judge.json")
    if out_all.exists() and not force:
        log("judge done, skip"); return json.loads(out_all.read_text())
    enc = Encoder("dinov2", P(cfg, "artifacts_dir", "models"))
    jc = cfg.judge
    res = dict(folds={})
    for f in folds:
        od = P(cfg, "artifacts_dir", "judge", f"fold{f}"); od.mkdir(parents=True, exist_ok=True)
        man = Manifest(od, "judge", cfg, fold=f)
        df = fold_crops(cfg, f)
        E = enc(list(df.crop.values))
        kind = df.kind.to_numpy(); grp = df.group.to_numpy()
        s = judge_scores(E, kind, grp, int(jc.topk))
        sc = df.drop(columns="crop").assign(s=s)
        write_parquet(od / "scores.parquet", sc)
        np.savez_compressed(od / "emb.npz", E=E, kind=kind, group=grp, item=df.item.to_numpy())
        isL, isN = kind == "L", kind == "N"; isA = np.char.startswith(kind.astype(str), "A_")
        tau = float(np.nanquantile(s[isL], float(jc.tau_p_quantile)))
        r = dict(n={k: int((kind == k).sum()) for k in np.unique(kind)}, tau_p=tau)
        r["auc_L_vs_N"] = auc_ci(s[isL], s[isN], grp[isL], grp[isN], seed=f)
        r["auc_L_vs_A"] = auc_ci(s[isL], s[isA], grp[isL], grp[isA], seed=f + 10)
        for k in ("D", "C", "A_hardpaste", "A_empty", "A_blob", "A_invert", "N"):
            if (kind == k).any():
                r[f"share_ge_tau_{k}"] = float((s[kind == k] >= tau).mean())
        for k in ("D", "C"):
            if (kind == k).sum() >= 5:
                r[f"c2st_{k}_vs_L"] = c2st_auc(E[isL], grp[isL], E[kind == k], grp[kind == k], seed=f)
        if (kind == "A_empty").sum() >= 5:
            r["c2st_empty_vs_N"] = c2st_auc(E[isN], grp[isN], E[kind == "A_empty"], grp[kind == "A_empty"], seed=f)
        res["folds"][f] = r
        man.add(**{k: v for k, v in r.items() if not isinstance(v, (tuple, dict))}).write()
        log(f"judge fold{f}: {json.dumps(r, default=float)}")
    fr = list(res["folds"].values())
    agg = {}
    for key in ("auc_L_vs_N", "auc_L_vs_A"):
        agg[key] = float(np.mean([r[key][0] for r in fr])); agg[key + "_lb"] = float(np.mean([r[key][1] for r in fr]))
    for key in ("c2st_D_vs_L", "c2st_C_vs_L", "c2st_empty_vs_N", "share_ge_tau_D", "share_ge_tau_C"):
        v = [r[key] for r in fr if key in r]
        if v:
            agg[key] = float(np.nanmean(v))
    agg["judge_valid"] = bool(all(agg.get(k, 0) >= float(jc.auc_gate) for k in ("auc_L_vs_N", "auc_L_vs_A")) and
                              all(agg.get(k + "_lb", 0) >= float(jc.auc_ci_lb_gate) for k in ("auc_L_vs_N", "auc_L_vs_A")))
    res["aggregate"] = agg
    res["rule"] = ("valid iff mean fold AUC >= auc_gate and mean fold CI lower bound >= auc_ci_lb_gate for both "
                   "L vs N and L vs A (automated, no-clinician plausibility evidence)")
    write_json(out_all, res)
    return res
