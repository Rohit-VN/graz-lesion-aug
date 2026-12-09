"""F6 analysis: pooled out-of-fold FROC-4, fold-stratified patient-cluster bootstrap (BCa), paired patient
permutation, Holm; secondary AP50 / image AUROC / per-fold AP; fingerprint McNemar.

Design: every (arm, fold) is reduced once to arrays sorted by confidence (`FoldArm`); bootstrap replicates only
change patient weights, permutations only change a boolean mask over the joint (X ∪ Y) sorted array, so no
re-sorting happens inside the resampling loops.

All functions here operate on in-memory tables so they can be tested on simulated predictions. Loading real test
predictions goes through `load_locked_inputs`, which refuses to run without results/ANALYSIS_LOCK (blind rule).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from gla.eval.froc import match
from gla.eval.stats import bca, holm


# ----------------------------------------------------------------------------------------------- core structures
@dataclass
class FoldTruth:
    """Test-fold ground truth: images (filestem -> patient) and lesions (filestem, box, patient) at prediction scale."""
    fold: int
    images: pd.DataFrame          # filestem, patient_id
    lesions: pd.DataFrame         # filestem, patient_id, x0, y0, x1, y1
    patients: np.ndarray = field(init=False)
    img_pat_idx: np.ndarray = field(init=False)
    les_pat_idx: np.ndarray = field(init=False)

    def __post_init__(self):
        self.images = self.images.reset_index(drop=True)
        self.lesions = self.lesions.reset_index(drop=True)
        self.patients = np.unique(self.images.patient_id.values)
        pos = {p: i for i, p in enumerate(self.patients)}
        self.img_pat_idx = np.array([pos[p] for p in self.images.patient_id.values], dtype=np.int64)
        self.les_pat_idx = np.array([pos[p] for p in self.lesions.patient_id.values], dtype=np.int64)
        self.n_img_per_pat = np.bincount(self.img_pat_idx, minlength=len(self.patients)).astype(float)
        self._stem_pat = dict(zip(self.images.filestem.values, self.img_pat_idx))

    def pat_idx_of(self, stems) -> np.ndarray:
        return np.array([self._stem_pat[s] for s in stems], dtype=np.int64)


@dataclass
class FoldArm:
    """Predictions of one arm on one test fold, sorted by descending confidence."""
    conf: np.ndarray      # sorted desc
    lesion: np.ndarray    # matched lesion index (-1 = FP)
    pat: np.ndarray       # patient index (into FoldTruth.patients)
    img: np.ndarray       # image index (into FoldTruth.images) for image-level metrics

    @classmethod
    def build(cls, preds: pd.DataFrame, truth: FoldTruth, hit_iou=0.3, centre_hit=True) -> "FoldArm":
        p = preds.rename(columns={"key": "filestem"}) if "key" in preds.columns else preds
        unknown = set(p.filestem) - set(truth.images.filestem)
        if unknown:
            raise ValueError(f"fold {truth.fold}: {len(unknown)} predictions on non-test images")
        li = match(p, truth.lesions, hit_iou, centre_hit)
        order = np.argsort(-p.conf.to_numpy(float), kind="stable")
        stem_img = {s: i for i, s in enumerate(truth.images.filestem.values)}
        img = np.array([stem_img[s] for s in p.filestem.values], dtype=np.int64)
        return cls(conf=p.conf.to_numpy(float)[order], lesion=li[order], pat=truth.pat_idx_of(p.filestem.values)[order],
                   img=img[order])


def _sens_sorted(conf, lesion, pat, w_pat, les_w, n_img_w, targets) -> np.ndarray:
    """Weighted sensitivity at FP/image targets on confidence-sorted arrays. Thresholds sit only at the last element
    of a confidence tie group; extra hits on a lesion are ignored (neither TP nor FP)."""
    n_les = len(les_w)
    if len(conf) == 0 or les_w.sum() <= 0:
        return np.zeros(len(targets))
    fp_rate = np.cumsum((lesion < 0) * w_pat[pat]) / max(n_img_w, 1e-12)
    last_of_tie = np.r_[conf[1:] != conf[:-1], True]
    first = np.full(n_les, np.iinfo(np.int64).max)
    tp = np.where(lesion >= 0)[0]
    if tp.size:
        u, idx = np.unique(lesion[tp], return_index=True)
        first[u] = tp[idx]
    cand = np.where(last_of_tie)[0]
    fr = fp_rate[cand]
    out = np.empty(len(targets))
    tot = les_w.sum()
    for j, t in enumerate(targets):
        ok = cand[fr <= t + 1e-12]
        k = ok.max() if ok.size else -1
        out[j] = (les_w * (first <= k)).sum() / tot if tot > 0 else 0.0  # fold without (resampled) lesions adds 0/0
    return out


def fold_detected(fa: FoldArm, truth: FoldTruth, w_pat: np.ndarray, targets) -> tuple[np.ndarray, float]:
    """(detected lesion weight per target, total lesion weight) for one fold under patient weights."""
    les_w = w_pat[truth.les_pat_idx]
    n_img_w = float((w_pat * truth.n_img_per_pat).sum())
    s = _sens_sorted(fa.conf, fa.lesion, fa.pat, w_pat, les_w, n_img_w, targets)
    tot = float(les_w.sum())
    return s * tot, tot


def pooled_sens(arms_f: list[FoldArm], truths: list[FoldTruth], weights: list[np.ndarray], targets) -> np.ndarray:
    num = np.zeros(len(targets)); den = 0.0
    for fa, tr, w in zip(arms_f, truths, weights):
        d, t = fold_detected(fa, tr, w, targets)
        num += d; den += t
    return num / max(den, 1e-12)


def froc4(arms_f, truths, weights, targets) -> float:
    return float(pooled_sens(arms_f, truths, weights, targets).mean())


# ------------------------------------------------------------------------------------------- resampling machinery
def bootstrap_weights(truths: list[FoldTruth], B: int, seed: int) -> list[list[np.ndarray]]:
    """Fold-stratified patient-cluster bootstrap: per fold multinomial patient counts. Returns [B][fold] arrays."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        out.append([rng.multinomial(len(t.patients), np.full(len(t.patients), 1 / len(t.patients))).astype(float)
                    for t in truths])
    return out


def jackknife_weights(truths: list[FoldTruth], n_groups: int, seed: int) -> list[list[np.ndarray]]:
    """Grouped jackknife: all patients (all folds) split into n_groups, lesion-bearing patients spread round-robin
    first so every lesion patient sits in a different group where possible. Leave one group out (weights 0)."""
    rng = np.random.default_rng(seed)
    keys = []  # (fold, patient_idx, has_lesion)
    for fi, t in enumerate(truths):
        les_p = set(t.les_pat_idx.tolist())
        keys += [(fi, i, i in les_p) for i in range(len(t.patients))]
    les = [k for k in keys if k[2]]; non = [k for k in keys if not k[2]]
    les = [les[i] for i in rng.permutation(len(les))]; non = [non[i] for i in rng.permutation(len(non))]
    g = n_groups if len(keys) >= n_groups else len(keys)
    groups = [[] for _ in range(g)]
    for j, k in enumerate(les + non):
        groups[j % g].append(k)
    out = []
    for grp in groups:
        ws = [np.ones(len(t.patients)) for t in truths]
        for fi, i, _ in grp:
            ws[fi][i] = 0.0
        out.append(ws)
    return out


@dataclass
class PairedFold:
    """Joint sorted predictions of arms X and Y on one fold, for permutation tests."""
    conf: np.ndarray
    lesion: np.ndarray
    pat: np.ndarray
    is_x: np.ndarray

    @classmethod
    def build(cls, x: FoldArm, y: FoldArm) -> "PairedFold":
        conf = np.r_[x.conf, y.conf]
        order = np.argsort(-conf, kind="stable")
        return cls(conf=conf[order], lesion=np.r_[x.lesion, y.lesion][order], pat=np.r_[x.pat, y.pat][order],
                   is_x=np.r_[np.ones(len(x.conf), bool), np.zeros(len(y.conf), bool)][order])

    def arm_detected(self, swap_pat: np.ndarray, truth: FoldTruth, targets, take_x: bool):
        """Detected lesion count per target for the permuted arm X' (take_x) or Y': X' = X preds of unswapped
        patients + Y preds of swapped patients."""
        sw = swap_pat[self.pat]
        m = (self.is_x ^ sw) if take_x else (~self.is_x ^ sw)
        w = np.ones(len(truth.patients))
        les_w = np.ones(len(truth.lesions)); n_img = float(truth.n_img_per_pat.sum())
        s = _sens_sorted(self.conf[m], self.lesion[m], self.pat[m], w, les_w, n_img, targets)
        return s * les_w.sum(), les_w.sum()


def permutation_test(pairs: list[PairedFold], truths: list[FoldTruth], targets, n_perm: int, seed: int,
                     observed: float) -> tuple[float, np.ndarray]:
    """Two-sided paired patient-level permutation p for FROC-4(X) − FROC-4(Y)."""
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for b in range(n_perm):
        nx = np.zeros(len(targets)); ny = np.zeros(len(targets)); den = 0.0
        for pf, tr in zip(pairs, truths):
            sw = rng.random(len(tr.patients)) < 0.5
            dx, t = pf.arm_detected(sw, tr, targets, True)
            dy, _ = pf.arm_detected(sw, tr, targets, False)
            nx += dx; ny += dy; den += t
        null[b] = (nx / den).mean() - (ny / den).mean()
    p = (1 + np.sum(np.abs(null) >= abs(observed) - 1e-12)) / (1 + n_perm)
    return float(p), null


# ------------------------------------------------------------------------------------------------ main analysis
def primary_analysis(arm_preds: dict[str, list[pd.DataFrame]], truths: list[FoldTruth], ecfg, seed: int = 0,
                     B: int | None = None, n_perm: int | None = None, contrasts=None, with_ci: bool = True) -> dict:
    """arm_preds: {arm: [preds fold0, fold1, fold2]} (columns filestem|key, x0, y0, x1, y1, conf at truth scale).
    Returns dict(main=DataFrame per arm, contrasts=DataFrame, curves=DataFrame)."""
    targets = list(ecfg.fp_targets_primary)
    curve_t = list(ecfg.fp_targets_curve)
    B = int(B if B is not None else ecfg.bootstrap_B)
    n_perm = int(n_perm if n_perm is not None else ecfg.permutations)
    contrasts = contrasts if contrasts is not None else [tuple(c) for c in ecfg.primary_contrasts]
    arms = {a: [FoldArm.build(p, t, ecfg.hit_iou, ecfg.centre_hit) for p, t in zip(ps, truths)]
            for a, ps in arm_preds.items()}
    ones = [np.ones(len(t.patients)) for t in truths]
    point = {a: pooled_sens(fa, truths, ones, targets) for a, fa in arms.items()}
    boots = bootstrap_weights(truths, B, seed) if with_ci else []
    jack = jackknife_weights(truths, int(ecfg.jackknife_groups), seed + 1) if with_ci else []
    bs = {a: np.array([froc4(fa, truths, w, targets) for w in boots]) for a, fa in arms.items()}
    jk = {a: np.array([froc4(fa, truths, w, targets) for w in jack]) for a, fa in arms.items()}

    rows = []
    for a in arms:
        f4 = float(point[a].mean())
        lo, hi = (bca(f4, bs[a], jk[a]) if with_ci else (np.nan, np.nan))
        r = dict(arm=a, froc4=f4, froc4_lo=float(lo), froc4_hi=float(hi),
                 **{f"sens@{t}": float(s) for t, s in zip(targets, point[a])})
        r.update(secondary_metrics(arms[a], truths))
        rows.append(r)
    main = pd.DataFrame(rows)

    crow = []; pv = {}
    for x, y in contrasts:
        if x not in arms or y not in arms:
            continue
        d = float(point[x].mean() - point[y].mean())
        if with_ci:
            lo, hi = bca(d, bs[x] - bs[y], jk[x] - jk[y])
            pairs = [PairedFold.build(fx, fy) for fx, fy in zip(arms[x], arms[y])]
            p, _ = permutation_test(pairs, truths, targets, n_perm, seed + 7, d)
        else:
            lo = hi = p = np.nan
        name = f"{x}-{y}"; pv[name] = p
        crow.append(dict(contrast=name, diff=d, lo=float(lo), hi=float(hi), p_perm=p))
    con = pd.DataFrame(crow)
    if len(con) and with_ci:
        h = holm(pv); con["p_holm"] = con.contrast.map(h); con["reject_0.05"] = con.p_holm < 0.05

    curves = pd.DataFrame([dict(arm=a, fp_per_img=t, sens=float(s))
                           for a, fa in arms.items() for t, s in zip(curve_t, pooled_sens(fa, truths, ones, curve_t))])
    return dict(main=main, contrasts=con, curves=curves, arms=arms)


# --------------------------------------------------------------------------------------------- secondary metrics
def _ap_from_sorted(lesion: np.ndarray, n_les: int) -> float:
    """AP50-style AP with the FROC hit rule: first hit of a lesion = TP, later hits ignored, others FP.
    All-point interpolated precision envelope."""
    if n_les == 0:
        return np.nan
    seen = np.zeros(n_les, bool); tp = []; keep = []
    for li in lesion:
        if li >= 0:
            if seen[li]:
                continue
            seen[li] = True; tp.append(1)
        else:
            tp.append(0)
    tp = np.array(tp, float)
    if tp.size == 0:
        return 0.0
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / n_les; prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.r_[0, rec, rec[-1]]; mpre = np.r_[1, prec, 0]
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[i + 1] - mrec[i]) * mpre[i + 1]).sum())


def image_auroc(fa: FoldArm, truth: FoldTruth) -> tuple[np.ndarray, np.ndarray]:
    score = np.zeros(len(truth.images))
    np.maximum.at(score, fa.img, fa.conf)
    y = truth.images.filestem.isin(set(truth.lesions.filestem)).to_numpy()
    return score, y


def secondary_metrics(arms_f: list[FoldArm], truths: list[FoldTruth]) -> dict:
    from sklearn.metrics import roc_auc_score
    out = {}
    # pooled AP: concatenate folds (descriptive; fold calibrations differ)
    conf = np.concatenate([fa.conf for fa in arms_f])
    off = np.cumsum([0] + [len(t.lesions) for t in truths[:-1]])
    les = np.concatenate([np.where(fa.lesion >= 0, fa.lesion + o, -1) for fa, o in zip(arms_f, off)])
    order = np.argsort(-conf, kind="stable")
    out["ap50_pooled"] = _ap_from_sorted(les[order], int(sum(len(t.lesions) for t in truths)))
    for k, (fa, t) in enumerate(zip(arms_f, truths)):
        out[f"ap50_f{t.fold}"] = _ap_from_sorted(fa.lesion, len(t.lesions))
    sc, ys = zip(*[image_auroc(fa, t) for fa, t in zip(arms_f, truths)])
    s = np.concatenate(sc); y = np.concatenate(ys)
    out["img_auroc_pooled"] = float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan
    return out


def fold_threshold(fa: FoldArm, truth: FoldTruth, fp_target: float) -> float:
    """Confidence threshold of the fold's operating point at `fp_target` FP/image (unweighted)."""
    if len(fa.conf) == 0:
        return np.inf
    fp_rate = np.cumsum(fa.lesion < 0) / len(truth.images)
    last = np.r_[fa.conf[1:] != fa.conf[:-1], True]
    ok = np.where(last & (fp_rate <= fp_target + 1e-12))[0]
    return float(fa.conf[ok.max()]) if ok.size else np.inf


# ------------------------------------------------------------------------------------------------ fingerprint
def _box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def fires(preds: pd.DataFrame, sites: pd.DataFrame, thr: float, min_iou: float = 0.1) -> np.ndarray:
    """Per site: any prediction with conf ≥ thr overlapping the site box (IoU ≥ min_iou). preds keyed by site_id."""
    p = preds[preds.conf >= thr]
    g = {k: v[["x0", "y0", "x1", "y1"]].to_numpy(float) for k, v in p.groupby("key")} if len(p) else {}
    out = np.zeros(len(sites), bool)
    for i, s in enumerate(sites.itertuples()):
        bx = g.get(s.site_id)
        if bx is not None:
            sb = (s.x0, s.y0, s.x1, s.y1)
            out[i] = any(_box_iou(b, sb) >= min_iou for b in bx)
    return out


def fingerprint(empty_preds: list[pd.DataFrame], clean_preds: list[pd.DataFrame], sites: list[pd.DataFrame],
                thresholds: list[float], B: int = 2000, seed: int = 0) -> dict:
    """Paired McNemar (exact, pooled over folds) of firing on empty-inpaint vs the same clean host region.
    FI = rate_empty − rate_clean with host-patient cluster bootstrap percentile CI."""
    e = []; c = []; pat = []
    for ep, cp, st, thr in zip(empty_preds, clean_preds, sites, thresholds):
        e.append(fires(ep, st, thr)); c.append(fires(cp, st, thr)); pat.append(st.host_patient.to_numpy())
    e = np.concatenate(e); c = np.concatenate(c); pat = np.concatenate(pat)
    b01 = int((~e & c).sum()); b10 = int((e & ~c).sum())
    p = binomtest(b10, b10 + b01, 0.5).pvalue if b10 + b01 > 0 else 1.0
    fi = float(e.mean() - c.mean()) if len(e) else np.nan
    rng = np.random.default_rng(seed)
    u, inv = np.unique(pat, return_inverse=True)
    de = np.bincount(inv, e.astype(float), len(u)); dc = np.bincount(inv, c.astype(float), len(u))
    n = np.bincount(inv, minlength=len(u)).astype(float)
    bs = []
    for _ in range(B):
        w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)))
        nn = (w * n).sum()
        bs.append(((w * de).sum() - (w * dc).sum()) / nn if nn > 0 else np.nan)
    lo, hi = np.nanquantile(bs, [0.025, 0.975]) if len(u) else (np.nan, np.nan)
    return dict(n_sites=int(len(e)), rate_empty=float(e.mean()) if len(e) else np.nan,
                rate_clean=float(c.mean()) if len(c) else np.nan, fi=fi, fi_lo=float(lo), fi_hi=float(hi),
                discordant_empty_only=b10, discordant_clean_only=b01, p_mcnemar=float(p))


def to_json(d: dict) -> str:
    return json.dumps({k: (v.to_dict(orient="records") if isinstance(v, pd.DataFrame) else v)
                       for k, v in d.items() if k != "arms"}, indent=1, default=float)
