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
    """Test-fold ground truth: images (filestem -> patient) and lesions (filestem, box, patient) at prediction scale.
    les_w0: per-lesion base weight (default 1; `patient_weighted()` gives 1/n_lesions of the patient).
    dropped_stems: images removed by `drop_patients` / `drop_images`; predictions on them are discarded by
    `FoldArm.build` (neither TP nor FP, not counted as images)."""
    fold: int
    images: pd.DataFrame          # filestem, patient_id
    lesions: pd.DataFrame         # filestem, patient_id, x0, y0, x1, y1
    les_w0: np.ndarray | None = None
    dropped_stems: frozenset = frozenset()
    patients: np.ndarray = field(init=False)
    img_pat_idx: np.ndarray = field(init=False)
    les_pat_idx: np.ndarray = field(init=False)

    def __post_init__(self):
        self.images = self.images.reset_index(drop=True)
        self.lesions = self.lesions.reset_index(drop=True)
        self.les_w0 = np.ones(len(self.lesions)) if self.les_w0 is None else np.asarray(self.les_w0, float)
        assert len(self.les_w0) == len(self.lesions)
        self.patients = np.unique(self.images.patient_id.values)
        pos = {p: i for i, p in enumerate(self.patients)}
        self.img_pat_idx = np.array([pos[p] for p in self.images.patient_id.values], dtype=np.int64)
        self.les_pat_idx = np.array([pos[p] for p in self.lesions.patient_id.values], dtype=np.int64)
        self.n_img_per_pat = np.bincount(self.img_pat_idx, minlength=len(self.patients)).astype(float)
        self._stem_pat = dict(zip(self.images.filestem.values, self.img_pat_idx))

    def pat_idx_of(self, stems) -> np.ndarray:
        return np.array([self._stem_pat[s] for s in stems], dtype=np.int64)

    def patient_weighted(self) -> "FoldTruth":
        """Each lesion patient's lesions sum to 1 (sensitivity analysis a)."""
        n = self.lesions.groupby("patient_id").patient_id.transform("size").to_numpy(float)
        return FoldTruth(self.fold, self.images, self.lesions, les_w0=1.0 / n if len(n) else None,
                         dropped_stems=self.dropped_stems)

    def drop_images(self, stems) -> "FoldTruth":
        """Remove images (and their lesions); predictions on them are dropped in FoldArm.build."""
        st = set(stems) & set(self.images.filestem)
        keep_i = ~self.images.filestem.isin(st).to_numpy()
        keep_l = ~self.lesions.filestem.isin(st).to_numpy()
        return FoldTruth(self.fold, self.images[keep_i], self.lesions[keep_l], les_w0=self.les_w0[keep_l],
                         dropped_stems=frozenset(self.dropped_stems | st))

    def drop_patients(self, ids) -> "FoldTruth":
        """Remove every image and lesion of these patients (sensitivity analysis b)."""
        ids = set(int(i) for i in ids)
        return self.drop_images(self.images.filestem[self.images.patient_id.astype(int).isin(ids)].tolist())

    def unannotated_lesion_patient_views(self) -> list[str]:
        """Test images of lesion-bearing patients that carry no lesion annotation (sensitivity analysis d)."""
        lp = set(self.lesions.patient_id)
        annotated = set(self.lesions.filestem)
        im = self.images
        return im.filestem[im.patient_id.isin(lp) & ~im.filestem.isin(annotated)].tolist()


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
        if truth.dropped_stems:
            p = p[~p.filestem.isin(truth.dropped_stems)]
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
    les_w = w_pat[truth.les_pat_idx] * truth.les_w0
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

    def arm_detected(self, swap_pat: np.ndarray, truth: FoldTruth, targets, take_x: bool, les_w0=None):
        """Detected lesion weight per target for the permuted arm X' (take_x) or Y': X' = X preds of unswapped
        patients + Y preds of swapped patients. Lesion weights: les_w0, else truth.les_w0 (default ones)."""
        sw = swap_pat[self.pat]
        m = (self.is_x ^ sw) if take_x else (~self.is_x ^ sw)
        w = np.ones(len(truth.patients))
        les_w = np.asarray(truth.les_w0 if les_w0 is None else les_w0, float); n_img = float(truth.n_img_per_pat.sum())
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
        lo, hi = (bca(f4, bs[a], jk[a], ties=False) if with_ci else (np.nan, np.nan))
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
            lo, hi = bca(d, bs[x] - bs[y], jk[x] - jk[y], ties=False)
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


# ================================================================================ ROUND 2: seeds, VOC AP (WP2)
def _ap_voc_from_sorted(lesion: np.ndarray, n_les: int) -> float:
    """Standard VOC AP50 (all-point): a duplicate hit on an already-detected lesion counts as FP."""
    if n_les == 0:
        return np.nan
    seen = np.zeros(n_les, bool); tp = np.zeros(len(lesion))
    for i, li in enumerate(lesion):
        if li >= 0 and not seen[li]:
            seen[li] = True; tp[i] = 1
    if tp.size == 0:
        return 0.0
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / n_les; prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.r_[0, rec, rec[-1]]; mpre = np.r_[1, prec, 0]
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[i + 1] - mrec[i]) * mpre[i + 1]).sum())


def secondary_metrics_v2(arms_f: list[FoldArm], truths: list[FoldTruth]) -> dict:
    """Round-1 secondary metrics (lenient AP50 = pooled AP with duplicates ignored) + standard VOC AP50."""
    out = secondary_metrics(arms_f, truths)
    out["ap50_lenient_pooled"] = out.pop("ap50_pooled")
    conf = np.concatenate([fa.conf for fa in arms_f]) if arms_f else np.array([])
    off = np.cumsum([0] + [len(t.lesions) for t in truths[:-1]])
    les = np.concatenate([np.where(fa.lesion >= 0, fa.lesion + o, -1) for fa, o in zip(arms_f, off)])
    order = np.argsort(-conf, kind="stable")
    out["ap50_voc_pooled"] = _ap_voc_from_sorted(les[order], int(sum(len(t.lesions) for t in truths)))
    for fa, t in zip(arms_f, truths):
        out[f"ap50_voc_f{t.fold}"] = _ap_voc_from_sorted(fa.lesion, len(t.lesions))
    return out


def froc4_seeds(fa_by_seed: list[list[FoldArm]], truths: list[FoldTruth], w: list[np.ndarray], targets) -> float:
    """Seed-averaged pooled FROC-4 under shared patient weights (Appendix B.1)."""
    return float(np.mean([pooled_sens(fas, truths, w, targets).mean() for fas in fa_by_seed]))


def permutation_test_seeds(pairs_by_seed: list[list[PairedFold]], truths: list[FoldTruth], targets, n_perm: int,
                           seed: int, observed: float, les_w0: list | None = None) -> tuple[float, np.ndarray]:
    """Paired patient permutation with seeds (Appendix B.2): one swap vector per (fold, patient) shared by all seeds;
    seed s of X is paired with seed s of Y. With one seed this is identical to `permutation_test`."""
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    lw = les_w0 or [None] * len(truths)
    for b in range(n_perm):
        sw = [rng.random(len(t.patients)) < 0.5 for t in truths]
        d = []
        for pairs in pairs_by_seed:
            nx = np.zeros(len(targets)); ny = np.zeros(len(targets)); den = 0.0
            for pf, tr, s, w0 in zip(pairs, truths, sw, lw):
                dx, t = pf.arm_detected(s, tr, targets, True, w0)
                dy, _ = pf.arm_detected(s, tr, targets, False, w0)
                nx += dx; ny += dy; den += t
            d.append((nx / max(den, 1e-12)).mean() - (ny / max(den, 1e-12)).mean())
        null[b] = np.mean(d)
    p = (1 + np.sum(np.abs(null) >= abs(observed) - 1e-12)) / (1 + n_perm)
    return float(p), null


def _families(sequence) -> list[list[tuple[str, str]]]:
    """sequence: list of (X, Y) = one fixed-sequence family, or list of lists = independent families."""
    if not sequence:
        return []
    if isinstance(sequence[0][0], str):
        return [[tuple(c) for c in sequence]]
    return [[tuple(c) for c in fam] for fam in sequence]


def primary_analysis_seeds(arm_preds: dict, truths: list[FoldTruth], ecfg, *, contrasts=(), sequence=None, seed: int = 0,
                           B: int | None = None, n_perm: int | None = None, n_perm_secondary: int | None = None,
                           hit_iou: float | None = None, centre_hit: bool | None = None, bca_ties: bool = True,
                           holm_contrasts: bool = False, alpha: float = 0.05, with_ci: bool = True, log=None) -> dict:
    """Round-2 analysis (PLAN_ROUND2 §4.5, WP2.3).

    arm_preds: {arm: {seed: [preds f0, f1, f2]}} (a plain list = one seed). Point estimate per arm = mean over seeds
    of the pooled FROC-4. Bootstrap / jackknife patient weights are shared by all arms and seeds (paired). Fixed
    sequence: `sequence` = families (list of lists of (X, Y)); inside a family, testing stops at the first
    non-rejection (later rows tested=False). Families are independent questions (Q1, Q2), each at `alpha`; the
    Bonferroni view (alpha / n_families) is reported as reject_bonf. `contrasts` = secondary estimates (p reported,
    n_perm_secondary swaps; Holm across them only if holm_contrasts, for the round-1 replication).
    Seed-inflated interval: SE_total² = SE_boot² + s²_seed,pooled·(1/n_x + 1/n_y) for contrasts (s²/n for arms),
    s²_seed,pooled = within-arm seed variance pooled over all arms with ≥ 2 seeds (df = Σ(n_seeds − 1)); normal 95%.
    """
    from scipy.stats import norm
    log = log or (lambda *_: None)
    targets = list(ecfg.fp_targets_primary)
    curve_t = list(ecfg.fp_targets_curve)
    hit_iou = float(ecfg.hit_iou if hit_iou is None else hit_iou)
    centre_hit = bool(ecfg.centre_hit if centre_hit is None else centre_hit)
    B = int(B if B is not None else ecfg.bootstrap_B)
    n_perm = int(n_perm if n_perm is not None else ecfg.permutations)
    n_perm2 = int(n_perm_secondary if n_perm_secondary is not None else min(n_perm, 2000))
    preds = {a: (v if isinstance(v, dict) else {0: v}) for a, v in arm_preds.items()}
    seeds_of = {a: sorted(v) for a, v in preds.items()}
    arms = {a: [[FoldArm.build(p, t, hit_iou, centre_hit) for p, t in zip(preds[a][s], truths)] for s in seeds_of[a]]
            for a in preds}
    ones = [np.ones(len(t.patients)) for t in truths]
    seed_f4 = {a: [float(pooled_sens(fas, truths, ones, targets).mean()) for fas in arms[a]] for a in arms}
    point = {a: float(np.mean(v)) for a, v in seed_f4.items()}
    sens_pt = {a: np.mean([pooled_sens(fas, truths, ones, targets) for fas in arms[a]], axis=0) for a in arms}
    boots = bootstrap_weights(truths, B, seed) if with_ci else []
    jack = jackknife_weights(truths, int(ecfg.jackknife_groups), seed + 1) if with_ci else []
    bs = {a: np.array([froc4_seeds(arms[a], truths, w, targets) for w in boots]) for a in arms}
    jk = {a: np.array([froc4_seeds(arms[a], truths, w, targets) for w in jack]) for a in arms}

    # pooled seed variance
    v_num = 0.0; v_df = 0; n_multi = 0
    for a, v in seed_f4.items():
        if len(v) >= 2:
            v_num += float(np.var(v, ddof=1)) * (len(v) - 1); v_df += len(v) - 1; n_multi += 1
    s2 = v_num / v_df if v_df else np.nan
    z = norm.ppf(1 - alpha / 2)

    rows = []
    for a in arms:
        lo, hi = bca(point[a], bs[a], jk[a], ties=bca_ties) if with_ci else (np.nan, np.nan)
        se_b = float(np.std(bs[a], ddof=1)) if with_ci and len(bs[a]) > 1 else np.nan
        se_t = np.sqrt(se_b ** 2 + (s2 / len(seed_f4[a]) if np.isfinite(s2) else 0.0))
        r = dict(arm=a, n_seeds=len(seed_f4[a]), froc4=point[a], froc4_lo=float(lo), froc4_hi=float(hi),
                 froc4_lo_seedinfl=point[a] - z * se_t, froc4_hi_seedinfl=point[a] + z * se_t,
                 seed_sd=float(np.std(seed_f4[a], ddof=1)) if len(seed_f4[a]) > 1 else np.nan,
                 **{f"sens@{t}": float(s) for t, s in zip(targets, sens_pt[a])})
        sec = [secondary_metrics_v2(fas, truths) for fas in arms[a]]
        r.update({k: float(np.nanmean([d[k] for d in sec])) for k in sec[0]})
        rows.append(r)
    main = pd.DataFrame(rows)

    fams = _families(sequence)
    todo = [(fi, c) for fi, fam in enumerate(fams) for c in fam]
    seen = {c for _, c in todo}
    todo += [(None, tuple(c)) for c in contrasts if tuple(c) not in seen]
    crow = []
    for fi, (x, y) in todo:
        if x not in arms or y not in arms:
            crow.append(dict(contrast=f"{x}-{y}", family=fi, missing=True)); continue
        d = point[x] - point[y]
        nx, ny = len(arms[x]), len(arms[y]); npair = min(nx, ny)
        if nx != ny:
            log(f"{x}-{y}: seed counts differ ({nx} vs {ny}) -> permutation pairs the first {npair}")
        row = dict(contrast=f"{x}-{y}", family=fi, missing=False, diff=float(d), n_seeds_x=nx, n_seeds_y=ny)
        if with_ci:
            lo, hi = bca(d, bs[x] - bs[y], jk[x] - jk[y], ties=bca_ties)
            se_b = float(np.std(bs[x] - bs[y], ddof=1))
            se_t = np.sqrt(se_b ** 2 + (s2 * (1 / nx + 1 / ny) if np.isfinite(s2) else 0.0))
            pairs = [[PairedFold.build(fx, fy) for fx, fy in zip(arms[x][s], arms[y][s])] for s in range(npair)]
            obs = float(np.mean([seed_f4[x][s] - seed_f4[y][s] for s in range(npair)]))
            p, _ = permutation_test_seeds(pairs, truths, targets, n_perm if fi is not None else n_perm2, seed + 7, obs)
            row.update(lo=float(lo), hi=float(hi), lo_seedinfl=d - z * se_t, hi_seedinfl=d + z * se_t, p_perm=p,
                       n_perm=n_perm if fi is not None else n_perm2)
        crow.append(row)
    con = pd.DataFrame(crow)
    if len(con) and with_ci:
        con["tested"] = False; con["reject"] = False; con["reject_bonf"] = False; con["reject_robust"] = False
        a_bonf = alpha / max(len(fams), 1)
        for fi in range(len(fams)):
            idx = con.index[(con.family == fi)].tolist()
            go = go_b = go_r = True
            for i in idx:
                if con.at[i, "missing"]:
                    go = go_b = go_r = False; continue
                con.at[i, "tested"] = go
                if go:
                    con.at[i, "reject"] = bool(con.at[i, "p_perm"] < alpha); go = bool(con.at[i, "reject"])
                if go_b:
                    con.at[i, "reject_bonf"] = bool(con.at[i, "p_perm"] < a_bonf); go_b = bool(con.at[i, "reject_bonf"])
                if go_r:   # PREREG_v2 interpretation rule: permutation rejects AND seed-inflated CI excludes 0
                    rr = bool(con.at[i, "p_perm"] < alpha and (con.at[i, "lo_seedinfl"] > 0 or con.at[i, "hi_seedinfl"] < 0))
                    con.at[i, "reject_robust"] = rr; go_r = rr
        if holm_contrasts:
            sec = con[con.family.isna() & ~con.missing]
            h = holm(dict(zip(sec.contrast, sec.p_perm)))
            con["p_holm"] = con.contrast.map(h); con["reject_0.05"] = con.p_holm < 0.05

    seeds_tab = pd.DataFrame([dict(arm=a, seed=s, froc4=v) for a in arms for s, v in zip(seeds_of[a], seed_f4[a])])
    curves = pd.DataFrame([dict(arm=a, fp_per_img=t, sens=float(s)) for a in arms
                           for t, s in zip(curve_t, np.mean([pooled_sens(fas, truths, ones, curve_t) for fas in arms[a]], axis=0))])
    pf = []
    for a in arms:
        for k, t in enumerate(truths):
            dets = [fold_detected(fas[k], t, ones[k], targets) for fas in arms[a]]
            num = np.mean([d[0] for d in dets], axis=0); den = dets[0][1]
            pf.append(dict(arm=a, fold=t.fold, n_les=den, froc4=float((num / max(den, 1e-12)).mean()),
                           **{f"det@{tt}": float(v) for tt, v in zip(targets, num)},
                           ap50_lenient=float(np.mean([_ap_from_sorted(fas[k].lesion, len(t.lesions)) for fas in arms[a]])),
                           ap50_voc=float(np.mean([_ap_voc_from_sorted(fas[k].lesion, len(t.lesions)) for fas in arms[a]]))))
    seed_inflated = dict(s2_seed_pooled=s2, df=v_df, n_arms_multi_seed=n_multi, z=float(z))
    return dict(main=main, contrasts=con, seeds=seeds_tab, curves=curves, per_fold=pd.DataFrame(pf),
                seed_var_pooled=s2, seed_inflated_ci=seed_inflated, arms=arms)
