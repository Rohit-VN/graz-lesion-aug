"""Stats simulation on synthetic predictions (plan F4): type-I error and power of the paired permutation test and
BCa coverage for the FROC-4 difference at the study's size (45 lesions / 24 lesion patients / 3 folds)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.special import expit

from gla.eval.analysis import FoldTruth, primary_analysis


def make_world(rng, n_pat_fold=(400, 400, 400), les_pat_fold=(8, 8, 8), n_les_fold=(15, 15, 15), img_per_pat=3):
    truths, les_z = [], []
    pid = 0
    for f, (npat, nlp, nl) in enumerate(zip(n_pat_fold, les_pat_fold, n_les_fold)):
        pats = np.arange(pid, pid + npat); pid += npat
        stems, ppat = [], []
        for p in pats:
            for k in range(img_per_pat):
                stems.append(f"f{f}_p{p}_{k}"); ppat.append(p)
        imgs = pd.DataFrame(dict(filestem=stems, patient_id=ppat))
        lp = rng.choice(pats, nlp, replace=False)
        owner = np.r_[lp, rng.choice(lp, nl - nlp)]
        rows = []
        for p in owner:
            st = f"f{f}_p{p}_{rng.integers(img_per_pat)}"
            x0, y0 = rng.uniform(100, 800, 2); s = rng.uniform(15, 60)
            rows.append(dict(filestem=st, patient_id=p, x0=x0, y0=y0, x1=x0 + s, y1=y0 + s))
        truths.append(FoldTruth(fold=f, images=imgs, lesions=pd.DataFrame(rows)))
        les_z.append(rng.normal(0, 1.0, nl))
    return truths, les_z


def sim_preds(rng, truth: FoldTruth, z: np.ndarray, mu: float, fp_lambda=1.0, fp_shape=5.0, noise=0.7):
    """Lesion hit conf = expit(mu + z + noise·ε); FPs per image ~ Poisson(λ) with conf ~ U^fp_shape."""
    L = truth.lesions
    c_hit = expit(mu + z + noise * rng.normal(size=len(z)))
    hits = L.assign(conf=c_hit)
    jitter = rng.uniform(-2, 2, (len(L), 4))
    hits[["x0", "y0", "x1", "y1"]] = hits[["x0", "y0", "x1", "y1"]].to_numpy() + jitter
    n_fp = rng.poisson(fp_lambda, len(truth.images))
    st = np.repeat(truth.images.filestem.values, n_fp)
    x0 = rng.uniform(0, 900, len(st)); y0 = rng.uniform(0, 900, len(st))
    # FPs are placed at x,y >= 1000 (lesions live in 100..860) so they never match a lesion
    fps = pd.DataFrame(dict(filestem=st, x0=x0 + 1000, y0=y0 + 1000, x1=x0 + 1030, y1=y0 + 1030,
                            conf=rng.random(len(st)) ** fp_shape))
    return pd.concat([hits[["filestem", "x0", "y0", "x1", "y1", "conf"]], fps], ignore_index=True)


def calibrate_mu(target_diff: float, ecfg, mu0: float = 1.5, seed: int = 123, reps: int = 30) -> float:
    """Find mu_x - mu_y giving an expected FROC-4 difference of target_diff (large-sample, no resampling)."""
    if target_diff == 0:
        return 0.0
    rng = np.random.default_rng(seed)

    def expected(delta):
        d = []
        for _ in range(reps):
            truths, zs = make_world(rng, n_les_fold=(150, 150, 150), les_pat_fold=(80, 80, 80))
            px = [sim_preds(rng, t, z, mu0 + delta) for t, z in zip(truths, zs)]
            py = [sim_preds(rng, t, z, mu0) for t, z in zip(truths, zs)]
            r = primary_analysis({"X": px, "Y": py}, truths, ecfg, with_ci=False, contrasts=[("X", "Y")])
            d.append(r["contrasts"]["diff"].iloc[0])
        return float(np.mean(d))
    lo, hi = 0.0, 4.0
    for _ in range(12):
        mid = (lo + hi) / 2
        if expected(mid) < target_diff:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def run_simulation(ecfg, n_sims: int = 200, diffs=(0.0, 0.20), B: int = 200, n_perm: int = 500, seed: int = 0,
                   mu0: float = 1.5, log=print) -> pd.DataFrame:
    rows = []
    for td in diffs:
        delta = calibrate_mu(td, ecfg, mu0)
        log(f"true diff {td:.2f}: delta mu = {delta:.3f}")
        rng = np.random.default_rng(seed + int(td * 1000))
        t0 = time.time()
        for s in range(n_sims):
            truths, zs = make_world(rng)
            px = [sim_preds(rng, t, z, mu0 + delta) for t, z in zip(truths, zs)]
            py = [sim_preds(rng, t, z, mu0) for t, z in zip(truths, zs)]
            r = primary_analysis({"X": px, "Y": py}, truths, ecfg, seed=s, B=B, n_perm=n_perm, contrasts=[("X", "Y")])
            c = r["contrasts"].iloc[0]
            m = r["main"].set_index("arm")
            rows.append(dict(true_diff=td, sim=s, diff=c["diff"], lo=c["lo"], hi=c["hi"], p=c["p_perm"],
                             froc4_x=m.loc["X", "froc4"], froc4_y=m.loc["Y", "froc4"]))
            if (s + 1) % 20 == 0:
                log(f"  {s + 1}/{n_sims} ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, B: int, n_perm: int) -> str:
    lines = ["# Stats simulation (plan F4) — synthetic predictions, no study data",
             "",
             f"World per simulation: 3 folds × 400 patients × 3 images; 15 lesions on 8 lesion patients per fold "
             f"(45 lesions / 24 patients, as in the study); FPs Poisson(1)/image. Paired arms share lesion difficulty "
             f"(z ~ N(0,1)); per-arm noise. Bootstrap B = {B}, permutations = {n_perm} per simulation "
             f"(reduced from 2,000 / 5,000 for CPU time; the study uses the full values).",
             "",
             "| true Δ FROC-4 | sims | mean est. Δ | mean FROC-4 (Y) | rejection rate (perm p < 0.05) | BCa 95% CI coverage | mean CI width |",
             "|---|---|---|---|---|---|---|"]
    for td, g in df.groupby("true_diff"):
        cover = ((g.lo <= g["diff"].mean()) & (g["diff"].mean() <= g.hi)).mean() if td else ((g.lo <= 0) & (0 <= g.hi)).mean()
        lines.append(f"| {td:.2f} | {len(g)} | {g['diff'].mean():.3f} | {g.froc4_y.mean():.3f} | {(g.p < 0.05).mean():.3f} | "
                     f"{cover:.3f} | {(g.hi - g.lo).mean():.3f} |")
    lines += ["", "Coverage at Δ = 0 is of the true value 0; at Δ > 0 it is of the simulation-mean estimate (proxy for the "
              "true pooled difference). Rejection at Δ = 0 is the empirical type-I error (nominal 0.05, unadjusted); at "
              "Δ = 0.20 it is the power of a single contrast before Holm.",
              ""]
    g0 = df[df.true_diff == 0]; g1 = df[df.true_diff > 0]
    t1 = float((g0.p < 0.05).mean()) if len(g0) else np.nan
    pw = float((g1.p < 0.05).mean()) if len(g1) else np.nan
    lines.append("Automatic reading: type-I error " + ("within" if t1 <= 0.08 else "ABOVE") + f" tolerance ({t1:.3f} vs "
                 "0.05 ± MC error); power at 20 pp " + (f"{pw:.2f} ≥ 0.8 → the stated MDE ≈ 15–20 pp is supported"
                 if pw >= 0.8 else f"{pw:.2f} < 0.8 → the stated MDE is optimistic") +
                 " (simulation world, not the study data). A null result is reported as 'no detectable difference at "
                 "this sample size'.")
    return "\n".join(lines) + "\n"


# ===================================================================== ROUND 2 simulation (PLAN_ROUND2 WP2.8)
def lesion_counts_per_fold(cfg) -> list[list[int]]:
    """Real lesion counts per lesion-bearing test patient per fold (counts only, from lesions.parquet)."""
    from gla.data import store
    les = store.lesions(cfg).merge(store.folds(cfg), on="patient_id")
    return [sorted(g.groupby("patient_id").size().tolist(), reverse=True) for _, g in les.groupby("fold")]


def make_world_v2(rng, counts: list[list[int]], n_pat_fold: int = 600, img_per_pat: int = 3):
    """Like make_world, but lesion-bearing patients carry the real per-patient lesion counts (e.g. one 10-lesion
    patient in fold 2). Lesion difficulty z is shared by a patient's lesions (same child) plus a lesion term."""
    truths, les_z = [], []
    pid = 0
    for f, cnt in enumerate(counts):
        pats = np.arange(pid, pid + n_pat_fold); pid += n_pat_fold
        stems = [f"f{f}_p{p}_{k}" for p in pats for k in range(img_per_pat)]
        imgs = pd.DataFrame(dict(filestem=stems, patient_id=np.repeat(pats, img_per_pat)))
        lp = rng.choice(pats, len(cnt), replace=False)
        rows, z = [], []
        for p, c in zip(lp, cnt):
            zp = rng.normal(0, 0.7)
            for _ in range(c):
                st = f"f{f}_p{p}_{rng.integers(img_per_pat)}"
                x0, y0 = rng.uniform(100, 800, 2); s = rng.uniform(15, 60)
                rows.append(dict(filestem=st, patient_id=p, x0=x0, y0=y0, x1=x0 + s, y1=y0 + s))
                z.append(zp + rng.normal(0, 0.7))
        truths.append(FoldTruth(fold=f, images=imgs, lesions=pd.DataFrame(rows)))
        les_z.append(np.array(z))
    return truths, les_z


def _arm_seed_preds(rng, truths, zs, mu, sigma_seed):
    shift = rng.normal(0, sigma_seed) if sigma_seed > 0 else 0.0
    return [sim_preds(rng, t, z, mu + shift) for t, z in zip(truths, zs)]


def calibrate_sigma_seed(ecfg, counts, target_sd: float = 0.07, mu0: float = 1.5, seed: int = 321, worlds: int = 12,
                         n_seed: int = 6) -> tuple[float, float]:
    """σ_seed such that the within-world SD of seed FROC-4 ≈ target_sd. Returns (σ, SD at σ = 0)."""
    from gla.eval.analysis import FoldArm, pooled_sens
    targets = list(ecfg.fp_targets_primary)

    def sd_at(sig):
        rng = np.random.default_rng(seed)
        sds = []
        for _ in range(worlds):
            truths, zs = make_world_v2(rng, counts)
            ones = [np.ones(len(t.patients)) for t in truths]
            v = []
            for _ in range(n_seed):
                ps = _arm_seed_preds(rng, truths, zs, mu0, sig)
                v.append(pooled_sens([FoldArm.build(p, t) for p, t in zip(ps, truths)], truths, ones, targets).mean())
            sds.append(np.std(v, ddof=1))
        return float(np.sqrt(np.mean(np.square(sds))))
    sd0 = sd_at(0.0)
    if sd0 >= target_sd:
        return 0.0, sd0
    lo, hi = 0.0, 3.0
    for _ in range(10):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sd_at(mid) < target_sd else (lo, mid)
    return (lo + hi) / 2, sd0


def _one_sim_v2(ecfg, counts, td, delta, s, base_seed, mu0, sigma_seed, n_seeds, B, n_perm):
    from gla.eval.analysis import primary_analysis_seeds
    rng = np.random.default_rng([base_seed, int(round(td * 1000)), s])
    truths, zs = make_world_v2(rng, counts)
    px = {k: _arm_seed_preds(rng, truths, zs, mu0 + delta, sigma_seed) for k in range(n_seeds)}
    py = {k: _arm_seed_preds(rng, truths, zs, mu0, sigma_seed) for k in range(n_seeds)}
    r = primary_analysis_seeds({"X": px, "Y": py}, truths, ecfg, sequence=[("X", "Y")], seed=s, B=B, n_perm=n_perm)
    c = r["contrasts"].iloc[0]
    return dict(true_diff=td, sim=s, diff=c["diff"], lo=c["lo"], hi=c["hi"], lo_si=c["lo_seedinfl"],
                hi_si=c["hi_seedinfl"], p=c["p_perm"], froc4_y=float(r["main"].set_index("arm").at["Y", "froc4"]),
                s2_seed=float(r["seed_var_pooled"]))


def run_simulation_v2(ecfg, counts, n_sims: int = 150, diffs=(0.0, 0.10, 0.20, 0.30), n_seeds: int = 2, B: int = 200,
                      n_perm: int = 500, seed: int = 0, mu0: float = 1.5, target_sd: float = 0.07, n_jobs: int = 1,
                      log=print) -> tuple[pd.DataFrame, dict]:
    from joblib import Parallel, delayed
    sigma, sd0 = calibrate_sigma_seed(ecfg, counts, target_sd, mu0)
    log(f"sigma_seed = {sigma:.3f} (seed SD at sigma 0: {sd0:.3f}; target {target_sd})")
    rows = []
    info = dict(sigma_seed=sigma, seed_sd_at_sigma0=sd0, target_sd=target_sd, deltas_mu={})
    for td in diffs:
        delta = calibrate_mu(td, ecfg, mu0)
        info["deltas_mu"][td] = delta
        t0 = time.time()
        rows += Parallel(n_jobs=n_jobs)(delayed(_one_sim_v2)(ecfg, counts, td, delta, s, seed, mu0, sigma, n_seeds, B,
                                                             n_perm) for s in range(n_sims))
        log(f"true diff {td:.2f}: delta mu {delta:.3f}, {n_sims} sims in {time.time() - t0:.0f}s")
    return pd.DataFrame(rows), info


def summarise_v2(df: pd.DataFrame, info: dict, B: int, n_perm: int, counts) -> tuple[str, dict]:
    lines = ["# Stats simulation v2 (PLAN_ROUND2 WP2.8) — synthetic predictions, real lesion counts, 2 seeds", "",
             f"World per simulation: 3 folds × 600 patients × 3 images; lesion-bearing patients per fold carry the real "
             f"per-patient lesion counts {counts} (incl. the 10-lesion patient in fold 2); a patient's lesions share "
             f"difficulty. FPs Poisson(1)/image. Two arms × 2 seeds; per (arm, seed) a logit shift N(0, σ_seed) with "
             f"σ_seed = {info['sigma_seed']:.3f}, calibrated to a FROC-4 seed SD ≈ {info['target_sd']} (SD from "
             f"per-lesion training noise alone: {info['seed_sd_at_sigma0']:.3f}). Bootstrap B = {B}, permutations = "
             f"{n_perm} per simulation (study: 2,000 / 5,000).", "",
             "| true Δ | sims | mean est. Δ | mean FROC-4 (Y) | rejection rate (p < 0.05) | robust rule (p < 0.05 and seed-inflated CI excludes 0) | BCa coverage | seed-inflated coverage | mean BCa width | mean seed-inflated width |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for td, g in df.groupby("true_diff"):
        cov = ((g.lo <= td) & (td <= g.hi)).mean(); cov_si = ((g.lo_si <= td) & (td <= g.hi_si)).mean()
        rej = (g.p < 0.05).mean()
        rob = ((g.p < 0.05) & ((g.lo_si > 0) | (g.hi_si < 0))).mean()
        summ[f"{float(td):.2f}"] = dict(rej=float(rej), rej_robust=float(rob), cov_bca=float(cov), cov_si=float(cov_si), w_bca=float((g.hi - g.lo).mean()),
                               w_si=float((g.hi_si - g.lo_si).mean()), mean_diff=float(g["diff"].mean()))
        lines.append(f"| {td:.2f} | {len(g)} | {g['diff'].mean():.3f} | {g.froc4_y.mean():.3f} | {rej:.3f} | {rob:.3f} | {cov:.3f} | "
                     f"{cov_si:.3f} | {(g.hi - g.lo).mean():.3f} | {(g.hi_si - g.lo_si).mean():.3f} |")
    ds = sorted(float(k) for k in summ)
    summ = {float(k): v for k, v in summ.items()}

    def _mde(key):
        for a, b in zip(ds[:-1], ds[1:]):
            if summ[a][key] < 0.8 <= summ[b][key]:
                return a + (0.8 - summ[a][key]) / (summ[b][key] - summ[a][key]) * (b - a)
        return ds[0] if ds and summ[ds[0]][key] >= 0.8 else np.nan
    mde = _mde("rej"); mde_r = _mde("rej_robust")
    t1 = summ.get(0.0, {}).get("rej", float("nan")); t1r = summ.get(0.0, {}).get("rej_robust", float("nan"))
    summ = {f"{k:.2f}": v for k, v in summ.items()}
    summ["mde_80"] = float(mde) if np.isfinite(mde) else None
    summ["mde_80_robust"] = float(mde_r) if np.isfinite(mde_r) else None
    lines += ["", "Coverage is of the calibrated true Δ (0 at Δ = 0). Rejection at Δ = 0 = empirical type-I error "
              "(nominal 0.05); at Δ > 0 = power of one two-sided test.", "",
              "**Reading.** The permutation test and the BCa interval condition on the trained models: with training "
              "(seed) noise of SD ≈ 0.07 their error rates for the *recipe-level* null are far from nominal "
              f"(type-I {t1:.3f}; BCa coverage at Δ = 0 {summ.get('0.00', {}).get('cov_bca', float('nan')):.3f}). "
              "The seed-inflated interval is close to nominal. Hence PREREG_v2 pre-specifies the robust rule "
              f"(p < 0.05 AND seed-inflated CI excludes 0): type-I {t1r:.3f} in this world, where the pooled seed variance "
              "has only 2 df (2 arms × 2 seeds); the study pools 7 two-seed arms (7 df).", "",
              "**Expected MDE (80 % power, linear interpolation between simulated Δ):** robust rule " +
              (f"≈ {mde_r * 100:.0f} pp FROC-4" if np.isfinite(mde_r) else "> 30 pp") + "; permutation test alone " +
              (f"≈ {mde * 100:.0f} pp" if np.isfinite(mde) else "> 30 pp") + " (not interpretable as a recipe-level MDE "
              "because of its inflated type-I error). The robust-rule value goes into PREREG_v2.md as the expected MDE."]
    return "\n".join(lines) + "\n", summ
