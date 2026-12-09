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
