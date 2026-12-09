# Stats simulation (plan F4) — synthetic predictions, no study data

World per simulation: 3 folds × 400 patients × 3 images; 15 lesions on 8 lesion patients per fold (45 lesions / 24 patients, as in the study); FPs Poisson(1)/image. Paired arms share lesion difficulty (z ~ N(0,1)); per-arm noise. Bootstrap B = 200, permutations = 500 per simulation (reduced from 2,000 / 5,000 for CPU time; the study uses the full values).

| true Δ FROC-4 | sims | mean est. Δ | mean FROC-4 (Y) | rejection rate (perm p < 0.05) | BCa 95% CI coverage | mean CI width |
|---|---|---|---|---|---|---|
| 0.00 | 200 | 0.005 | 0.456 | 0.060 | 0.945 | 0.208 |
| 0.20 | 200 | 0.211 | 0.450 | 0.975 | 0.940 | 0.211 |

Coverage at Δ = 0 is of the true value 0; at Δ > 0 it is of the simulation-mean estimate (proxy for the true pooled difference). Rejection at Δ = 0 is the empirical type-I error (nominal 0.05, unadjusted); at Δ = 0.20 it is the power of a single contrast before Holm.

Automatic reading: type-I error within tolerance (0.060 vs 0.05 ± MC error); power at 20 pp 0.97 ≥ 0.8 → the stated MDE ≈ 15–20 pp is supported (simulation world, not the study data). A null result is reported as 'no detectable difference at this sample size'.
