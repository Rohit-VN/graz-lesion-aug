# Stats simulation v2 (PLAN_ROUND2 WP2.8) — synthetic predictions, real lesion counts, 2 seeds

World per simulation: 3 folds × 600 patients × 3 images; lesion-bearing patients per fold carry the real per-patient lesion counts [[4, 2, 2, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2, 1, 1, 1], [10, 2, 2, 1, 1, 1, 1, 1]] (incl. the 10-lesion patient in fold 2); a patient's lesions share difficulty. FPs Poisson(1)/image. Two arms × 2 seeds; per (arm, seed) a logit shift N(0, σ_seed) with σ_seed = 0.268, calibrated to a FROC-4 seed SD ≈ 0.07 (SD from per-lesion training noise alone: 0.039). Bootstrap B = 200, permutations = 500 per simulation (study: 2,000 / 5,000).

| true Δ | sims | mean est. Δ | mean FROC-4 (Y) | rejection rate (p < 0.05) | robust rule (p < 0.05 and seed-inflated CI excludes 0) | BCa coverage | seed-inflated coverage | mean BCa width | mean seed-inflated width |
|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 150 | -0.004 | 0.448 | 0.340 | 0.133 | 0.633 | 0.867 | 0.139 | 0.293 |
| 0.10 | 150 | 0.105 | 0.454 | 0.613 | 0.287 | 0.607 | 0.920 | 0.142 | 0.322 |
| 0.20 | 150 | 0.203 | 0.453 | 0.940 | 0.747 | 0.660 | 0.913 | 0.145 | 0.294 |
| 0.30 | 150 | 0.291 | 0.455 | 1.000 | 0.940 | 0.733 | 0.933 | 0.151 | 0.292 |

Coverage is of the calibrated true Δ (0 at Δ = 0). Rejection at Δ = 0 = empirical type-I error (nominal 0.05); at Δ > 0 = power of one two-sided test.

**Reading.** The permutation test and the BCa interval condition on the trained models: with training (seed) noise of SD ≈ 0.07 their error rates for the *recipe-level* null are far from nominal (type-I 0.340; BCa coverage at Δ = 0 0.633). The seed-inflated interval is close to nominal. Hence PREREG_v2 pre-specifies the robust rule (p < 0.05 AND seed-inflated CI excludes 0): type-I 0.133 in this world, where the pooled seed variance has only 2 df (2 arms × 2 seeds); the study pools 7 two-seed arms (7 df).

**Expected MDE (80 % power, linear interpolation between simulated Δ):** robust rule ≈ 23 pp FROC-4; permutation test alone ≈ 16 pp (not interpretable as a recipe-level MDE because of its inflated type-I error). The robust-rule value goes into PREREG_v2.md as the expected MDE.
