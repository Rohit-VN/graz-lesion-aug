# DEVIATIONS.md — Changes after the pre-registration tag `prereg-v1`

Log every change to a pre-registered element **before** running the affected analysis.

| # | Date | Element changed | From → To | Reason | Test results seen before change? (Y/N) | Approved by |
|---|---|---|---|---|---|---|
| 1 | 2026-12-09T21:49:43+04:00 | G5 lock trigger + fingerprint inputs | lock when 12 core runs DONE → lock when 12 core runs DONE **and** the on-VM post-queue chain is finished (POST_DONE: empty inpaints, fp_empty re-prediction, judge, optional A7), still capped by T0+22 h. fp_empty predictions of the core runs re-made after fixing the `gla empty` crash (wrong batch indices; the original fp_empty files covered 0 images) | the pre-registered fingerprint test needs empty-inpaint inputs that did not exist; locking earlier would freeze empty fp_empty files. Bug fix restores the pre-registered procedure; no design change | N (no test metric computed; only blind prediction files exist) | automatic (AUTO-36h) |
| 2 | 2026-12-09T20:31Z | Fingerprint site subset (ASSUMPTIONS 2026-12-09T17:08 row) | only empty-inpaint fingerprint sites with `keep` = contrast ≤ real-lesion median ("not lesion-like") → **all** fingerprint sites (primary, = 7-day plan P11.8 definition); the keep-filtered result is still reported as `keep_prespecified` | Implementation sign error: in GRAZPEDWRI-DX real lesions have **negative** contrast c (fold-0 calib: median −1.23, P5–P95 −1.98…−0.32), so c ≤ median selects the *most* lesion-like fills, the opposite of the stated intent. It kept 1/297 fp sites (and 7/900 training empties; A7 does not use the flag), which makes the pre-registered test degenerate (n = 1). A sign-corrected filter needs per-fold calib.json for folds 1–2, which exist only on the stopped VM; fold-0 calib cannot be reused for folds 1–2 (built from their test patients → leakage). | **Y**: the main FROC table/contrasts and the degenerate n = 1 fingerprint rows (all rates 0) had been computed after ANALYSIS_LOCK. No fingerprint result on the new subset had been seen. Primary FROC analysis unchanged. | automatic (AUTO-36h) |

### Round 2 (PLAN_ROUND2.md; recorded before the `prereg-v2a` freeze — no round-2 test metric exists)
| # | Date | Element changed | From → To | Reason | Test results seen before change? (Y/N) | Approved by |
|---|---|---|---|---|---|---|
| 3 | 2026-12-13T10:55Z | BCa bootstrap tie handling (round-2 analyses only) | bias-correction z0 from P(θ* < θ̂) → P(θ* < θ̂) + ½·P(θ* = θ̂) (`stats.bca(ties=True)`) | FROC-4 on 45 lesions has many tied bootstrap replicates; ignoring ties biases z0. Round-1 primary analysis keeps `ties=False` so the locked tables reproduce (checked, max diff 8e-17) | Y for round 1 (round-1 results are public in the repo); N for round 2 | automatic (round-2 laptop agent) |
| 4 | 2026-12-13T10:55Z | Empty-inpaint `keep` flag sign (code only) | keep = c ≤ contrast_hi → keep = c > contrast_hi (`gen/empty.py:empty_keep`; regression test `tests/test_gates_sign.py`) | the sign error of DEVIATIONS #2 is fixed in code. Round-1 data are not rewritten; round 2 uses the all-sites fingerprint definition (#2) as primary | Y (round-1 fingerprint results are known); the fix changes no round-1 or round-2 primary analysis | automatic (round-2 laptop agent) |

## R2-END (2026-12-14): round 2 ended early by the user
- Before this: no round-2 test result existed. No round-2 run had finished; the VM `gpu` was already gone and nothing was synced.
- `gla lock2 --force` was run. Every missing run's reason was then set to `ENDED_EARLY` (the queue state, `NOT_RUN`, is kept as `queue_state`). This was done before `analyze2` ran.
- analyze2 used only arms with all 3 folds (round-1 A1/A2/A3, seed 0, already seen in round 1). The results are descriptive. H1–H3 were not tested.
- The §8 wording revisions to final_report.md were not applied; it only got an addendum.
