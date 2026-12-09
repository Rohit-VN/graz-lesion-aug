# DEVIATIONS.md — Changes after the pre-registration tag `prereg-v1`

Log every change to a pre-registered element **before** running the affected analysis.

| # | Date | Element changed | From → To | Reason | Test results seen before change? (Y/N) | Approved by |
|---|---|---|---|---|---|---|
| 1 | 2026-12-09T21:49:43+04:00 | G5 lock trigger + fingerprint inputs | lock when 12 core runs DONE → lock when 12 core runs DONE **and** the on-VM post-queue chain is finished (POST_DONE: empty inpaints, fp_empty re-prediction, judge, optional A7), still capped by T0+22 h. fp_empty predictions of the core runs re-made after fixing the `gla empty` crash (wrong batch indices; the original fp_empty files covered 0 images) | the pre-registered fingerprint test needs empty-inpaint inputs that did not exist; locking earlier would freeze empty fp_empty files. Bug fix restores the pre-registered procedure; no design change | N (no test metric computed; only blind prediction files exist) | automatic (AUTO-36h) |
