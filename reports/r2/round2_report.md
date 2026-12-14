# Round 2 report: ENDED EARLY, no round-2 detector run finished

**Status (2026-12-14):** the user ended round 2 early. **None of the 45 planned round-2 runs finished.** So **no
pre-registered round-2 hypothesis (H1, H2, H3) can be tested.** This report records what was planned, what was done, and
the descriptive re-analysis of the round-1 runs that `gla analyze2` could use. Pre-registration: `PREREG_v2.md`, tag
`prereg-v2a`. Lock: `results/r2/ANALYSIS_LOCK_v2.json`, forced, every missing run with reason `ENDED_EARLY`.
This is a research study only. It makes no clinical claim.

## 1. What happened
| time (UTC) | event | balance (units) |
|---|---|---|
| 2026-12-13 10:04 | round-2 start (user-reported) | 70.00 |
| 2026-12-13 11:01 | WP6 start, before the VM (`colab usage`) | 71.17 |
| 2026-12-13 11:13 | VM `gpu` (L4) started. The first request got HTTP 503; the retry worked | 71.17 |
| 2026-12-13 11:55 | 1.27 GB mirror uploaded in chunks; setup chain `r2_chain.sh` launched | 69.40 |
| 2026-12-13 12:00 | last poll: chain ALIVE in step `r2data` (data restore) | – |
| 2026-12-13 12:08–14:09 | autopilot iterations 2–8 failed on the agent usage limit, so the VM was not polled or synced | – |
| 2026-12-14 03:18 | round 2 ended by the user: `colab sessions` shows **no active session**, usage 0.00/h | **68.26** |

The VM was gone when round 2 ended. The balance dropped by only 1.14 units after 11:55, so it ran about 25 more minutes.
Nothing from the VM had been synced. Its on-VM outputs were lost: the data cache, hard-negative mining, GRAZ-8 pretrain
and inner runs. Round 2 used **2.91 units** in total (71.17 → 68.26). Ledger: `results/r2/budget_ledger.csv`.

## 2. Planned runs that were NOT done (all `ENDED_EARLY`)
![run status](figs/run_status_r2.png)

Full list: `results/r2/run_status_v2.csv` and `missing` in the lock.

| pri | runs (each × folds 0, 1, 2) | n | purpose |
|---|---|---|---|
| 0 (setup) | r2data, hard-negative mining, GRAZ-8 pretrain ×3, inner runs f0/f1, harm pilot, CP-null | – | started; not finished or synced |
| 1 | S5_s0, S5CP_s0, S5DF_s0, S9_s0 | 12 | H1 (S5 vs A1), H2/H3 (S5DF vs S9 / S5CP) |
| 2 | S5_s1, S5CP_s1, S5DF_s1, S9_s1, A1_s1 | 15 | seed 1 for the study arms + A1 (R) |
| 3 | A2_s1, A3_s1 | 6 | round-1 arms seed 1 |
| 4 | S5COCO_s0 | 3 | S without pretraining |
| 5 | S5MX_s0 | 3 | mixed synthetic |
| 6 | S5HC_s0 | 3 | harmonised copy-paste |
| 7 | S5PR_s0 | 3 | optional, procedural |
| **total** | | **45** | **0 finished** |

Not done either: the blinded audit kit ratings (H2 of the human tasks) and the round-2 memorisation re-check. None of the
S-regime arms exists in any fold, and no second seed exists for any arm.

## 3. Hypothesis status
| question | contrast | status |
|---|---|---|
| Q1 / H1 | S5 − A1 | **not testable**: S5 not run |
| Q2 / H2 | S5DF − S9 | **not testable**: neither arm run |
| Q2 / H3 | S5DF − S5CP | **not testable**: neither arm run |
| secondaries | S5CP−S9, S9−S5, S5−S5COCO, S5MX−S5CP, S5MX−S5DF, S5HC−S5CP | **not testable** |
| secondaries | A3−A2, A3−A1 | **descriptive only** (see §4) |

`results/r2/contrasts_v2.csv` lists every contrast with `missing=True` where an arm is absent. No robust-rule decision
(p < 0.05 AND the seed-inflated CI excludes 0) is made.

## 4. Descriptive re-analysis of the round-1 arms (complete in all 3 folds)
`gla analyze2` only uses arm/seed combinations with all three folds locked. Those are the round-1 runs A1, A2 and A3
(seed 0). Their hashes were re-verified against the v1 lock. **These test folds were already seen in round 1. The numbers
reproduce the round-1 point estimates and are descriptive only.** They are not new evidence. With one seed per arm the
seed variance cannot be estimated (`seed_variance_v2.json`: df = 0), so the "seed-inflated" interval adds nothing over
the BCa interval.

| arm | FROC-4 | 95 % BCa | sens@0.1 FP/img | lenient AP50 | VOC AP50 | image AUROC |
|---|---|---|---|---|---|---|
| A1 (oversample ×5) | 0.467 | 0.338–0.634 | 0.533 | 0.085 | 0.085 | 0.764 |
| A2 (copy-paste) | 0.378 | 0.155–0.576 | 0.467 | 0.117 | 0.117 | 0.865 |
| A3 (diffusion 4×) | 0.361 | 0.205–0.526 | 0.444 | 0.064 | 0.064 | 0.778 |

| contrast | Δ FROC-4 | 95 % BCa | p (perm., 2000) |
|---|---|---|---|
| A3 − A2 | −0.017 | −0.150 to 0.112 | 0.83 |
| A3 − A1 | −0.106 | −0.238 to 0.049 | 0.11 |

Sensitivity analyses (a)–(d) (`results/r2/sensitivity_v2.csv`) give the same signs:

| analysis | A3 − A2 [CI] | A3 − A1 [CI] |
|---|---|---|
| (a) patient-weighted | −0.032 [−0.162, 0.124] | −0.110 [−0.272, 0.025] |
| (b) without the 10-lesion patient 5453 | −0.050 [−0.186, 0.098] | −0.057 [−0.204, 0.121] |
| (c) IoU ≥ 0.5, no centre rule | −0.050 [−0.172, 0.062] | −0.089 [−0.217, 0.069] |
| (d) unannotated lesion-patient views dropped | −0.022 [−0.166, 0.096] | −0.106 [−0.237, 0.050] |

Per fold (`per_fold_v2.csv`): every arm is weakest in fold 2 (19 lesions). The A3 FROC-4 values are 0.46, 0.54 and 0.17
for folds 0, 1 and 2.

**Fingerprint** (`fingerprint_v2.csv`, `figs/fingerprint_r2.png`): firing rates at 0.02, 0.05 and 0.1 FP/img on 297 sites
per control.
- Empty sites: A1 0.003 / 0.003 / 0.010, A2 0.003 / 0.007 / 0.013, A3 0.007 / 0.013 / 0.027.
- Clean sites: 0 for all arms.
- The CP-null control was skipped (its site index is produced on the VM and was lost).

Wording: "no large shortcut at the tested thresholds; smaller effects cannot be excluded".

Figures in `figs/`: `froc_r2.png`, `forest_r2.png` (both intervals), `seeds_r2.png` (one seed per arm),
`fingerprint_r2.png`, `run_status_r2.png`.

## 5. Exploratory round-1 re-analysis (`results/exploratory_r1/`, post hoc, not pre-registered)
WP1 was done on the laptop before the GPU pass. It is included unchanged. Its README states that every number is post
hoc on folds already seen. Main items:
- **Per-fold FROC-4** (`per_fold_froc4.csv`, `figs/exploratory_r1_per_fold_froc.png`): fold 2 is the weakest for every
  arm (A0 0.07, A1 0.36, A2 0.22, A3 0.17).
- **VOC AP50** next to "lenient AP50" (`voc_ap50.csv`): the two are nearly identical (A1 0.085, A2 0.117, A3 0.064,
  A7 0.037, A0 0.002).
- **Crossover** (`crossover.csv`): A1 detects the most lesions up to 0.1 FP/img. A2 leads from 0.2 FP/img on.
- **The 10-lesion child, patient 5453** (`dossier_p5453.csv`, `p5453_sheet.png`): this is a dossier of annotations
  across views. The H3 human confirmation was not obtained.
- **Unannotated views** (`unannotated_views.csv`, `unannotated_fp_split.csv`): rule (d) changes no arm's FROC-4 by
  ≥ 0.05 (`checks.json`).
- **Integrity checks** (`checks.json`): the pooled per-fold values reproduce the locked round-1 FROC-4 for A0, A1, A2,
  A3 and A7.
- Also: `sensitivity_main.csv`, `sensitivity_contrasts.csv`, `fingerprint_between_arms.csv`, `cp_fallback.csv`.

## 6. Conclusions that can and cannot be drawn
- Round 2 adds **no new test evidence**. The round-1 conclusions stand as reported in `reports/final_report.md`, with
  the round-1 limits: one seed, and a minimum detectable effect of about 20–25 pp from test sampling alone.
- The descriptive re-analysis agrees with round 1. On FROC-4, diffusion augmentation (A3) did not beat copy-paste (A2)
  or oversampling (A1). All intervals are wide and include 0.
- The round-2 questions remain open:
  - whether the S-regime (GRAZ-8 pretrain + hard negatives) helps (H1);
  - whether diffusion beats copy-paste under that regime (H2/H3);
  - the seed-to-seed variance.
  Running them needs pri 1 (12 runs, projected ≈ 15.9 units) plus the setup (≈ 10.8 units). The balance is 68.26
  units, so pri 1–2 still fit (`reports/r2/cost_projection.md`).
- Not applied: the §8 wording revisions to `reports/final_report.md` (title, novelty sentences, MDE, crossover, renaming).
  Only a short round-2 addendum pointing here was added.

## 7. Files
- Lock: `results/r2/ANALYSIS_LOCK_v2.json`
- Run status: `results/r2/run_status_v2.csv`
- Analysis: `results/r2/{main,contrasts,per_fold,seeds,curves,sensitivity,fingerprint,fingerprint_pairs}_v2.csv`,
  `sensitivity_main_*.csv`, `analyze2_results.json`, `analyze2_manifest.json`
- Budget: `results/r2/budget_ledger.csv`
- Simulation: `results/r2/stats_simulation_v2.*` and `reports/r2/stats_simulation_v2.md`
