R2 ENDED - files zipped

# STATE.md: ROUND 2 ENDED EARLY (2026-12-14)

- **Now:** 2026-12-14T03:30Z. The user ended round 2 early.
- **VM:** `colab sessions` shows no active session (usage 0.00/h), so there was nothing to stop or download. The `gpu` VM disappeared after it was last polled (2026-12-13T12:00Z, chain in `r2data`). The autopilot had stopped polling because of the agent usage limit. Nothing from round 2 was synced.
- **Budget:** 68.26 units (`results/r2/budget_ledger.csv`, row `r2_ended_early_no_vm`). Round 2 used 2.91 units (71.17 → 68.26).
- **WP8 done:**
  - `results/r2/ANALYSIS_LOCK_v2.json` was forced. It lists 0 round-2 runs and 45 missing runs (reason ENDED_EARLY), plus the 9 re-verified round-1 runs.
  - analyze2 ran only on A1/A2/A3 (round 1, all 3 folds), descriptive only. H1–H3 are not testable.
  - `reports/r2/round2_report.md` was written, with figures in `reports/r2/figs/` and the run list in `results/r2/run_status_v2.csv`.
  - `docs/DEVIATIONS.md` has an R2-END entry.
- **Not done:** all 45 queue runs (pri 1–7) and the setup chain (pretrain, HN mining, inner runs, harm, CP-null). The §8 rewording of final_report.md was not done either.
- **Zip:** `C:\Users\Admin\Downloads\graz_r2_files.zip`

---
R2 GPU RUNNING - WP6 setup chain on VM `gpu` (L4)

# STATE.md — ROUND 2 GPU pass (PLAN_ROUND2 WP6 → WP7 → WP8)

- **Now:** 2026-12-13T12:00Z · **WP:** 6 (setup chain) · **T0** 2026-12-13T11:01Z (`results/r2/T0.txt`), deadline T0+36 h = 2026-12-14T23:01Z; STOP_QUEUE cut-off T0+34 h = 2026-12-14T21:01Z. Used ≈ 1.0 h.
- **Done this iteration:** `colab new gpu --gpu L4` (first try HTTP 503 no capacity, retry OK 11:12Z); code pushed; 1.27 GB mirror tarball uploaded in 152 × 8 MB chunks (new `scripts/remote/upload_chunked.sh`; one-shot upload was OOM-killed / timed out, see ASSUMPTIONS); `scripts/remote/r2_chain.sh 65.17 2.73` launched detached 11:54Z (pid file `/content/gla/logs/r2chain.pid`).
- **VM / chain status (12:00Z):** ALIVE, step `r2data` (download + unzip OK, parse/splits/convert running). `versions`: ultralytics 8.4.231 matches lock; diffusers/peft mismatch (only harm, pri 6; ASSUMPTIONS).
- **Next action:** poll `scripts/remote/poll.sh gpu r2chain`; on `SYNC_READY_hn` sync `artifacts/r2/mine` (H1 sheets); upload `docs/r2_hn_exclusions.txt` only if a human wrote it before the pretrain ends (none now → all 500 kept). Then SYNC_READY_lists/inner/setup syncs and PREREG_v2 §7 rule outputs.
- **Budget:** 71.17 at 11:01Z (`colab usage`) → 69.40 at 11:56Z; reserve 6; chain budget 65.17 (guard on VM). Setup line item 10.75; upload overhead ≈ 1.8 units so far (42 min VM idle during upload).
- **Decisions:** L4 retry instead of another GPU type; chunked upload (infrastructure, not a deviation). Ledger: `results/r2/budget_ledger.csv`.

---
## Laptop-pass record (unchanged below)

# STATE.md — ROUND 2: laptop work complete, waiting for the GPU autopilot (PLAN_ROUND2.md WP6 → WP7 → WP8)

- **Now:** 2026-12-13T11:00Z · **Phase:** laptop WPs done (WP0, WP1, WP2, WP3 code, WP5, §6 tests); pre-registration frozen at tag **`prereg-v2a`** (commit 27065ba). Round-2 T0 not set yet: `scripts/autopilot.sh` writes `results/r2/T0.txt` on its first start, and the deadline is T0 + 36 h.
- **Running jobs / VMs:** none. The laptop agent ran no colab command and started no VM. The autopilot is launched by `r2_go.sh`, not by this agent.
- **Budget:** 70.00 units (user-reported, `results/r2/budget_ledger.csv`); reserve 6.
- **Next action (autopilot):** WP6 `bash scripts/remote/restore_r2.sh gpu <balance>` → r2_chain (setup) → WP7 queue on the same VM → stop VM → WP8 `gla lock2 / analyze2 / report2`.

## FINAL RECHECK (PART 2), all items passed in fix round 1 of 3
| # | item | result |
|---|---|---|
| 1 | `make test` | **PASS**: 74 passed, 0 failed, 0 skipped (≈ 26 s) |
| 2 | `docs/R2_INVENTORY.md` | **PASS**: re-run at 2026-12-13T11:00Z. 60 artefact groups, 0 MISSING, 0 of 71 checks failed, 102 files hashed, hashes identical to the WP0 run. 3 items are "regenerate" (`artifacts/sites/fold{0,1,2}`, never synced in round 1; rebuilt on the VM by `gla sites` + `gla sites-verify`, with an ellipse fallback; see ASSUMPTIONS). Present: synth/*/diff, synth/*/cp, diff_order.json, runs/A1_f*_s0/weights/last.pt |
| 3 | regime R reproduces round-1 train-list SHAs | **PASS**: 9/9. A1 ba92b61d…/3aafffdc…/d208adfe…, A2 f9c63bc0…/9d59993d…/7f037749…, A3 e6d5150d…/53dd9ec3…/8a522929… (f0/f1/f2) |
| 4 | S-arm dry runs in a temp dir with placeholder HN | **PASS**: counts f0/f1/f2: S5 1645/1645/1630, S9 1761/1761/1734, S5CP 1773/1773/1734, S5DF 1773/1773/1734, S5MX 1773/1773/1734, S5COCO 1645/1645/1630, all equal to the WP3 acceptance formula (npos×rep + 4n + 1500); no leak assert fired; 36 files written, then the temp dir was deleted. S5HC/S5PR cannot be built on the laptop because their sources (`synth/*/harm`, `synth/*/proc`) are generated on the VM (MISSING_ARTEFACT as expected); they use the same sites and sizes as S5CP |
| 5 | `configs/queue_r2.yaml` parses; cost projection | **PASS**: 42 runs in pri 1–6 (+ pri 7 optional). Pri 1–2 ×1.1 = 34.63 ≤ 53.25 available (balance 70 − 6 − setup 10.75); full projection below |
| 6 | `bash -n`; every called `gla` command exists | **PASS**: bash -n OK for r2_chain.sh, autopilot.sh, restore_r2.sh. `--help` OK for analyze2, audit-kit, cpnull, harm, harm-pilot, inner-decide, inner-eval, lock2, memo-recheck, mine, predict, pretrain, pretrain-decide, proc, queue run, r1fpsheet, r2data, r2lists, r2project, r2verify, report2, sites, sites-verify, train, versions |
| 7 | no round-2 test metric without `results/r2/ANALYSIS_LOCK_v2.json` | **PASS**: `tests/test_lock_v2.py` (2 tests) passes; `gla analyze2` raises PermissionError ("no round-2 test metric before the lock"); the lock file does not exist |
| 8 | round-1 files unchanged | **PASS**: all 48 hashes in `results/ANALYSIS_LOCK` (15 runs) match `mirror/preds`; `git diff final HEAD -- results` contains only 23 added files under `results/exploratory_r1/` and `results/r2/`, and no top-level round-1 file changed |
| 9 | autopilot prompt + flock | **PASS**: the prompt mentions PLAN_ROUND2.md, WP6 -> WP7 -> WP8, the 6-unit reserve and prereg-v2a, and starts "You are one iteration"; `flock -n` on logs/AGENT.lock is in autopilot.sh; round-2 T0 is `results/r2/T0.txt`; 36 h deadline; `stop_all_vms` runs at the end and on INT/TERM |
| 10 | git clean + tag | **PASS**: `git status` clean; annotated tag `prereg-v2a` → 27065ba, created after items 1–9 passed |

## Cost projection (`gla r2project --balance 70 --reserve 6`; also in `reports/r2/cost_projection.md`)

Model: minutes = n_img × epochs / 49 img/s / 60 + 3.0 (prediction); units = minutes / 60 × 2.73 per L4 hour; guard factor ×1.1. Epochs 40 (rule 4.6-3 default; E = 60 runs 500 + 500 negatives, ≈ the same image-epochs).

- Balance **70.00** − reserve **6** − setup (pri 0) **10.75** (vm_data_restore_2_sessions 2.3, hard_negative_mining 0.65, graz8_pretrain_3_folds 4.0, inner_runs_f0_f1 3.3, harm_pilot_pools_r1_cpnull 0.5) = available for the queue **53.25** units.
- Pri 1–2 (27 runs) projected **31.48** units, ×1.1 = **34.63** → **fits** (margin +18.62).
- Priority groups that fit cumulatively (×1.1): [1, 2, 3, 4, 5, 6]; the VM guard cuts the rest in the order 7 → 3.

| pri | runs | units | units ×1.1 | cumulative ×1.1 |
|---|---|---|---|---|
| 1 | 12 | 14.48 | 15.92 | 15.92 |
| 2 | 15 | 17.00 | 18.70 | 34.63 |
| 3 | 6 | 5.08 | 5.59 | 40.22 |
| 4 | 3 | 3.46 | 3.80 | 44.02 |
| 5 | 3 | 3.68 | 4.05 | 48.07 |
| 6 | 3 | 3.68 | 4.05 | 52.11 |

| run | pri | n_img | epochs | minutes | units |
|---|---|---|---|---|---|
| S5_f0_s0 | 1 | 1645 | 40 | 25.4 | 1.155 |
| S5CP_f0_s0 | 1 | 1773 | 40 | 27.1 | 1.234 |
| S5DF_f0_s0 | 1 | 1773 | 40 | 27.1 | 1.234 |
| S9_f0_s0 | 1 | 1761 | 40 | 27.0 | 1.227 |
| S5_f1_s0 | 1 | 1645 | 40 | 25.4 | 1.155 |
| S5CP_f1_s0 | 1 | 1773 | 40 | 27.1 | 1.234 |
| S5DF_f1_s0 | 1 | 1773 | 40 | 27.1 | 1.234 |
| S9_f1_s0 | 1 | 1761 | 40 | 27.0 | 1.227 |
| S5_f2_s0 | 1 | 1630 | 40 | 25.2 | 1.146 |
| S5CP_f2_s0 | 1 | 1734 | 40 | 26.6 | 1.210 |
| S5DF_f2_s0 | 1 | 1734 | 40 | 26.6 | 1.210 |
| S9_f2_s0 | 1 | 1734 | 40 | 26.6 | 1.210 |
| A1_f0_s1 | 2 | 1145 | 40 | 18.6 | 0.845 |
| S5_f0_s1 | 2 | 1645 | 40 | 25.4 | 1.155 |
| S5CP_f0_s1 | 2 | 1773 | 40 | 27.1 | 1.234 |
| S5DF_f0_s1 | 2 | 1773 | 40 | 27.1 | 1.234 |
| S9_f0_s1 | 2 | 1761 | 40 | 27.0 | 1.227 |
| A1_f1_s1 | 2 | 1145 | 40 | 18.6 | 0.845 |
| S5_f1_s1 | 2 | 1645 | 40 | 25.4 | 1.155 |
| S5CP_f1_s1 | 2 | 1773 | 40 | 27.1 | 1.234 |
| S5DF_f1_s1 | 2 | 1773 | 40 | 27.1 | 1.234 |
| S9_f1_s1 | 2 | 1761 | 40 | 27.0 | 1.227 |
| A1_f2_s1 | 2 | 1130 | 40 | 18.4 | 0.836 |
| S5_f2_s1 | 2 | 1630 | 40 | 25.2 | 1.146 |
| S5CP_f2_s1 | 2 | 1734 | 40 | 26.6 | 1.210 |
| S5DF_f2_s1 | 2 | 1734 | 40 | 26.6 | 1.210 |
| S9_f2_s1 | 2 | 1734 | 40 | 26.6 | 1.210 |
| A2_f0_s1 | 3 | 1157 | 40 | 18.7 | 0.853 |
| A3_f0_s1 | 3 | 1157 | 40 | 18.7 | 0.853 |
| A2_f1_s1 | 3 | 1157 | 40 | 18.7 | 0.853 |
| A3_f1_s1 | 3 | 1157 | 40 | 18.7 | 0.853 |
| A2_f2_s1 | 3 | 1130 | 40 | 18.4 | 0.836 |
| A3_f2_s1 | 3 | 1130 | 40 | 18.4 | 0.836 |
| S5COCO_f0_s0 | 4 | 1645 | 40 | 25.4 | 1.155 |
| S5COCO_f1_s0 | 4 | 1645 | 40 | 25.4 | 1.155 |
| S5COCO_f2_s0 | 4 | 1630 | 40 | 25.2 | 1.146 |
| S5MX_f0_s0 | 5 | 1773 | 40 | 27.1 | 1.234 |
| S5MX_f1_s0 | 5 | 1773 | 40 | 27.1 | 1.234 |
| S5MX_f2_s0 | 5 | 1734 | 40 | 26.6 | 1.210 |
| S5HC_f0_s0 | 6 | 1773 | 40 | 27.1 | 1.234 |
| S5HC_f1_s0 | 6 | 1773 | 40 | 27.1 | 1.234 |
| S5HC_f2_s0 | 6 | 1734 | 40 | 26.6 | 1.210 |


## Human task H3 (10-lesion child p5453 + unannotated views): pending human review
Contact sheets and dossier:
- `results/exploratory_r1/p5453_sheet.png`: all 10 annotated lesions of patient 5453 (fold-2 test) with their views (available now).
- `results/exploratory_r1/dossier_p5453.csv`: per-annotation laterality, projection and centre; automatic grouping gives 10 distinct groups.
- `results/exploratory_r1/unannotated_views.csv` + `unannotated_fp_split.csv`: unannotated views of lesion patients and the FPs that fall on them.
- `results/exploratory_r1/top_fp_lesion_patients.csv` (24 rows): top false positives on lesion-patient images.
- `results/r2/r1_fp_lesion_patient_sheet.png`: FP contact sheet. It is **produced on the VM** by `gla r1fpsheet` (WP6 setup) and synced afterwards, because the laptop has no images.
No pre-registered analysis depends on H3; sensitivity analyses (a), (b) and (d) cover it (PREREG_v2 §6).
Other human tasks (optional, none blocks the GPU): H1 hard-negative sheets (`artifacts/r2/mine/fold*/hn_top50_f*.png`, after VM mining; exclusions go to `docs/r2_hn_exclusions.txt` before the pretrain ends), H2 audit kit, H4 harmonisation grid (default strength 0.35).

## Decisions taken in the laptop pass
- Not BLOCKED: `artifacts/sites` is "regenerate", not missing (the S boxes come from `synth/*/cp/index.parquet`), per the WP0 acceptance rule (ASSUMPTIONS).
- Pre-registered robust decision rule and MDE ≈ 23 pp (PREREG_v2 §5.4–5.5; `reports/r2/stats_simulation_v2.md`).
- DEVIATIONS #3 (BCa ties, round-2 analyses only) and #4 (keep-sign fix, code only), both before any round-2 result.
- S5PR (pri 7) is not implemented (`gla proc` exits 4); it runs only if implemented later with a DEVIATIONS entry.
