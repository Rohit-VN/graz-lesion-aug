# STATE.md — Live project state (AUTO-36h; Claude Code updates every iteration)

- **T0:** 2026-12-09T09:38 UTC · **Now:** 2026-12-09T20:34Z · **Hours used/left:** ≈ 11.0 / 25.0
- **Phase:** **COMPLETE (F7 done, results/ALL_DONE written, tag `final`).**
- **Done (this iteration):** polled `post`: POST_DONE 20:19 UTC, EXIT_CODE=0, no STEP_FAILED; A7 f0/f1/f2 ok. Synced preds/runs/logs/results (weights excluded) and then `runs/*/weights/last.pt` for all 15 runs (plan §4 sync list). `colab stop -s gpu`, so no VMs are running. **G5 LOCK 20:28 UTC** (all 12 core runs + A7; `reports/gates/G5.md`). F6 `gla analyze` → `results/{main_table,contrasts,froc_curves,fingerprint,detector_as_judge}.csv`. Found a sign error in the pre-registered fingerprint `keep` filter (it kept the most lesion-like fills, 1/297 sites) → primary fingerprint now uses all 297 sites; the keep row is still reported (DEVIATIONS #2, test results seen = Y). F7: `gla report` (figures + tables), narrative written into the draft (abstract, discussion with branch N, conclusions, limitations), `gla deliver` → `reports/final_report.md` + `.docx` + `reports/slides.pptx` (12 slides). Windows sleep restored (powercfg 30/60 min).
- **Primary result (FROC-4, pooled OOF):** A0 0.139 · A1 0.467 · A2 0.378 · A3 0.361 · A7 0.344. Contrasts (Holm): A3−A1 −0.106 [−0.238, +0.049] p_Holm 0.215; **A3−A2 −0.017 [−0.150, +0.111] p_Holm 0.824 (pre-registered null)**; A3−A0 +0.222 [+0.083, +0.383] p_perm 0.038, p_Holm 0.114. None rejected.
- **Controls:** fingerprint FI (all sites): A3 +0.013 (4/0 discordant, p 0.125), A7 +0.020 (6/0, p 0.031). C2ST AUC: diffusion 0.69, copy-paste 0.72. Judge NOT valid (descriptive only). Memorisation reject ≤ 3.2%.
- **Running jobs:** none. **Colab sessions:** none.
- **Next action:** none (ALL_DONE). Optional future work in the report §12.
- **Gate decisions:** G0 ✅ · G1 ✅ · G2 ✅ s800_g7 · G3 ✅ · F5 judge not valid · **G5 ✅ locked 20:28 UTC (G5.md)**
- **Budget:** start 100.00 → 71.17 at the end (≈ 28.8 units used; 0 burn now).
