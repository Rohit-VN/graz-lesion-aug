# STATE.md — Live project state (AUTO-36h; Claude Code updates every iteration)

- **T0:** 2026-12-09T09:38 UTC · **Now:** 2026-12-09T12:38Z · **Hours used/left:** 3.5 / 32.5
- **Phase:** F2 (generator pilot) — ~1 h behind the §3 timeline (iterations were blocked by the Claude usage limit 11:20–12:20 UTC); deadlines G5 lock T0+22 h = 07:38 UTC 10 Dec still comfortable
- **Done:** F0 (data: 45 lesions / 42 images / 24 patients; cache on gpu VM), F1 (splits seed 198; sites 300/fold, KDE fallback; CP + hard-paste; YOLO harness; smoke; timing 15.9 min/40 ep), G0, G1, PREREG filled, **tag prereg-v1**; F2 code (LoRA trainer, memorisation, pool/pilot with G2/G3 rules)
- **Running jobs (gpu VM, L4):**
  - LoRA fold 0 (python pid 44186, log `/content/gla/logs/gen1.log`; 800 steps @ 2.2 s/step; saves 300/400/800) — ETA ~13:28 UTC
  - chain `gen2` (log `/content/gla/logs/gen2.log`): waits for pid 44186 → `gla pilot` (4 configs × 20 sites × 3 cands → g2.json, ETA ~13:50) → `gla pool --fold 0 1 2` (trains folds 1–2 LoRA at chosen steps; ETA ~15:30) → `gla empty` → `gla queue run` (12 core jobs ≈ 4 h, ETA ~19:30 UTC)
- **Next action:** poll gen2; when `artifacts/pilot/fold0/g2.json` exists, sync `artifacts/pilot` + `artifacts/lora`, write reports/gates/G2.md (+grids); if pilot crashed → fix code, push, relaunch pilot concurrently with the queue. Meanwhile write F5 (judge/C2ST) + F6 (lock/analysis on simulated predictions, stats simulation) code.
- **Gate decisions:** G0 ✅ (reports/gates/G0.md) · G1 ✅ 40 epochs (G1.md) · G2 ☐ · G3 ☐ · G5 ☐
- **Locked values:** imgsz 1024 · epochs 40 · negatives 1000 · LoRA steps ? (G2) · guidance ? (G2)
- **Budget:** start 100.00 units · 92.33 at 12:57 UTC (rate 2.73/h, 1 L4 VM) · see results/budget.csv
- **Issues:** colab exec occasionally returns "Connection was lost" (transient; retry with timeout). Registration acceptance < 1% → all sites KDE (logged at G0).
