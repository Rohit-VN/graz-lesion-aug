# KICKOFF.md — AUTO-36h (one command, no further steps)

In the Ubuntu window:
```bash
cd ~/graz-lesion-aug
bash scripts/autopilot.sh
```
That's it. Leave the window open and the laptop plugged in. The script:
- records the start time, keeps Windows awake,
- runs Claude Code headless (`claude -p ... --dangerously-skip-permissions`, bounded by `.claude/settings.json` deny rules) in a loop,
- each iteration continues the plan from `docs/STATE.md`, launches/polls Colab GPU jobs, syncs results to `mirror/`,
- makes every decision with the automatic rules (plan §7) and logs them in `reports/gates/` and `docs/ASSUMPTIONS.md`,
- stops when `results/ALL_DONE` exists or after 36 h, then restores sleep settings.

Progress: `docs/STATE.md` · log: `logs/autopilot.log` · outputs: `reports/` and `results/` (final report: `reports/final_report.md`, slides: `reports/slides.pptx`).

To pause: Ctrl+C twice in the window. To resume: run the same command again (it continues from the saved state).
