# HUMAN_TASKS.md — Things only Rohit can do (Claude Code keeps this list current)

Legend: ☐ to do · ☑ done · ⏰ latest-by (keep these off the critical path)

## Before Day 1 (one-time, ≈ 45 min)
- ☐ Local terminal on macOS / Linux / **Windows WSL2** (Colab CLI is not supported on native Windows → otherwise use Mode B).
- ☐ Install Claude Code: `curl -fsSL https://claude.ai/install.sh | bash`; run `claude`, log in (Pro/Max/Team/Enterprise or Console account).
- ☐ Install uv + Colab CLI: `curl -LsSf https://astral.sh/uv/install.sh | sh` → `uv tool install google-colab-cli` → `colab version`.
- ☐ Authenticate the Colab CLI exactly as its README says (OAuth2 default, or ADC via `gcloud auth application-default login` with the listed scopes + `--auth adc`). Check: `colab whoami` / `colab sessions`, then `colab usage`.
- ☐ Google Drive: ≥ 15 GB free in My Drive.
- ☐ (Optional) Kaggle: phone-verify account; API token at `~/.kaggle/kaggle.json` (`chmod 600`); `pip install kaggle`.
- ☐ (Optional) Private GitHub repo `graz-lesion-aug`; clone locally; put this kit's files in it.

## Every new Colab GPU session (≈ 1 min)
- ☐ When Claude Code says "ASK HUMAN: colab drivemount -s <name>", run it in your own terminal and finish the prompt; reply "mounted".

## Day 1
- ☐ ⏰ G0: review `reports/01_audit.md` + `reports/figs/all_lesions.png`; note odd/mislabelled lesions in `docs/HUMAN_NOTES.md` (do not delete any).
- ☐ ⏰ Approve `PREREG.md` (counts filled) before tag `prereg-v1`.
- ☐ Glance at `reports/figs/bone_masks_f*.png` and `placements_f*.png`.

## Day 2
- ☐ ⏰ G1: approve epochs/negatives from the timing table.
- ☐ ⏰ G2 (critical, ~2 h): review pilot grids and the selection table; GO / CHANGE / STOP.

## Day 3
- ☐ ⏰ G3: review accepted-sample grids, top-10 most-similar pairs (copy check), gate funnel.
- ☐ ⏰ **Rating session 1** (≈ 1 h; judge self-rating, 120 crops) — must be ≥ 48 h before session 2.

## Day 4
- ☐ Turing test: you + 1–2 CS peers (10-min briefing with real GRAZ lesions **not** in the test set; ≈ 20 min each). Collect CSVs.
- ☐ Label check (40 synthetic + 20 empty inpaints).

## Day 5
- ☐ ⏰ G4: judge validation decision.

## Day 6
- ☐ **Rating session 2** (≥ 48 h after session 1).
- ☐ ⏰ G5 / analysis lock approval; review results.

## Day 7
- ☐ Writing, slides, final checks.
