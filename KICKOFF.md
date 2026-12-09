# KICKOFF.md — What to paste into Claude Code

## Step 0 (you, once)
1. Put this whole folder in your local repo (`graz-lesion-aug/`), `git init` (or clone your private GitHub repo and copy the files in), commit.
2. Finish the "Before Day 1" items in `docs/HUMAN_TASKS.md` (Claude Code install, Colab CLI auth, Drive space).
3. `cd graz-lesion-aug && claude`

## Step 1 — first message to Claude Code (copy-paste)

```
You are executing a 7-day research plan. Read, in order: CLAUDE.md, GRAZ_BONE_LESION_FEWSHOT_AUG_PLAN.md, PREREG.md, docs/DESIGN_RATIONALE.md, docs/IMPLEMENTATION_NOTES.md, docs/HUMAN_TASKS.md, docs/STATE.md.

Rules: follow CLAUDE.md golden rules strictly (no test leakage, blind evaluation until the analysis lock, pre-registration, resumable jobs, manifests, budget ledger). Stop at every decision gate (G0–G5) and ask me for GO/CHANGE/STOP. Ask me whenever a [HUMAN] step is needed (e.g., `colab drivemount`). Verify every [VERIFY] item before relying on it.

Start with phase P0:
1. Create the repository layout, pyproject, Makefile, configs (already present: configs/*.yaml), env/requirements.in, tests skeleton, scripts/remote/*.sh (use docs/IMPLEMENTATION_NOTES.md §1), and vendor Google's colab-operator SKILL.md and diffusers' realfill/train_realfill.py (keep licence headers).
2. Run `colab --help` and each subcommand's --help; update CLAUDE.md §8 and the scripts if any flag differs.
3. Make `make test` pass.
4. Then propose the exact commands for the P0.6 liveness test and wait for my go-ahead before creating any GPU session.
Keep docs/STATE.md updated after each task.
```

## Step 2 — resuming in a later session (copy-paste)

```
Resume the project. Read CLAUDE.md, then docs/STATE.md, then the GRAZ_BONE_LESION_FEWSHOT_AUG_PLAN.md phase it points to. Check running jobs (scripts/remote/poll.sh or kaggle kernels status) before starting anything new. Summarise the state in 5 lines, then continue with the next action. Stop at gates and [HUMAN] steps.
```

## Step 3 — at each gate (you)
Open `reports/gates/G<k>.md`, look at the figures, answer "G<k>: GO" (or "CHANGE: …" / "STOP").

## Tips
- If Claude Code proposes to "just look at the test numbers quickly" before the lock: say no (CLAUDE.md rule 2).
- If Colab CLI auth or detached jobs are unreliable, tell Claude Code: "Switch to Mode B" (PLAN §3.2).
- Keep an eye on `results/budget.csv`; Colab Pro gives ~100 units/month (L4 ≈ 1.7 units/hour).
