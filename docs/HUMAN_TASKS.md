# HUMAN_TASKS.md — AUTO-36h

**None during the run.** The only things you do:

1. Once, before launch (already done if `colab sessions` and `claude` work in Ubuntu): Claude Code installed + logged in; Colab CLI installed + logged in with the Colab Pro account.
2. Launch: `cd ~/graz-lesion-aug && bash scripts/autopilot.sh`
3. Leave the Ubuntu window open and the laptop plugged in (the script turns off sleep itself).

Optional (not required): peek at progress any time in `docs/STATE.md` (from Windows: `\\wsl$\Ubuntu-22.04\home\rohit\graz-lesion-aug\docs\STATE.md`).

The only situation that can need you: if `docs/STATE.md` starts with "AUTH EXPIRED", open a second Ubuntu window and run `colab sessions`, log in again. The pipeline keeps working on laptop-side tasks meanwhile and resumes automatically.
