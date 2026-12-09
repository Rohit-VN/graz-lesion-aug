#!/usr/bin/env bash
# Fully automated driver for Claude Code (FAST-36h). Run once from the repo root in WSL:  bash scripts/autopilot.sh
# Leave the Ubuntu window open and the laptop plugged in. Stop any time with Ctrl+C (twice); rerun to resume.
set -u
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$PATH"
export GLA_PATHS=configs/paths_auto.yaml
export ANTHROPIC_MODEL=claude-opus-5-5
export CLAUDE_CODE_EFFORT_LEVEL=high
mkdir -p results logs mirror docs
[ -f results/T0.txt ] || date -Iseconds > results/T0.txt
T0=$(date -d "$(cat results/T0.txt)" +%s)
END=$((T0 + 36*3600))

# keep Windows awake while plugged in (no admin needed for these); restored at the end (assumed defaults: 30 min)
powercfg.exe /change standby-timeout-ac 0  >/dev/null 2>&1
powercfg.exe /change hibernate-timeout-ac 0 >/dev/null 2>&1

command -v claude >/dev/null || { echo "claude not found on PATH"; exit 1; }
command -v colab  >/dev/null || { echo "colab CLI not found on PATH"; exit 1; }

PROMPT_FILE=scripts/autopilot_prompt.txt
i=0
while [ ! -f results/ALL_DONE ] && [ "$(date +%s)" -lt "$END" ]; do
  i=$((i+1))
  echo "=== iteration $i  $(date -Iseconds)  (hours left: $(( (END - $(date +%s)) / 3600 ))) ===" | tee -a logs/autopilot.log
  timeout 80m claude -p "$(cat "$PROMPT_FILE")" --model claude-opus-5-5 --effort high --dangerously-skip-permissions >> logs/autopilot.log 2>&1
  rc=$?
  echo "--- exit code $rc  $(date -Iseconds)" | tee -a logs/autopilot.log
  # back off on usage/rate limits
  if tail -n 30 logs/autopilot.log | grep -qiE "usage limit|rate limit|limit reached|overloaded|429"; then
    echo "limit hit -> sleeping 20 min" | tee -a logs/autopilot.log; sleep 1200; continue
  fi
  WAIT=$(cat results/NEXT_WAIT_SECONDS 2>/dev/null || echo 60)
  case "$WAIT" in (*[!0-9]*|'') WAIT=60;; esac
  sleep "$WAIT"
done

# final pass if the deadline hit before ALL_DONE
if [ ! -f results/ALL_DONE ]; then
  timeout 60m claude -p "DEADLINE REACHED. Read CLAUDE.md and docs/STATE.md. Immediately: stop all Colab sessions (colab sessions; colab stop -s <each>), sync whatever finished, finalise reports/final_report.md with what exists (state clearly what is missing), commit, tag final, write results/ALL_DONE." --model claude-opus-5-5 --effort high --dangerously-skip-permissions >> logs/autopilot.log 2>&1
fi
powercfg.exe /change standby-timeout-ac 30  >/dev/null 2>&1
powercfg.exe /change hibernate-timeout-ac 60 >/dev/null 2>&1
echo "AUTOPILOT FINISHED $(date -Iseconds)" | tee -a logs/autopilot.log
