#!/usr/bin/env bash
# ROUND-2 autopilot driver (PLAN_ROUND2.md: WP6 -> WP7 -> WP8). Run once from the repo root in WSL:
#     bash scripts/autopilot.sh            (r2_go.sh calls this after the laptop recheck passed)
# Single agent: the whole loop runs under `flock -n logs/AGENT.lock`; if the lock is held, exit immediately without
# touching files or VMs (PLAN_ROUND2 §0 rule 4). Round-2 T0 lives in results/r2/T0.txt (round-1 results/T0.txt is
# never touched); hard deadline T0 + 36 h. At the end the script itself stops every Colab session (never leaves an
# idle VM). Budget reserve: 6 units (enforced on the VM by the queue guard and by the laptop agent).
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/r2 logs mirror docs

exec 9>logs/AGENT.lock
if ! flock -n 9; then
  echo "$(date -Iseconds) AGENT.lock held by another agent -> exit without touching files or VMs" >> logs/autopilot_r2.log
  exit 0
fi

export PATH="$HOME/.local/bin:$PATH"
export GLA_PATHS=configs/paths_auto.yaml
export ANTHROPIC_MODEL=claude-opus-5-5
export CLAUDE_CODE_EFFORT_LEVEL=high
LOG=logs/autopilot_r2.log
RESERVE_UNITS=6

command -v claude >/dev/null || { echo "claude not found on PATH" | tee -a $LOG; exit 1; }
command -v colab  >/dev/null || { echo "colab CLI not found on PATH" | tee -a $LOG; exit 1; }
# pre-registration gate: no GPU work before the tag (PLAN_ROUND2 §0 rule 2)
git rev-parse -q --verify "refs/tags/prereg-v2a" >/dev/null || { echo "tag prereg-v2a missing -> refusing to start" | tee -a $LOG; exit 1; }

[ -f results/r2/T0.txt ] || date -u -Iseconds > results/r2/T0.txt
T0=$(date -d "$(cat results/r2/T0.txt)" +%s)
END=$((T0 + 36*3600))

stop_all_vms() {
  for s in $(colab sessions 2>/dev/null | sed -n 's/^\[\([^]]*\)\].*/\1/p') gpu data; do
    timeout 180 colab stop -s "$s" >/dev/null 2>&1 && echo "$(date -Iseconds) stopped VM $s" | tee -a $LOG
  done
  bash scripts/remote/ledger.sh "autopilot_end_vms_stopped" >/dev/null 2>&1 || true
}
trap 'echo "$(date -Iseconds) autopilot interrupted -> stopping VMs" | tee -a $LOG; stop_all_vms; exit 130' INT TERM

# keep Windows awake while plugged in; restored at the end
powercfg.exe /change standby-timeout-ac 0  >/dev/null 2>&1
powercfg.exe /change hibernate-timeout-ac 0 >/dev/null 2>&1

PROMPT_FILE=scripts/autopilot_prompt.txt
LIMIT_RE='(usage limit|hit your .*limit|limit · resets|rate limit|limit reached|overloaded|429)'
i=0
while [ ! -f results/r2/ALL_DONE ] && [ "$(date +%s)" -lt "$END" ]; do
  i=$((i+1))
  echo "=== r2 iteration $i  $(date -Iseconds)  (hours left: $(( (END - $(date +%s)) / 3600 ))) ===" | tee -a $LOG
  START_LINE=$(wc -l < $LOG)
  timeout 80m claude -p "$(cat "$PROMPT_FILE")" --model claude-opus-5-5 --effort high --dangerously-skip-permissions >> $LOG 2>&1
  rc=$?
  echo "--- exit code $rc  $(date -Iseconds)" | tee -a $LOG
  # back off on usage/rate limits (only look at this iteration's output); the VM queue keeps running on its own
  if tail -n +"$START_LINE" $LOG | tail -n 40 | grep -qiE "$LIMIT_RE"; then
    echo "limit hit -> sleeping 20 min (VM queue continues; budget guard runs on the VM)" | tee -a $LOG; sleep 1200; continue
  fi
  WAIT=$(cat results/r2/NEXT_WAIT_SECONDS 2>/dev/null || echo 60)
  case "$WAIT" in (*[!0-9]*|'') WAIT=60;; esac
  sleep "$WAIT"
done

# final pass if the deadline hit before ALL_DONE
if [ ! -f results/r2/ALL_DONE ]; then
  timeout 60m claude -p "ROUND-2 DEADLINE REACHED (results/r2/T0.txt + 36 h). Read CLAUDE.md, PLAN_ROUND2.md and docs/STATE.md. Immediately: write logs/STOP_QUEUE on the VM, sync whatever finished (preds/<run>/ and runs/<run>/weights/last.pt for each SYNC_READY_*), stop all Colab sessions (colab sessions; colab stop -s <each>), update results/r2/budget_ledger.csv (scripts/remote/ledger.sh), then run WP8 with what exists (gla lock2 lists missing runs with reasons; gla analyze2; gla report2; reports/r2/round2_report.md states clearly what is missing). Commit, then write results/r2/ALL_DONE." --model claude-opus-5-5 --effort high --dangerously-skip-permissions >> $LOG 2>&1
fi
# never leave a VM running/idle, whatever the agent did
stop_all_vms
powercfg.exe /change standby-timeout-ac 30  >/dev/null 2>&1
powercfg.exe /change hibernate-timeout-ac 60 >/dev/null 2>&1
echo "ROUND-2 AUTOPILOT FINISHED $(date -Iseconds) (reserve ${RESERVE_UNITS} units)" | tee -a $LOG
