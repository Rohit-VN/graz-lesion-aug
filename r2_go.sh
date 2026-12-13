#!/usr/bin/env bash
cd ~/graz-lesion-aug || exit 1
mkdir -p logs
for i in $(seq 1 16); do
  echo "=== laptop attempt $i  $(date) ===" | tee -a logs/r2_laptop_run.log
  claude -p "$(cat r2_laptop_prompt.txt)" --permission-mode auto --disallowedTools "Bash(colab *)" 2>&1 | tee -a logs/r2_laptop_run.log
  FIRST=$(head -1 docs/STATE.md)
  if echo "$FIRST" | grep -q "R2 BLOCKED"; then echo "BLOCKED - not starting GPU. $FIRST" | tee -a logs/r2_laptop_run.log; exit 1; fi
  if echo "$FIRST" | grep -q "R2 LAPTOP DONE"; then break; fi
  echo "not finished (probably usage limit) - waiting 30 min" | tee -a logs/r2_laptop_run.log
  sleep 1800
done
if ! head -1 docs/STATE.md | grep -q "R2 LAPTOP DONE"; then echo "gave up after 16 attempts" | tee -a logs/r2_laptop_run.log; exit 1; fi
if ! git tag | grep -q "prereg-v2a"; then echo "no prereg-v2a tag - not starting GPU" | tee -a logs/r2_laptop_run.log; exit 1; fi
echo "=== recheck passed, launching GPU autopilot  $(date) ===" | tee -a logs/r2_laptop_run.log
colab sessions 2>&1 | tee -a logs/r2_laptop_run.log
bash scripts/autopilot.sh
