#!/usr/bin/env bash
# On-VM chain after the core overnight queue (run via launch.sh from /content/gla/repo):
# wait for the queue pid -> empty inpaints (fp + train) -> re-predict fp_empty for finished core runs (the first
# empty step had crashed, so those predictions covered 0 images) -> F5 judge + detector-as-judge -> supplement crops
# -> optional A7 (only before T0+18 h; plan F4) -> POST_DONE marker. Each step is idempotent / skips finished work.
set -u
QPID=${1:-}; A7_DEADLINE=${2:-2026-12-10T03:38:00Z}
L=/content/gla/logs
if [ -n "$QPID" ]; then while kill -0 "$QPID" 2>/dev/null; do sleep 60; done; fi
cp $L/queue_status.md $L/queue_status_core.md 2>/dev/null || true
echo "== empty $(date -u)"; python -m gla.cli empty || echo "STEP_FAILED empty"
for a in A0 A1 A2 A3; do for f in 0 1 2; do
  r=${a}_f${f}_s0
  if [ -f /content/gla/runs/$r/DONE ]; then echo "== fp_empty $r"; python -m gla.cli predict --run $r --fold $f --split fp_empty || echo "STEP_FAILED fp_empty $r"; fi
done; done
echo "== judge $(date -u)"; python -m gla.cli judge || echo "STEP_FAILED judge"
echo "== dajpred $(date -u)"; python -m gla.cli dajpred || echo "STEP_FAILED dajpred"
echo "== supcrops $(date -u)"; python -m gla.cli supcrops || echo "STEP_FAILED supcrops"
if [ "$(date -u +%s)" -lt "$(date -u -d "$A7_DEADLINE" +%s)" ]; then
  echo "== A7 queue $(date -u)"; python -m gla.cli queue run --queue configs/queue_a7.yaml || echo "STEP_FAILED A7"
else echo "SKIP_A7 past deadline $A7_DEADLINE"; fi
date -u > $L/POST_DONE; echo "== POST_DONE $(date -u)"
