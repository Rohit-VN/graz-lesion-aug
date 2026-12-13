#!/usr/bin/env bash
# ROUND-2 VM chain (PLAN_ROUND2 WP6 -> WP7), launched detached from /content/gla/repo by scripts/remote/restore_r2.sh:
#     bash scripts/remote/r2_chain.sh <budget_units> [rate]
# budget_units = compute-unit balance at VM start minus the 6-unit reserve (the queue guard spends at most this from
# logs/VM_START on). Resumable: each step leaves logs/r2chain_<step>.done and every gla command skips finished work.
# A failing optional step logs STEP_FAILED and the chain continues; a failing required step aborts (exit 1).
set -u
BUDGET=${1:?budget_units (balance at VM start - 6)}; RATE=${2:-2.73}
G=/content/gla; L=$G/logs; mkdir -p $L $G/results/r2
export GLA_PATHS=configs/paths_auto.yaml PYTHONPATH=$G/repo/src MPLBACKEND=Agg PYTHONUNBUFFERED=1
[ -f $L/VM_START ] || python3 -c 'import time; print(time.time())' > $L/VM_START
gla() { python -m gla.cli "$@"; }
step() {  # step <name> <required 0|1> <command...>
  local n=$1 req=$2; shift 2
  if [ -f $L/r2chain_$n.done ]; then echo "== $n done, skip"; return 0; fi
  if [ -f $L/STOP_QUEUE ]; then echo "STOP_QUEUE present -> chain stops before $n"; exit 0; fi
  echo "== $n $(date -u +%FT%TZ)"
  if "$@"; then date -u +%FT%TZ > $L/r2chain_$n.done; return 0; fi
  echo "STEP_FAILED $n"
  if [ "$req" = 1 ]; then echo "required step $n failed -> abort"; exit 1; fi
  return 1
}

# 1. data restore (faster pipeline, splits byte-equality assert) + artefact verification vs the laptop inventory
step versions 0 gla versions
step r2data 1 gla r2data
step r2verify 1 gla r2verify
# 2. lists, hard-negative mining with round-1 A1 weights, sheets for the laptop (H1, H3)
step r2lists_inner 1 gla r2lists --stage inner
step mine 1 gla mine --fold 0 --fold 1 --fold 2
step r1fpsheet 0 gla r1fpsheet
touch $L/SYNC_READY_hn
# 3. GRAZ8 pretrain on the GPU; 4. CPU side jobs in parallel (nice): sites regeneration + verification, CP-null
#    control, audit kit, lesion-only memorisation recheck
( nice -n 10 bash -c '
  for f in 0 1 2; do python -m gla.cli sites --fold $f || echo "STEP_FAILED sites f$f"; done
  python -m gla.cli sites-verify || echo "STEP_FAILED sites-verify"
  python -m gla.cli cpnull || echo "STEP_FAILED cpnull"
  python -m gla.cli audit-kit || echo "STEP_FAILED audit-kit"
  python -m gla.cli memo-recheck || echo "STEP_FAILED memo-recheck"
  date -u +%FT%TZ > '"$L"'/r2chain_cpu_side.done' > $L/r2_cpu_side.log 2>&1 ) &
CPU_PID=$!
step pretrain 1 gla pretrain --fold 0 --fold 1 --fold 2
step pretrain_decide 1 gla pretrain-decide
# 5. hard-negative exclusions (rule 4.6-2): the laptop may upload /content/gla/repo/docs/r2_hn_exclusions.txt until
#    the pretrain has finished (= now); without the file all 500 are kept
step r2lists_final 1 gla r2lists --stage final
touch $L/SYNC_READY_lists
# 6. inner runs (folds 0, 1; 60 epochs, checkpoints every 10) -> epoch rule 4.6-3
step inner_f0 1 gla train --arm S5 --fold 0 --inner --epochs 60 --save-period -1 --ckpt-every 10
step inner_f1 1 gla train --arm S5 --fold 1 --inner --epochs 60 --save-period -1 --ckpt-every 10
step inner_eval 1 gla inner-eval
step inner_decide 1 gla inner-decide
touch $L/SYNC_READY_inner
# wait for the CPU side jobs (cpnull is needed by every queue run's fp_cpnull prediction)
wait $CPU_PID 2>/dev/null || true
# 7. fp_cpnull of the round-1 s0 weights (outputs under preds/r1cpnull/<run>/; round-1 preds dirs untouched)
r1cp() { local ok=0; for a in A0 A1 A2 A3 A7; do for f in 0 1 2; do
  gla predict --run ${a}_f${f}_s0 --fold $f --split fp_cpnull --out-sub r1cpnull/${a}_f${f}_s0 || ok=1; done; done; return $ok; }
step r1_cpnull 0 r1cp
# 8. harmonisation pilot grid (rule 4.6-4; synced for the optional rating H4)
step harm_pilot 0 gla harm-pilot
touch $L/SYNC_READY_setup
# 9. hand over to the queue on the same VM (budget guard inside; writes QUEUE_R2_DONE)
step queue 0 gla queue run --queue configs/queue_r2.yaml --budget-units "$BUDGET" --rate "$RATE"
date -u +%FT%TZ > $L/R2_CHAIN_DONE
echo "== R2_CHAIN_DONE $(date -u +%FT%TZ)"
