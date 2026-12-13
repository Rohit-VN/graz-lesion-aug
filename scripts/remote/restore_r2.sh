#!/usr/bin/env bash
# ROUND-2 VM start (laptop side; used by the autopilot for WP6, and again if the VM is recycled):
#     bash scripts/remote/restore_r2.sh <session> <balance_units_now> [GPU]
# new L4 session -> push code -> upload mirror reference + artefacts (meta, splits, synth pools, round-1 weights,
# fold lists; NOT round-1 preds) -> launch the resumable chain detached with budget = balance - 6.
# Requires the tag prereg-v2a (no GPU work before the pre-registration).
set -euo pipefail
cd "$(dirname "$0")/../.."
S=${1:?session}; BAL=${2:?current balance (units)}; GPU=${3:-L4}
git rev-parse -q --verify refs/tags/prereg-v2a >/dev/null || { echo "prereg-v2a tag missing -> refusing"; exit 1; }
BUDGET=$(python3 -c "print(round(float('$BAL') - 6.0, 2))")
if ! colab sessions 2>/dev/null | grep -q "^\[$S\]"; then colab new -s "$S" --gpu "$GPU"; fi
bash scripts/remote/push_code.sh "$S"
TS=$(date +%Y%m%d_%H%M%S)
( cd mirror && tar czf /tmp/gla_r2_up_${TS}.tgz cache/meta cache/splits artifacts/synth artifacts/supp \
    $(ls -d runs/A{0,1,2,3,7}_f{0,1,2}_s0/weights/last.pt runs/A{0,1,2,3,7}_f{0,1,2}_s0/manifest.json \
          runs/A{0,1,2,3,7}_f{0,1,2}_s0/DONE 2>/dev/null) \
    $(ls -d artifacts/r2 artifacts/pretrain runs/S* runs/A?_f?_s1 preds/S* preds/A?_f?_s1 2>/dev/null) )
# chunked upload (scripts/remote/upload_chunked.sh): `colab upload` holds the file in RAM and times out after ~30 s
bash scripts/remote/upload_chunked.sh "$S" /tmp/gla_r2_up_${TS}.tgz /content/gla_r2_up.tgz 8M 2
cat > /tmp/gla_r2_unpack.py <<'PY'
import subprocess
subprocess.run("mkdir -p /content/gla/repo/docs && tar xzf /content/gla_r2_up.tgz -C /content/gla --skip-old-files && rm -f /content/gla_r2_up.tgz",
               shell=True, check=True)
print("unpacked")
PY
colab exec -s "$S" -f /tmp/gla_r2_unpack.py
[ -f docs/r2_hn_exclusions.txt ] && colab upload -s "$S" docs/r2_hn_exclusions.txt /content/gla/repo/docs/r2_hn_exclusions.txt || true
bash scripts/remote/launch.sh "$S" r2chain "bash scripts/remote/r2_chain.sh $BUDGET 2.73"
rm -f /tmp/gla_r2_up_${TS}.tgz
echo "r2 chain launched on $S with budget $BUDGET units (balance $BAL - 6); poll: scripts/remote/poll.sh $S r2chain"
