#!/usr/bin/env bash
# Restore a pruned VM: new session -> push code -> rebuild data cache -> upload mirrored artifacts.
# Relaunching the interrupted job is done by the caller (DONE markers / last.pt make it resume).
set -euo pipefail
cd "$(dirname "$0")/../.."
S=${1:?session}; GPU=${2:-L4}
colab stop -s "$S" >/dev/null 2>&1 || true
if [ "$GPU" = "cpu" ]; then colab new -s "$S"; else colab new -s "$S" --gpu "$GPU"; fi
bash scripts/remote/push_code.sh "$S"
bash scripts/remote/launch.sh "$S" restore_data "python -m gla.cli data all"
# upload mirrored artifacts (small; not raw/cache images)
TS=$(date +%Y%m%d_%H%M%S)
( cd mirror && tar czf /tmp/gla_restore_${TS}.tgz $(ls -d cache/meta cache/splits artifacts runs preds results 2>/dev/null) )
colab upload -s "$S" /tmp/gla_restore_${TS}.tgz /content/gla_restore.tgz
cat > /tmp/gla_unpack.py <<'PY'
import subprocess; subprocess.run("mkdir -p /content/gla && tar xzf /content/gla_restore.tgz -C /content/gla --skip-old-files", shell=True, check=True); print("restored")
PY
colab exec -s "$S" -f /tmp/gla_unpack.py
echo "restore: data rebuild running as job restore_data; poll with scripts/remote/poll.sh $S restore_data"
