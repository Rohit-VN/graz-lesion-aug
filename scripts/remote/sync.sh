#!/usr/bin/env bash
# Sync VM outputs (paths relative to /content/gla) into mirror/ on the laptop. Incremental by mtime per session.
# GLA_SYNC_EXCL: extra tar --exclude flags, e.g. "--exclude='*.pt' --exclude='runs/*/data'" (runs/ holds ~5 GB of arm images + weights).
set -euo pipefail
cd "$(dirname "$0")/../.."
S=${1:?session}; shift
[ $# -gt 0 ] || set -- cache/meta cache/splits artifacts runs preds logs results
TS=$(date +%Y%m%d_%H%M%S); mkdir -p mirror
# one mtime baseline per (session, path set) so a partial sync never hides older files from other syncs
KEY=$(echo "$*" | md5sum | cut -c1-8)
LASTF=mirror/.last_sync_${S}_${KEY}; LAST=$(cat "$LASTF" 2>/dev/null || echo "1970-01-01T00:00:00+00:00")
NOW=$(date -u -Iseconds)
PATHS="$*"
cat > /tmp/gla_pack.py <<PY
import subprocess, os
os.chdir("/content/gla")
paths = [p for p in "${PATHS}".split() if os.path.exists(p)]
excl = "--exclude='*.tgz' --exclude='cache/img1024' --exclude='cache/native8' --exclude='raw' --exclude='*/labels.cache' --exclude='work' ${GLA_SYNC_EXCL:-}"
if paths:
    r = subprocess.run(f"tar czf /content/gla/sync_${TS}.tgz {excl} --newer-mtime='${LAST}' {' '.join(paths)}", shell=True, capture_output=True, text=True)
    print(r.stderr[-500:])
else:
    subprocess.run("tar czf /content/gla/sync_${TS}.tgz --files-from /dev/null", shell=True)
print("packed", os.path.getsize("/content/gla/sync_${TS}.tgz"))
PY
colab exec -s "$S" --timeout 600 -f /tmp/gla_pack.py
colab download -s "$S" /content/gla/sync_${TS}.tgz mirror/sync_${TS}.tgz
tar xzf mirror/sync_${TS}.tgz -C mirror && rm -f mirror/sync_${TS}.tgz
cat > /tmp/gla_rmpack.py <<PY
import os; os.remove("/content/gla/sync_${TS}.tgz")
PY
colab exec -s "$S" -f /tmp/gla_rmpack.py >/dev/null 2>&1 || true
echo "$NOW" > "$LASTF"
[ -f mirror/SYNC_LOG.md ] || echo -e "| time | session | paths |\n|---|---|---|" > mirror/SYNC_LOG.md
echo "| $TS | $S | $PATHS |" >> mirror/SYNC_LOG.md
echo "synced $S: $PATHS"
