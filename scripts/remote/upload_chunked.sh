#!/usr/bin/env bash
# Chunked, retried, parallel upload of one large file to a Colab session:
#     bash scripts/remote/upload_chunked.sh <session> <local_file> <remote_file> [chunk=8M] [parallel=2]
# Why: `colab upload` holds the whole file in RAM (a 1.27 GB tarball was OOM-killed on the 3.8 GB laptop) and its
# single HTTP write times out after ~30 s (measured ~1.1 MB/s uplink: 15 MB ok in 13 s, 50 MB failed at 32 s).
# The remote parts are concatenated and the size is checked on the VM.
set -euo pipefail
S=${1:?session}; SRC=${2:?local file}; DST=${3:?remote file}; CH=${4:-8M}; PAR=${5:-2}
W=$(mktemp -d /tmp/gla_chunks.XXXXXX)
split -b "$CH" -d -a 4 "$SRC" "$W/part_"
N=$(ls "$W" | wc -l); SIZE=$(stat -c %s "$SRC")
export S DST W
up1() {  # retry each part up to 6 times
  local p=$1 b; b=$(basename "$p")
  for t in 1 2 3 4 5 6; do
    if timeout 180 colab upload -s "$S" "$p" "${DST}.${b}" 2>&1 | grep -q "Uploaded"; then return 0; fi
    sleep $((t * 5))
  done
  echo "FAILED $b"; return 1
}
export -f up1
ls "$W"/part_* | xargs -P "$PAR" -I{} bash -c 'up1 {}'
cat > "$W/join.py" <<PY
import glob, os, subprocess
parts = sorted(glob.glob("${DST}.part_*"))
assert len(parts) == $N, ("parts on VM", len(parts), "expected", $N)
subprocess.run("cat ${DST}.part_* > ${DST} && rm -f ${DST}.part_*", shell=True, check=True)
assert os.path.getsize("${DST}") == $SIZE, ("size", os.path.getsize("${DST}"), $SIZE)
print("joined", len(parts), "parts", $SIZE, "bytes")
PY
colab exec -s "$S" -f "$W/join.py"
rm -rf "$W"
