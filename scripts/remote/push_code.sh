#!/usr/bin/env bash
# Push code to a Colab session: tar -> upload -> extract to /content/gla/repo -> pip install (lock if present) + -e
set -euo pipefail
cd "$(dirname "$0")/../.."
S=${1:?session}
git rev-parse HEAD > GIT_SHA; (git diff --quiet && git diff --cached --quiet) && echo clean > GIT_DIRTY || echo dirty > GIT_DIRTY
tar czf /tmp/gla_code.tgz src configs scripts env tests pyproject.toml Makefile GIT_SHA GIT_DIRTY
colab upload -s "$S" /tmp/gla_code.tgz /content/gla_code.tgz
cat > /tmp/gla_install.py <<'PY'
import subprocess, pathlib
R = "/content/gla/repo"
subprocess.run(f"mkdir -p /content/gla/{{logs,raw,cache,artifacts,runs,preds,results,hf_cache}} && rm -rf {R}/src && mkdir -p {R} && tar xzf /content/gla_code.tgz -C {R}", shell=True, check=True, executable="/bin/bash")
lock = pathlib.Path(f"{R}/env/requirements.lock.txt")
req = lock if lock.exists() and lock.stat().st_size > 0 else pathlib.Path(f"{R}/env/requirements.in")
r = subprocess.run(f"pip install -q -r {req} && pip install -q -e {R} --no-deps", shell=True, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
print("installed rc=", r.returncode, "from", req.name)
PY
colab exec -s "$S" --timeout 900 -f /tmp/gla_install.py
