#!/usr/bin/env bash
# Launch a detached job on the VM: log /content/gla/logs/<job>.log, pid /content/gla/logs/<job>.pid
set -euo pipefail
S=${1:?session}; JOB=${2:?job_id}; CMD=${3:?command}
V=/content/gla
CMD_ESC=$(printf '%s' "$CMD" | python3 -c 'import json,sys;print(json.dumps(sys.stdin.read()))')
cat > /tmp/gla_launch_${JOB}.py <<PY
import subprocess, pathlib, os, time
log = pathlib.Path("${V}/logs/${JOB}.log"); log.parent.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, HF_HOME="${V}/hf_cache", PYTHONUNBUFFERED="1", GLA_PATHS="configs/paths_auto.yaml",
           PYTHONPATH="${V}/repo/src", MPLBACKEND="Agg")
with open(log, "ab") as fh:
    fh.write(f"\n=== launch {time.strftime('%c')}: ".encode() + ${CMD_ESC}.encode() + b"\n")
p = subprocess.Popen(["bash", "-lc", "cd ${V}/repo && " + ${CMD_ESC} + "; echo EXIT_CODE=\$?"], stdout=open(log, "ab"),
                     stderr=subprocess.STDOUT, start_new_session=True, env=env)
pathlib.Path("${V}/logs/${JOB}.pid").write_text(str(p.pid))
print("started", p.pid)
PY
colab exec -s "$S" -f /tmp/gla_launch_${JOB}.py
