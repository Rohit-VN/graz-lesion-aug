#!/usr/bin/env bash
# Poll a detached job: ALIVE/EXITED + last N log lines + GPU util
S=${1:?session}; JOB=${2:?job_id}; N=${3:-40}
V=/content/gla
cat > /tmp/gla_poll_${JOB}.py <<PY
import os, pathlib, subprocess
pf = pathlib.Path("${V}/logs/${JOB}.pid")
alive = False
if pf.exists():
    pid = int(pf.read_text())
    try:
        os.kill(pid, 0)
        st = open(f"/proc/{pid}/stat").read().split()[2]
        alive = st != "Z"
    except OSError:
        alive = False
print("ALIVE" if alive else "EXITED")
print(subprocess.run("tail -n ${N} ${V}/logs/${JOB}.log", shell=True, capture_output=True, text=True).stdout)
print(subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null; df -h /content | tail -1; free -g | head -2", shell=True, capture_output=True, text=True).stdout)
PY
colab exec -s "$S" -f /tmp/gla_poll_${JOB}.py
