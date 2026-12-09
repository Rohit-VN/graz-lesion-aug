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
raw = subprocess.run("tail -c 200000 ${V}/logs/${JOB}.log", shell=True, capture_output=True, timeout=60).stdout
txt = raw.decode("utf-8", "replace").replace("\\r", "\\n")  # tqdm bars: CR-separated, may split UTF-8 chars
print("\\n".join([l for l in txt.split("\\n") if l.strip()][-${N}:]))
print(subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null; df -h /content | tail -1; free -g | head -2", shell=True, capture_output=True, text=True, timeout=60).stdout)
PY
colab exec -s "$S" --timeout 120 -f /tmp/gla_poll_${JOB}.py
