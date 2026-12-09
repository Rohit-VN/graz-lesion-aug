#!/usr/bin/env bash
# Laptop-side keep-alive: every 4 min run a tiny `colab exec` on each active session (prevents idle reclaim).
# Single instance (pid file logs/keepalive.pid). Stops when results/ALL_DONE exists or logs/KEEPALIVE_STOP exists.
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"
PF=logs/keepalive.pid
if [ -f $PF ] && kill -0 "$(cat $PF)" 2>/dev/null; then echo "keepalive already running ($(cat $PF))"; exit 0; fi
echo $$ > $PF
echo 'import time; print("ka", time.time())' > /tmp/gla_ka.py
while [ ! -f results/ALL_DONE ] && [ ! -f logs/KEEPALIVE_STOP ]; do
  for s in $(colab sessions 2>/dev/null | sed -n 's/^\[\([^]]*\)\].*/\1/p'); do
    out=$(timeout 120 colab exec -s "$s" -f /tmp/gla_ka.py 2>&1 | tail -1)
    echo "$(date -Iseconds) $s $out" >> logs/keepalive.log
  done
  sleep 240
done
rm -f $PF
