#!/usr/bin/env bash
# Prints PIDs of `claude -p` iteration processes that are NOT ancestors of the caller (i.e. a concurrent/orphaned
# iteration). Exit 0 if one exists, 1 otherwise. Used by the autopilot prompt to avoid two agents editing the repo.
anc=" "; p=$$
while [ -n "$p" ] && [ "$p" != "0" ] && [ "$p" != "1" ]; do anc="$anc$p "; p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' '); done
found=1
for pid in $(pgrep -f "^claude -p You are one iteration"); do
  case "$anc" in *" $pid "*) ;; *) echo "$pid $(ps -o lstart= -p "$pid")"; found=0;; esac
done
exit $found
