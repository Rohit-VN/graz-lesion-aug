#!/usr/bin/env bash
# Round-2 budget ledger (PLAN_ROUND2 WP0.5): append one row to results/r2/budget_ledger.csv from `colab usage`
# (the same source round 1 used for results/budget.csv).  Usage: scripts/remote/ledger.sh <event> [source]
# Prints the parsed balance (or NA). The raw `colab usage` output is appended to logs/colab_usage.log.
set -u
cd "$(dirname "$0")/../.."
EV=${1:?event}; SRC=${2:-colab usage}
mkdir -p results/r2 logs
F=results/r2/budget_ledger.csv
[ -f "$F" ] || echo "time_utc,event,balance_units,source" > "$F"
RAW=$(timeout 120 colab usage 2>&1)
{ echo "=== $(date -u -Iseconds) $EV"; echo "$RAW"; } >> logs/colab_usage.log
BAL=$(printf '%s\n' "$RAW" | python3 -c '
import re, sys
t = sys.stdin.read()
# prefer a number on a line that talks about units/balance/remaining; else the first decimal number
for line in t.splitlines():
    if re.search(r"unit|balance|remain", line, re.I):
        m = re.findall(r"(\d+(?:\.\d+)?)", line)
        if m:
            print(m[0]); sys.exit()
m = re.findall(r"(\d+\.\d+)", t)
print(m[0] if m else "NA")
')
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ),$EV,$BAL,$SRC" >> "$F"
echo "$BAL"
