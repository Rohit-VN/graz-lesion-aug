#!/usr/bin/env bash
# Run the demo on this laptop with the fold-0 weights from ../mirror/runs (no Hugging Face needed).
# Open http://localhost:7860 afterwards. Ctrl+C to stop.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "First run: installing packages into app/.venv (a few minutes)..."
  uv venv -q .venv --python 3.10
  VIRTUAL_ENV=$PWD/.venv uv pip install -q --index-strategy unsafe-best-match -r requirements.txt
fi
W=.local_weights
for a in A0 A1 A2 A3 A7; do mkdir -p "$W/$a"; ln -sf "$(cd .. && pwd)/mirror/runs/${a}_f0_s0/weights/last.pt" "$W/$a/last.pt"; done
echo "Starting... open http://localhost:7860 in your browser"
GLA_LOCAL_WEIGHTS=$PWD/$W exec .venv/bin/python app.py
