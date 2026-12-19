#!/usr/bin/env bash
set -euo pipefail
PORT="${PORT:-8501}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
if [[ -x "${ROOT}/.venv/bin/streamlit" ]]; then
  STREAMLIT="${ROOT}/.venv/bin/streamlit"
else
  STREAMLIT="streamlit"
fi
exec "${STREAMLIT}" run "${ROOT}/app.py" \
  --server.port "${PORT}" \
  --server.address 0.0.0.0 \
  --server.headless true \
  --browser.gatherUsageStats false
