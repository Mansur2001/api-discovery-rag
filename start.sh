#!/usr/bin/env bash
set -euo pipefail
PORT="${PORT:-8000}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
if [[ -x "${ROOT}/.venv/bin/uvicorn" ]]; then
  UVICORN="${ROOT}/.venv/bin/uvicorn"
else
  UVICORN="uvicorn"
fi
exec "${UVICORN}" api:app --host 0.0.0.0 --port "${PORT}"
