#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
.venv/bin/python -m uvicorn backend.api:app --host 127.0.0.1 --port 8765 &
backend_pid=$!
trap 'kill "$backend_pid" 2>/dev/null || true' EXIT
npm --prefix frontend run dev
