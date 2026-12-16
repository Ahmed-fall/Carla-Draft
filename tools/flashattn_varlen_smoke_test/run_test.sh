#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_PY="$SCRIPT_DIR/.venv/bin/python"

if [[ ! -x "$VENV_PY" ]]; then
  echo "[run] ERROR: .venv not found at $VENV_PY" >&2
  echo "[run] Run setup first: bash setup.sh" >&2
  exit 1
fi

echo "[run] Running preflight checks"
if ! "$VENV_PY" "$SCRIPT_DIR/preflight.py"; then
  echo "[run] ERROR: preflight failed. Smoke test will not run." >&2
  exit 1
fi

echo "[run] Preflight passed. Running FlashAttention varlen smoke test"
"$VENV_PY" "$SCRIPT_DIR/test_varlen_attention.py"
