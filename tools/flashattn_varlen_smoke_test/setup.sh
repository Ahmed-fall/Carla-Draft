#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3.13}"
VENV_DIR="$SCRIPT_DIR/.venv"
REQ_FILE="$SCRIPT_DIR/requirements.txt"
FLASH_ATTN_WHEEL_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp313-cp313-linux_x86_64.whl"

echo "[setup] FlashAttention varlen smoke test - isolated environment setup"
echo "[setup] Directory: $SCRIPT_DIR"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "[setup] ERROR: Linux x86_64 is required for the pinned FlashAttention wheel. Found OS: $(uname -s)" >&2
  exit 1
fi

if [[ "$(uname -m)" != "x86_64" ]]; then
  echo "[setup] ERROR: Linux x86_64 is required for the pinned FlashAttention wheel. Found arch: $(uname -m)" >&2
  exit 1
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[setup] ERROR: $PYTHON_BIN was not found on PATH." >&2
  echo "[setup] Install Python 3.13 and rerun (or set PYTHON_BIN=/path/to/python3.13)." >&2
  exit 1
fi

PY_VERSION="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
PY_MAJOR_MINOR="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$PY_MAJOR_MINOR" != "3.13" ]]; then
  echo "[setup] ERROR: Python 3.13.x is required for the pinned wheel. Found: $PY_VERSION ($PYTHON_BIN)" >&2
  exit 1
fi

echo "[setup] Using Python: $PYTHON_BIN ($PY_VERSION)"
echo "[setup] Creating isolated virtual environment: $VENV_DIR"
"$PYTHON_BIN" -m venv "$VENV_DIR"

VENV_PY="$VENV_DIR/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  echo "[setup] ERROR: venv python not found at $VENV_PY" >&2
  exit 1
fi

echo "[setup] Upgrading pip/setuptools/wheel inside the venv"
"$VENV_PY" -m pip install --upgrade pip setuptools wheel

echo "[setup] Installing pinned PyTorch/NumPy from requirements.txt"
"$VENV_PY" -m pip install -r "$REQ_FILE"

echo "[setup] Checking CUDA/GPU compatibility before downloading FlashAttention wheel"
"$VENV_PY" - <<'PY'
import sys
import torch

min_cc = (8, 0)
if not torch.cuda.is_available():
    print("[setup] ERROR: CUDA is not available to PyTorch in this environment.", file=sys.stderr)
    print("[setup] FlashAttention wheel install was skipped (179 MB download avoided).", file=sys.stderr)
    print("[setup] Fix: ensure an NVIDIA GPU is present, drivers are installed, and CUDA is visible (e.g. check nvidia-smi in Linux/WSL2).", file=sys.stderr)
    raise SystemExit(1)

device_count = torch.cuda.device_count()
if device_count < 1:
    print("[setup] ERROR: torch.cuda.is_available() is True but no NVIDIA GPU device is visible.", file=sys.stderr)
    print("[setup] FlashAttention wheel install was skipped.", file=sys.stderr)
    raise SystemExit(1)

name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
print(f"[setup] Detected GPU: {name} (compute capability {major}.{minor}, devices={device_count})")
if (major, minor) < min_cc:
    print(
        f"[setup] ERROR: GPU compute capability {major}.{minor} ({name}) is below required >= 8.0 for FlashAttention-2.",
        file=sys.stderr,
    )
    print("[setup] T4 (7.5) and older GPUs are not supported. FlashAttention wheel install was skipped.", file=sys.stderr)
    raise SystemExit(1)
PY

echo "[setup] Installing exact FlashAttention wheel"
echo "[setup] Wheel: $FLASH_ATTN_WHEEL_URL"
"$VENV_PY" -m pip install --no-deps "$FLASH_ATTN_WHEEL_URL"

echo "[setup] Verifying imports (torch, numpy, flash_attn)"
"$VENV_PY" - <<'PY'
import numpy
import torch
import flash_attn
print("numpy", numpy.__version__)
print("torch", torch.__version__)
print("flash_attn", getattr(flash_attn, "__version__", "unknown"))
PY

echo "[setup] PASS: environment is ready."
echo "[setup] Next: bash run_test.sh"
