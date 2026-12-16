#!/usr/bin/env bash
# ==============================================================================
# DriveSPLIT Python Environment Setup (Local Dev Laptop vs Shared GPU Workstation)
#
# Usage:
#   bash scripts/setup_env.sh --mode local        # Laptop dev & short unit tests (NO CARLA)
#   bash scripts/setup_env.sh --mode workstation  # Full 24 GB+ GPU workstation (CARLA + train + profile)
# ==============================================================================
set -euo pipefail

MODE="local"
if [ "${1:-}" = "--mode" ] && [ -n "${2:-}" ]; then
  MODE="$2"
fi

ENV_NAME="${DRIVESPLIT_ENV_NAME:-drivesplit}"
if [ "${MODE}" = "workstation" ]; then
  PY_VER="${DRIVESPLIT_PY_VER:-3.10}"
else
  PY_VER="${DRIVESPLIT_PY_VER:-3.12}"
fi
CUDA_INDEX="${TORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cu128}"

echo "[DriveSPLIT] Setting up '${ENV_NAME}' (mode=${MODE}, Python ${PY_VER})..."

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    conda create -y -n "${ENV_NAME}" "python=${PY_VER}"
  fi
  conda activate "${ENV_NAME}"
else
  echo "[DriveSPLIT] conda not found; creating local venv at .venv"
  python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

python -m pip install --upgrade pip wheel setuptools
if [ "${MODE}" = "workstation" ]; then
  python -m pip install torch torchvision --index-url "${CUDA_INDEX}"
  python -m pip install -r requirements.txt
else
  echo "[DriveSPLIT] Local mode: installing lightweight editable package + dev tools (no CARLA)."
  python -m pip install -e ".[dev]"
fi
python -m pip install -e ".[dev]"

echo "[DriveSPLIT] Setup complete (mode=${MODE})!"
echo "Run local verification:"
echo "  pytest -q"
echo "  python3 scripts/verify_latency_wrapper.py"
echo "  python3 scripts/check_interface.py"
