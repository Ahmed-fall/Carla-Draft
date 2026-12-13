#!/usr/bin/env bash
# ==============================================================================
# DriveSPLIT Python Environment Setup (All 6 Members)
# Creates a Python 3.8 (CARLA 0.9.15 native) or 3.10 conda/venv environment,
# installs PyTorch + pinned requirements + editable `drivesplit` package.
# ==============================================================================
set -euo pipefail

ENV_NAME="${DRIVESPLIT_ENV_NAME:-drivesplit}"
PY_VER="${DRIVESPLIT_PY_VER:-3.8}"
CUDA_INDEX="${TORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cu121}"

echo "[DriveSPLIT] Setting up environment '${ENV_NAME}' (Python ${PY_VER})..."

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
python -m pip install torch torchvision --index-url "${CUDA_INDEX}"
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"

echo "[DriveSPLIT] Environment setup complete!"
echo "Verify interface & latency wrapper with:"
echo "  pytest -q"
echo "  python scripts/verify_latency_wrapper.py"
echo "  python scripts/check_interface.py"
