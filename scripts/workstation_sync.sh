#!/usr/bin/env bash
# ==============================================================================
# Remote Workstation Sync & Job Submission Helper (Local Laptop <-> Workstation)
#
# Keeps local laptops 100% CARLA-free & training-free while PROTECTING the
# workstation's `results/experiment_log.csv`, `.gpu_queue/`, datasets, and routes.
#
# Usage:
#   cp configs/workstation.env.example configs/workstation.env
#   bash scripts/workstation_sync.sh                      # sync code only
#   bash scripts/workstation_sync.sh --pull-results       # pull experiment_log.csv back
#   bash scripts/workstation_sync.sh M1 carla_eval -- \
#       python3 scripts/run_carla_eval.py --split dev10 --method vanilla --rho 1.0 --seeds 42 --launch-carla
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${REPO_ROOT}/configs/workstation.env"

if [ -f "${ENV_FILE}" ]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi

WS_HOST="${WORKSTATION_HOST:?Set WORKSTATION_HOST in configs/workstation.env or env}"
WS_USER="${WORKSTATION_USER:-$USER}"
WS_DIR="${WORKSTATION_REPO_DIR:-~/projects/drivesplit}"
WS_ENV="${WORKSTATION_CONDA_ENV:-drivesplit}"

if [ "${1:-}" = "--pull-results" ]; then
  echo "[sync] Pulling results/experiment_log.csv from ${WS_USER}@${WS_HOST}:${WS_DIR}"
  rsync -avz \
    "${WS_USER}@${WS_HOST}:${WS_DIR}/results/experiment_log.csv" \
    "${REPO_ROOT}/results/experiment_log.csv"
  echo "[sync] Updated local results/experiment_log.csv"
  exit 0
fi

echo "[sync] Syncing code ${REPO_ROOT} -> ${WS_USER}@${WS_HOST}:${WS_DIR}"
rsync -avz --delete \
  --exclude '.git/' \
  --exclude '.venv/' \
  --exclude '.gpu_queue/' \
  --exclude '.pytest_cache/' \
  --exclude '__pycache__/' \
  --exclude 'third_party/' \
  --exclude 'data/' \
  --exclude 'checkpoints/' \
  --exclude 'outputs/' \
  --exclude 'results/experiment_log.csv' \
  --exclude 'configs/workstation.env' \
  --exclude 'configs/routes/*.xml' \
  --exclude 'configs/routes/*.json' \
  "${REPO_ROOT}/" "${WS_USER}@${WS_HOST}:${WS_DIR}/"

if [ "$#" -ge 2 ]; then
  MEMBER="$1"
  JOB_TYPE="$2"
  shift 2
  if [ "${1:-}" = "--" ]; then
    shift
  fi
  REMOTE_CMD="$*"
  echo "[sync] Enqueueing job on workstation (${MEMBER}/${JOB_TYPE}): ${REMOTE_CMD}"
  ssh "${WS_USER}@${WS_HOST}" bash -lc "
    cd ${WS_DIR} && \
    (conda activate ${WS_ENV} 2>/dev/null || true) && \
    PYTHONPATH=. python3 scripts/workstation_queue.py submit --member ${MEMBER} --type ${JOB_TYPE} -- ${REMOTE_CMD}
  "
fi
