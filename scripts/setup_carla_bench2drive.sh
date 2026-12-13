#!/usr/bin/env bash
# ==============================================================================
# Member 1 Workstation Setup: CARLA 0.9.15 + Bench2Drive + SimLingo
# Downloads/links external repos into third_party/, pins commits, fetches
# pretrained SimLingo weights (NOT the 600 GB dataset), and prepares route splits.
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY="${REPO_ROOT}/third_party"
mkdir -p "${THIRD_PARTY}" "${REPO_ROOT}/checkpoints" "${REPO_ROOT}/configs/routes"

SIMLINGO_DIR="${SIMLINGO_ROOT:-${THIRD_PARTY}/simlingo}"
BENCH2DRIVE_DIR="${BENCH2DRIVE_ROOT:-${THIRD_PARTY}/Bench2Drive}"
CARLA_DIR="${CARLA_ROOT:-${THIRD_PARTY}/CARLA_0.9.15}"

echo "=== [1/4] Cloning / updating RenzKa/simlingo ==="
if [ ! -d "${SIMLINGO_DIR}/.git" ]; then
  git clone https://github.com/RenzKa/simlingo.git "${SIMLINGO_DIR}"
fi
SIMLINGO_SHA="$(git -C "${SIMLINGO_DIR}" rev-parse HEAD)"
echo "  Pinned simlingo commit: ${SIMLINGO_SHA}"

echo "=== [2/4] Cloning / updating Thinklab-SJTU/Bench2Drive ==="
if [ ! -d "${BENCH2DRIVE_DIR}/.git" ]; then
  git clone https://github.com/Thinklab-SJTU/Bench2Drive.git "${BENCH2DRIVE_DIR}"
fi
B2D_SHA="$(git -C "${BENCH2DRIVE_DIR}" rev-parse HEAD)"
echo "  Pinned Bench2Drive commit: ${B2D_SHA}"

echo "=== [3/4] Checking CARLA 0.9.15 installation ==="
if [ ! -f "${CARLA_DIR}/CarlaUE4.sh" ]; then
  echo "  CARLA 0.9.15 not found at ${CARLA_DIR}."
  echo "  Install CARLA 0.9.15 from the official release tarball:"
  echo "    mkdir -p ${CARLA_DIR} && cd ${CARLA_DIR}"
  echo "    wget https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_0.9.15.tar.gz"
  echo "    tar -xzf CARLA_0.9.15.tar.gz && rm CARLA_0.9.15.tar.gz"
  echo "  Or export CARLA_ROOT=/path/to/CARLA_0.9.15 before running evaluations."
else
  echo "  Found CARLA 0.9.15 at ${CARLA_DIR}"
fi

echo "=== [4/4] Generating Dev10 and Stratified 44-route splits ==="
B2D_XML="${BENCH2DRIVE_DIR}/leaderboard/data/bench2drive220.xml"
if [ -f "${B2D_XML}" ]; then
  python3 "${REPO_ROOT}/scripts/prepare_route_splits.py" \
    --source-xml "${B2D_XML}" \
    --output-dir "${REPO_ROOT}/configs/routes" \
    --seed 42
else
  echo "  Bench2Drive XML not found at ${B2D_XML} yet."
  echo "  Locate bench2drive220.xml and run:"
  echo "    python3 scripts/prepare_route_splits.py --source-xml <path/to/bench2drive220.xml>"
fi

echo ""
echo "=== Pretrained SimLingo Weights (Hugging Face RenzKa/simlingo) ==="
echo "Download ONLY the pretrained model checkpoint (~2-4 GB), NOT the 600 GB dataset:"
echo "  huggingface-cli download RenzKa/simlingo --include 'simlingo/*' --local-dir ${REPO_ROOT}/checkpoints/simlingo"
echo ""
echo "Record these pinned SHAs in config.yaml -> upstream_pins:"
echo "  simlingo_commit: \"${SIMLINGO_SHA}\""
echo "  bench2drive_commit: \"${B2D_SHA}\""
