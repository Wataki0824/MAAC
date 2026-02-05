#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
IMAGE_NAME="${IMAGE_NAME:-maac:py310}"

if [ "$#" -eq 0 ]; then
  CMD=(bash)
else
  CMD=("$@")
fi

docker run --gpus all -it --rm \
  -v "${ROOT_DIR}/MAAC:/workspace/MAAC" \
  -v "${ROOT_DIR}/multiagent-particle-envs:/workspace/multiagent-particle-envs" \
  -e SUPPRESS_MA_PROMPT=1 \
  "${IMAGE_NAME}" \
  "${CMD[@]}"
