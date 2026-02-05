#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
IMAGE_NAME="${IMAGE_NAME:-maac:py310}"

docker build -f "${ROOT_DIR}/MAAC/Dockerfile" -t "${IMAGE_NAME}" "${ROOT_DIR}"
