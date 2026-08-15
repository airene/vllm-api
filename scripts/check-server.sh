#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

failed=0

check_command() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "ERROR: required command not found: $1" >&2
        failed=1
    fi
}

echo "System: $(uname -srm)"
if [[ "$(uname -s)" != "Linux" ]]; then
    echo "ERROR: vLLM server deployment in this project requires Linux." >&2
    failed=1
fi
if [[ "$(uname -m)" != "x86_64" ]]; then
    echo "ERROR: the locked vLLM server dependency targets x86_64." >&2
    failed=1
fi

check_command uv
check_command nvidia-smi
check_command curl

if command -v nvidia-smi >/dev/null 2>&1; then
    echo
    echo "GPU:"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    if ! nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "Tesla T4"; then
        echo "WARNING: Tesla T4 was not detected; review the deployment parameters." >&2
    fi
fi

if command -v free >/dev/null 2>&1; then
    echo
    echo "Memory:"
    free -h
fi

echo
echo "Disk containing project/model directory:"
df -h "${PROJECT_ROOT}"

if [[ "${failed}" -ne 0 ]]; then
    exit 1
fi

echo
echo "Static server checks passed. Run uv sync, then download and serve the model."

