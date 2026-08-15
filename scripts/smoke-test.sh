#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

BASE_URL="${VLLM_BASE_URL:-http://127.0.0.1:${VLLM_PORT}}"

echo "Checking ${BASE_URL}/health"
curl --fail --silent --show-error "${BASE_URL}/health" >/dev/null

cd "${PROJECT_ROOT}"
VLLM_BASE_URL="${BASE_URL}/v1" VLLM_MODEL="${SERVED_MODEL_NAME}" \
    uv run --frozen --extra server vllm-api-chat \
    --no-thinking \
    --max-tokens 64 \
    "只回答一个数字：9.11 和 9.8 哪个更大？"

if [[ "${RUN_THINKING_SMOKE:-0}" == "1" ]]; then
    VLLM_BASE_URL="${BASE_URL}/v1" VLLM_MODEL="${SERVED_MODEL_NAME}" \
        uv run --frozen --extra server vllm-api-chat \
        --thinking \
        --max-tokens 512 \
        "9.11 和 9.8 哪个更大？请先推理再给出结论。"
fi
