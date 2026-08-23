#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
    echo "ERROR: model not found at ${MODEL_DIR}" >&2
    echo "Run scripts/download-model.sh first." >&2
    exit 1
fi

# Serving from an explicit local path prevents accidental Hugging Face downloads.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "Starting ${SERVED_MODEL_NAME} from ${MODEL_DIR}"
echo "OpenAI base URL: http://${VLLM_HOST}:${VLLM_PORT}/v1"
echo "Attention backend: ${ATTENTION_BACKEND}"

cd "${PROJECT_ROOT}"
exec uv run --frozen --extra server vllm serve "${MODEL_DIR}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --host "${VLLM_HOST}" \
    --port "${VLLM_PORT}" \
    --quantization awq_marlin \
    --dtype half \
    --attention-backend "${ATTENTION_BACKEND}" \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --generation-config vllm \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --max-num-seqs "${MAX_NUM_SEQS}"
