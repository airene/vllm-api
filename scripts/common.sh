#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
CONFIG_FILE="${VLLM_CONFIG_FILE:-${PROJECT_ROOT}/config/server.env}"

if [[ -f "${CONFIG_FILE}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${CONFIG_FILE}"
    set +a
fi

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-8B-AWQ}"
MODEL_DIR="${MODEL_DIR:-models/Qwen3-8B-AWQ}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-local-chat}"
VLLM_HOST="${VLLM_HOST:-0.0.0.0}"
VLLM_PORT="${VLLM_PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"

if [[ "${MODEL_DIR}" != /* ]]; then
    MODEL_DIR="${PROJECT_ROOT}/${MODEL_DIR}"
fi

export PROJECT_ROOT MODEL_ID MODEL_DIR SERVED_MODEL_NAME
export VLLM_HOST VLLM_PORT MAX_MODEL_LEN GPU_MEMORY_UTILIZATION MAX_NUM_SEQS

