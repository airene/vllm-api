#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

mkdir -p "${MODEL_DIR}"

echo "Downloading ${MODEL_ID} from ModelScope"
echo "Destination: ${MODEL_DIR}"

cd "${PROJECT_ROOT}"
uv run --frozen --extra server modelscope download \
    --model "${MODEL_ID}" \
    --local_dir "${MODEL_DIR}"

if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
    echo "ERROR: model download did not produce config.json" >&2
    exit 1
fi

echo "Model is ready at ${MODEL_DIR}"
