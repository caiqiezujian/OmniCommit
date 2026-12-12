#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if (( $# == 0 )); then
  source ./web_config.sh
  export CUDA_VISIBLE_DEVICES
  exec "${PYTHON:-python3}" tools/serve_web.py --model "$ASR_MODEL" "${WEB_ARGS[@]}"
fi
model="$1"
shift
exec "${PYTHON:-python3}" tools/serve_web.py --model "$model" --host 0.0.0.0 "$@"
