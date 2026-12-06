#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if (( $# == 0 )); then
  source ./web_config.sh
  export CUDA_VISIBLE_DEVICES
  if [[ -n ${NEMOTRON_MODEL_DIR:-} ]]; then
    WEB_ARGS+=(--nemotron-model-dir "$NEMOTRON_MODEL_DIR" --nemotron-device "${NEMOTRON_DEVICE:-cuda:0}")
    if [[ -n ${NEMOTRON_PYTHON:-} ]]; then WEB_ARGS+=(--nemotron-python "$NEMOTRON_PYTHON"); fi
    if [[ -n ${NEMOTRON_CUDA_VISIBLE_DEVICES:-} ]]; then WEB_ARGS+=(--nemotron-cuda-visible-devices "$NEMOTRON_CUDA_VISIBLE_DEVICES"); fi
  elif [[ -n ${MOSS_MODEL_DIR:-} ]]; then
    WEB_ARGS+=(--moss-model-dir "$MOSS_MODEL_DIR" --moss-device "${MOSS_DEVICE:-cpu}")
    if [[ -n ${MOSS_PYTHON:-} ]]; then WEB_ARGS+=(--moss-python "$MOSS_PYTHON"); fi
    if [[ -n ${MOSS_CUDA_VISIBLE_DEVICES:-} ]]; then WEB_ARGS+=(--moss-cuda-visible-devices "$MOSS_CUDA_VISIBLE_DEVICES"); fi
  fi
  if [[ -n "$SILERO_VAD_MODEL" ]]; then
    if [[ ! -f "$SILERO_VAD_MODEL" || ! -r "$SILERO_VAD_MODEL" ]]; then
      echo "Silero model is missing or unreadable: $SILERO_VAD_MODEL. Set its container path in Fourth/web_config.sh, or set SILERO_VAD_MODEL='' to run without the silence filter." >&2
      exit 2
    fi
    WEB_ARGS+=(--silero-vad-model "$SILERO_VAD_MODEL" --silero-quiet-threshold "$SILERO_QUIET_THRESHOLD")
  fi
  exec "${PYTHON:-python3}" tools/serve_web.py --model "$ASR_MODEL" "${WEB_ARGS[@]}"
fi
model="$1"
shift
exec "${PYTHON:-python3}" tools/serve_web.py --model "$model" --host 0.0.0.0 "$@"
