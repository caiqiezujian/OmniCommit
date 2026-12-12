#!/usr/bin/env bash
# No arguments: launch http_config.sh in the background. Use --foreground for a supervisor.
set -euo pipefail
foreground=false
if [[ ${1:-} == --foreground ]]; then
  foreground=true
  shift
fi
if (( $# == 0 )); then
  cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
  source ./http_config.sh
  export CUDA_VISIBLE_DEVICES
  if [[ -v HTTP_ENFORCE_EAGER ]]; then
    case "$HTTP_ENFORCE_EAGER" in
      true) HTTP_ARGS+=(--enforce-eager) ;;
      false) HTTP_ARGS+=(--no-enforce-eager) ;;
      *) echo 'HTTP_ENFORCE_EAGER must be true or false' >&2; exit 2 ;;
    esac
  fi
  if [[ -v HTTP_SPEAKER_DELAY_ENABLED ]]; then
    case "$HTTP_SPEAKER_DELAY_ENABLED" in
      true) HTTP_ARGS+=(--speaker-delay) ;;
      false) HTTP_ARGS+=(--no-speaker-delay) ;;
      *) echo 'HTTP_SPEAKER_DELAY_ENABLED must be true or false' >&2; exit 2 ;;
    esac
  fi
  if [[ -v HTTP_EVENT_LOG_MODE ]]; then
    HTTP_ARGS+=(--event-log-mode "$HTTP_EVENT_LOG_MODE")
  fi
  case "${HTTP_SAVE_WAIT_AUDIO:-false}" in
    true) HTTP_ARGS+=(--save-wait-audio) ;;
    false) ;;
    *) echo 'HTTP_SAVE_WAIT_AUDIO must be true or false' >&2; exit 2 ;;
  esac
  server=("${PYTHON:-python3}" tools/serve_http.py --model "$ASR_MODEL" "${HTTP_ARGS[@]}")
  if [[ $foreground == true ]]; then
    exec "${server[@]}"
  fi
  for program in nohup "${server[0]}"; do
    command -v "$program" >/dev/null || { echo "Missing executable: $program" >&2; exit 127; }
  done
  mkdir -p -- logs
  server_log="$PWD/logs/http-server.log"
  # Open in the parent so an unwritable log is reported to the caller before we fork.
  exec 3>>"$server_log"
  PYTHONUNBUFFERED=1 nohup "${server[@]}" </dev/null >&3 2>&1 3>&- &
  printf 'OmniCommit HTTP launching in background. PID=%s\nLog: %s\n' "$!" "$server_log"
  exit 0
fi
model="$1"
shift
exec "${PYTHON:-python3}" "$(dirname -- "${BASH_SOURCE[0]}")/tools/serve_http.py" \
  --model "$model" --host 0.0.0.0 "$@"
