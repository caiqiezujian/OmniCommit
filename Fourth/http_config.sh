# Edit inside Flex_web, then run: bash Fourth/start_http.sh
CUDA_VISIBLE_DEVICES=6
ASR_MODEL='/data/yb/Code/OmniCommit/output/fourth-merged-1s-v2/v0-20261121-063241/sft-checkpoint-2721'

# Force DIRECT on the next audio turn after this many consecutive model WAITs.
RECOVERY_ENABLED=true
RECOVERY_WAIT_TURNS=5

# Edit only the last committed period in the caller's whole packet.
# All languages: below the lower threshold remove it; below the upper use a comma.
# At or above the upper threshold keep it. tail_silence in the HTTP request is seconds.
PACKET_PERIOD_TO_COMMA=false
PACKET_PERIOD_THRESHOLD_MS=150
PACKET_PERIOD_REMOVE_THRESHOLD_MS=100

# Both modes write a short events.jsonl journal for each meeting session.
# On a vLLM length limit, the journal records the discarded candidate before retry.
# detailed adds model inputs, replies and timing diagnostics in trace.jsonl.
HTTP_EVENT_LOG_MODE=readable
# With --debug-dir, set true to save WAVs in audios/ from the 11th consecutive
# model WAIT through the end of that meeting, including later DIRECT turns.
HTTP_SAVE_WAIT_AUDIO=false

# Relative paths in this configuration start in Fourth/.
HTTP_ARGS=(
  --host 0.0.0.0
  --port 18892
  --backend vllm
  --protocol speaker
  --chunk-ms 1000
  --window-seconds 60
  --discard-seconds 50
  --max-context-tokens 4352
  --max-new-tokens 512
  --prefix-caching
  --recovery-wait-turns "$RECOVERY_WAIT_TURNS"
  --max-meetings 16
  --max-in-flight 8
  --batch-size 4
  --max-packet-seconds 8
  --request-log logs/http-requests.jsonl
  --debug-dir logs/http-debug
)
case "$RECOVERY_ENABLED" in
  true) HTTP_ARGS+=(--recovery) ;;
  false) HTTP_ARGS+=(--no-recovery) ;;
  *) echo 'RECOVERY_ENABLED must be true or false' >&2; return 2 ;;
esac
