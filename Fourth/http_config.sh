# Edit inside Flex_web, then run: bash Fourth/start_http.sh
CUDA_VISIBLE_DEVICES=6
ASR_MODEL='/data/yb/Code/OmniCommit/output/fourth-merged-1s-v2/v0-20261121-063241/sft-checkpoint-2721'

# Force DIRECT on the next audio turn after this many consecutive model WAITs.
RECOVERY_ENABLED=true
RECOVERY_WAIT_TURNS=5

# Count nonempty rounds containing only copies of the same phrase. WAIT preserves the count.
REPETITION_TURNS=3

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
  --repetition-turns "$REPETITION_TURNS"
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
