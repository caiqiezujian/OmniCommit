# Edit this file inside Flex_web, then launch with bash start_server.sh.
CUDA_VISIBLE_DEVICES=6
ASR_MODEL='/data/yb/Code/OmniCommit/output/fourth-merged-1s-v2/v0-20261121-063241/sft-checkpoint-2721'

# 连续 5 轮自然 WAIT，当轮合听最近 5 轮。仍等待时，每来一轮前移一次，出字后恢复增量推理。
RECOVERY_ENABLED=true
RECOVERY_WAIT_TURNS=5

# The deployed Web UI sends audio to Omni with pre-decode silence filtering off.
# To enable Silero explicitly, set this to the ONNX file inside the container.
SILERO_VAD_MODEL=''
# Frames scoring above this value keep the current ASR turn eligible for decoding.
SILERO_QUIET_THRESHOLD=0.10

WEB_ARGS=(
  # 取消下一行注释，每次在音频后提醒模型按原语言转录。注释或删除该行即可关闭。
  # --audio-prompt-reminder
  --backend vllm
  --protocol speaker
  --chunk-ms 1000
  --window-seconds 60
  --discard-seconds 50
  --max-context-tokens 4352
  --max-new-tokens 512
  --recovery-wait-turns "$RECOVERY_WAIT_TURNS"
  --host 0.0.0.0
  --port 18895
  --https-host 10.185.1.71
  --cert-dir /data06/yb/Code/OmniCommit/certs
)
case "$RECOVERY_ENABLED" in
  true) WEB_ARGS+=(--recovery) ;;
  false) WEB_ARGS+=(--no-recovery) ;;
  *) echo 'RECOVERY_ENABLED must be true or false' >&2; return 2 ;;
esac
