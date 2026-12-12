# Edit this file inside Flex_web, then launch with bash start_server.sh.
CUDA_VISIBLE_DEVICES=6
ASR_MODEL='/data/yb/Code/OmniCommit/output/fourth-merged-1s-v2/v0-20261121-063241/sft-checkpoint-2721'

# 每轮直接转录。系统提示词只放在上下文开头，后续用户消息只包含音频。
WEB_ARGS=(
  --backend vllm
  --protocol speaker
  --chunk-ms 1000
  --window-seconds 60
  --discard-seconds 50
  --max-context-tokens 4352
  --max-new-tokens 512
  --host 0.0.0.0
  --port 18895
  --https-host 10.185.1.71
  --cert-dir /data06/yb/Code/OmniCommit/certs
)
