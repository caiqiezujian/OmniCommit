# 在 Flex_web 中编辑本文件，从仓库根目录运行 bash Fourth/start_server.sh。
# Fourth 使用本容器内的 vLLM 0.11.1。相对路径从 Fourth/ 开始计算。
CUDA_VISIBLE_DEVICES=6
ASR_MODEL='/data/yb/Code/OmniCommit/output/fourth-merged-1s-v2/v0-20261121-063241/sft-checkpoint-2721'

# 填写完整的 MOSS-Transcribe-Diarize 本地模型目录即可启用会议内编号，留空关闭。
MOSS_MODEL_DIR=''
# 每次编号优先收集的当前音频秒数，支持 1～3。模型排队、计算时间另计。
MOSS_PROBE_SECONDS=2
# 安装了官方 moss_transcribe_diarize 包和兼容 Transformers 的 Python 解释器。
MOSS_PYTHON=''
# 默认与 Fourth 同卡。子进程内 cuda:0 是第一张可见的卡；另卡部署可在下一行填写卡号。
MOSS_DEVICE=cuda:0
MOSS_CUDA_VISIBLE_DEVICES=''
# Fourth 的 vLLM 显存预算比例，同卡部署时给 MOSS 留出空间。
WEB_GPU_MEMORY_UTILIZATION=0.80

# 连续自然 WAIT 达到阈值时，在当轮复核这些音频，模型也可以继续给 WAIT。
RECOVERY_ENABLED=true
RECOVERY_WAIT_TURNS=5
RECOVERY_MODE=merged_audio  # merged_audio 合成一段，per_turn 保留逐轮音频和 WAIT

# 换人时，可暂存新人从开口起的若干轮，到期把这段音频合起来解码。
WEB_SPEAKER_DELAY_ENABLED=true
WEB_SPEAKER_DELAY_TURNS=2   # 第 T 轮换人，则在 T+2 轮释放；中途再次换人时提前释放前段
REPETITION_TURNS=3         # 跨轮重复同一句时，第几个有正文的轮次触发复核
REPEAT_EARLY_STOP_COUNT=10 # 同一轮相同短语连续出现多少次停止生成，0 表示关闭
MAX_NEW_TOKENS=64
FORCED_MAX_NEW_TOKENS=64   # 跨轮重复、重推时预填 DIRECT 的输出上限

# 网页同时接受的连接数；vLLM 同时解码的会议数默认与此值相同，可单独调低。
WEB_MAX_SESSIONS=1
WEB_BATCH_SIZE="$WEB_MAX_SESSIONS"

# 日志按会话保存，目录留空关闭落盘。detailed 模式额外写模型输入输出和解码时序。
WEB_DEBUG_DIR='logs/web-debug'
WEB_EVENT_LOG_MODE=detailed  # web-debug.jsonl 串联逐轮转录、编号依据和服务交付
# true 开启连续 WAIT 触发的音频留档。false 时网页服务仅写日志，不自动写 WAV。
WEB_SAVE_WAIT_AUDIO=false

# 填入容器中的 Silero ONNX 文件路径才会开启解码前的静音过滤。
SILERO_VAD_MODEL=''
# 单帧语音分数高于该值时，本轮音频仍交给 Fourth 解码。
SILERO_QUIET_THRESHOLD=0.10

WEB_ARGS=(
  --moss-probe-seconds "$MOSS_PROBE_SECONDS"
  --backend vllm
  --gpu-memory-utilization "$WEB_GPU_MEMORY_UTILIZATION"
  --protocol speaker
  --chunk-ms 1000
  --window-seconds 60
  --discard-seconds 50
  --max-context-tokens 4352
  --max-new-tokens "$MAX_NEW_TOKENS"
  --forced-max-new-tokens "$FORCED_MAX_NEW_TOKENS"
  --repetition-turns "$REPETITION_TURNS"
  --repeat-early-stop-count "$REPEAT_EARLY_STOP_COUNT"
  --recovery-mode "$RECOVERY_MODE"
  --recovery-wait-turns "$RECOVERY_WAIT_TURNS"
  --speaker-delay-turns "$WEB_SPEAKER_DELAY_TURNS"
  --max-sessions "$WEB_MAX_SESSIONS"
  --batch-size "$WEB_BATCH_SIZE"
  --prefix-caching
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
if [[ -n "$WEB_DEBUG_DIR" ]]; then WEB_ARGS+=(--debug-dir "$WEB_DEBUG_DIR"); fi
WEB_ARGS+=(--event-log-mode "$WEB_EVENT_LOG_MODE")
case "$WEB_SAVE_WAIT_AUDIO" in
  true) WEB_ARGS+=(--save-wait-audio) ;;
  false) ;;
  *) echo 'WEB_SAVE_WAIT_AUDIO must be true or false' >&2; return 2 ;;
esac
case "$WEB_SPEAKER_DELAY_ENABLED" in
  true) WEB_ARGS+=(--speaker-delay) ;;
  false) WEB_ARGS+=(--no-speaker-delay) ;;
  *) echo 'WEB_SPEAKER_DELAY_ENABLED must be true or false' >&2; return 2 ;;
esac
