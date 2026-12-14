# 在 Flex_web 容器的仓库根目录运行 bash start_server.sh。改完本文件后重启 Web 即可。
# 这里只配置 Web，不会修改独立运行的 HTTP 服务。
CUDA_VISIBLE_DEVICES=6
ASR_MODEL='/data/yb/Code/OmniCommit/output/fourth-merged-1s-v2/v0-20261121-063241/sft-checkpoint-2721'

# 默认测试模型本身。每秒只推理一次，静音也送入模型，原样保留每轮回复。
# 只有手动改成 http 并重启后，才会启用文件末尾的 HTTP 对照配置。
WEB_DECODE_POLICY=single_pass

# 纯模型测试。开场前可在页面选择分块长度，下面设置默认值和可选上限。
WEB_CHUNK_MS=1000
WEB_MAX_CHUNK_MS=8000
# 每次测试独立保存会话配置、逐轮摘要和 token 明细。设为空字符串可关闭服务端日志。
WEB_LOG_DIR='logs/web-debug'
# 每个生成位置查看的候选数。0 只看 token ID 和片段，不请求概率。候选越多开销越大。
WEB_TOKEN_LOGPROBS=3
# 仅在日志目录开启时可用。true 额外保存每轮实际送入服务的 16 kHz WAV。
WEB_SAVE_AUDIO=false

# false 允许 vLLM 使用 CUDA Graph。显存不足或编译不兼容时可改成 true。
WEB_ENFORCE_EAGER=false
# 单轮生成上限。单次解码达到上限时记录缺口，不再重试。
MAX_NEW_TOKENS=64

WEB_ARGS=(
  --decode-policy "$WEB_DECODE_POLICY"
  --backend vllm
  --protocol speaker
  --chunk-ms "$WEB_CHUNK_MS"
  # 满 60 秒后按整包移出约 50 秒历史。可用 --max-window-seconds 额外预留更长窗口。
  --window-seconds 60
  --discard-seconds 50
  # 输入和生成的 token 总预算。相同前缀可复用 KV 缓存。
  --max-context-tokens 4352
  --max-new-tokens "$MAX_NEW_TOKENS"
  --prefix-caching
  # 允许同时打开的网页转录会话数。多路测试时可调大。
  --max-sessions 1
  # Web 监听地址、端口、浏览器访问的 HTTPS 主机和证书目录。
  --host 0.0.0.0
  --port 18895
  --https-host 10.185.1.71
  --cert-dir /data06/yb/Code/OmniCommit/certs
)

append_web_flag() {
  case "$2" in
    true) WEB_ARGS+=("--$1") ;;
    false) WEB_ARGS+=("--no-$1") ;;
    *) echo "Invalid value for --$1, expected true or false" >&2; return 2 ;;
  esac
}
append_web_flag enforce-eager "$WEB_ENFORCE_EAGER"

if [[ $WEB_DECODE_POLICY == single_pass ]]; then
  WEB_ARGS+=(--max-chunk-ms "$WEB_MAX_CHUNK_MS" --token-logprobs "$WEB_TOKEN_LOGPROBS")
  if [[ -n $WEB_LOG_DIR ]]; then
    WEB_ARGS+=(--web-log-dir "$WEB_LOG_DIR")
  fi
  append_web_flag save-audio "$WEB_SAVE_AUDIO"
fi

# 仅供手动切回 HTTP 对照模式时使用。默认单次解码不会加载以下设置。
if [[ $WEB_DECODE_POLICY == http ]]; then
  # 换人时暂存最后一个新说话段，连续 WAIT 按音频秒数复核。
  WEB_SPEAKER_DELAY_ENABLED=true
  RECOVERY_ENABLED=true
  RECOVERY_WAIT_SECONDS=5
  # 跨包重复轮数、单次解码重复次数、强制 DIRECT 重推的输出上限。
  REPETITION_TURNS=3
  WEB_REPEAT_EARLY_STOP_COUNT=10
  FORCED_MAX_NEW_TOKENS=64
  WEB_ARGS+=(
    --forced-max-new-tokens "$FORCED_MAX_NEW_TOKENS"
    --repeat-early-stop-count "$WEB_REPEAT_EARLY_STOP_COUNT"
    --repetition-turns "$REPETITION_TURNS"
    --recovery-wait-seconds "$RECOVERY_WAIT_SECONDS"
    # 单包最多 8 秒。换人重解只带最近一次已发 DIRECT，合并音频单条最多 24 秒。
    --max-packet-seconds 8
    # vLLM 可同时调度的解码序列数。
    --batch-size 4
  )
  append_web_flag speaker-delay "$WEB_SPEAKER_DELAY_ENABLED"
  append_web_flag recovery "$RECOVERY_ENABLED"
fi
