# 在 Flex_web 容器的仓库根目录运行 bash start_server.sh。改完本文件后重启 Web 即可。
# 这里只配置 Web，不会修改独立运行的 HTTP 服务。
CUDA_VISIBLE_DEVICES=6
ASR_MODEL='/data/yb/Code/OmniCommit/output/fourth-merged-1s-v2/v0-20261121-063241/sft-checkpoint-2721'

# http 使用 HTTP 的整包解码、换人和复核规则。single_pass 用原来的 Web 单次解码做对照。
WEB_DECODE_POLICY=http

# 以下参数仅用于 http 模式，默认值与 http_config.sh 一致。
# false 允许 vLLM 使用 CUDA Graph。显存不足或编译不兼容时可改成 true。
WEB_ENFORCE_EAGER=false
# 换人时暂存最后一个新说话段。下一包又换人就释放上一段，遇到 WAIT 最多再等一包。
WEB_SPEAKER_DELAY_ENABLED=true
# 按音频秒数累计连续 WAIT，例如 3 秒加 2 秒触发一次独立复核。
RECOVERY_ENABLED=true
RECOVERY_WAIT_SECONDS=5
# 跨包重复按有正文的包计数。单次解码的连续重复单独计数，设为 0 关闭提前停止。
REPETITION_TURNS=3
WEB_REPEAT_EARLY_STOP_COUNT=10
# 普通解码与跨包重复后强制 DIRECT 重推的输出上限，单位为 token。
MAX_NEW_TOKENS=64
FORCED_MAX_NEW_TOKENS=64

WEB_ARGS=(
  --decode-policy "$WEB_DECODE_POLICY"
  --backend vllm
  --protocol speaker
  # 网页默认每 1000 毫秒送一包。http 模式可在页面调整包长，每包整体解码。
  --chunk-ms 1000
  # 满 60 秒后按整包移出约 50 秒历史。可用 --max-window-seconds 额外预留更长窗口。
  --window-seconds 60
  --discard-seconds 50
  # 输入和生成的 token 总预算。相同前缀可复用 KV 缓存。
  --max-context-tokens 4352
  --prefix-caching
  # 允许同时打开的网页转录会话数。多路测试时可调大。
  --max-sessions 1
  # Web 监听地址、端口、浏览器访问的 HTTPS 主机和证书目录。
  --host 0.0.0.0
  --port 18895
  --https-host 10.185.1.71
  --cert-dir /data06/yb/Code/OmniCommit/certs
)

if [[ $WEB_DECODE_POLICY == http ]]; then
  WEB_ARGS+=(
    --max-new-tokens "$MAX_NEW_TOKENS"
    --forced-max-new-tokens "$FORCED_MAX_NEW_TOKENS"
    --repeat-early-stop-count "$WEB_REPEAT_EARLY_STOP_COUNT"
    --repetition-turns "$REPETITION_TURNS"
    --recovery-wait-seconds "$RECOVERY_WAIT_SECONDS"
    # 单包最多 8 秒。换人重解只带最近一次已发 DIRECT，合并音频单条最多 24 秒。
    --max-packet-seconds 8
    # vLLM 可同时调度的解码序列数。
    --batch-size 4
  )
  append_web_flag() {
    case "$2" in
      true) WEB_ARGS+=("--$1") ;;
      false) WEB_ARGS+=("--no-$1") ;;
      *) echo "Invalid value for --$1, expected true or false" >&2; return 2 ;;
    esac
  }
  append_web_flag enforce-eager "$WEB_ENFORCE_EAGER"
  append_web_flag speaker-delay "$WEB_SPEAKER_DELAY_ENABLED"
  append_web_flag recovery "$RECOVERY_ENABLED"
fi
