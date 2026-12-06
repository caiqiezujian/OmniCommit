# 在 Flex_web 容器的仓库根目录运行 bash Fourth/start_http.sh，启动器会读取本文件并在后台运行。
# 修改配置后需要重启 HTTP 服务。相对路径从 Fourth/ 开始计算。
# 只有不指定模型目录时才读取本配置，bash Fourth/start_http.sh --foreground 可用同一配置前台启动。

# 允许服务使用的 CUDA 设备编号。例如填 1 就使用容器里编号为 1 的卡。
CUDA_VISIBLE_DEVICES=6
# 已合并的 Fourth 模型目录，须包含权重、分词器和协议清单 omnicommit_tokens.json。
ASR_MODEL='/data/yb/Code/OmniCommit/output/fourth-merged-1s-v2/v0-20261121-063241/sft-checkpoint-2721'

# MOSS 说话人时间线实验。填写本地完整 MOSS-Transcribe-Diarize 权重目录即开启，留空关闭。
MOSS_MODEL_DIR=''
# 安装了官方 moss_transcribe_diarize 和对应 Transformers 的独立 Python，留空使用启动服务的 Python。
MOSS_PYTHON=''
# CPU 可先验证流程。使用另一张卡时，例如 MOSS_DEVICE=cuda:0，MOSS_CUDA_VISIBLE_DEVICES=1。
MOSS_DEVICE=cpu
MOSS_CUDA_VISIBLE_DEVICES=''

# 连续 WAIT 恢复开关。true 开启，false 关闭。
RECOVERY_ENABLED=true
# 第 5 次连续自然 WAIT 当轮复核最近 5 轮，让模型自行决定 WAIT 或 DIRECT。
# 复核也给 WAIT 时，等模型提交有效正文后重新计数。复核引擎临时出错时，从下一轮重新累计。
RECOVERY_WAIT_TURNS=5
# 方案 1 merged_audio：将这几轮拼成一段音频。复核有效时，下一轮从“整段音频 + 复核结果”接着推。
# 方案 2 per_turn：复核输入逐秒排列，中间保留 WAIT。下一轮沿用原会议窗口和本轮最终回复。
RECOVERY_MODE=merged_audio

# true 时按 <|SPK_CHANGE|> 暂存新人发言。到期轮先将暂存音频和当前音频拼为一段解码。
# 成功后以整段回复交付纯正文，后续从「原前缀 + 合并音频 + 合并回复」继续推理。合并回复为 WAIT 且已有暂存正文时，回到逐轮结果交付。
# false 时直接交付本包逐轮正文。两种设置的 src 都只含正文。
HTTP_SPEAKER_DELAY_ENABLED=true
# 从换人当轮起扣住几轮，填正整数。2 表示第 T、T+1 轮暂存，到 T+2 轮可发，WAIT 也算一轮。
# 若提前再次换人，上一段立即可发，新段从本轮重新计数。收尾请求取回所有剩余正文。
HTTP_SPEAKER_DELAY_TURNS=2

# 跨轮重复看“有几轮说了同一句”。每个有正文的轮次最多计一次，跳过 WAIT，忽略换人标记。
# 例如「我知道」→ WAIT →「我知道，我知道」→ WAIT →「我知道」：最后一轮是第 3 次。
# 正文换成另一句话就重新计数。达到阈值时先扣住候选，用上次出字后的连续 WAIT 音频和本轮音频，
# 以 DIRECT 开头重推一次。如果本轮此前已因触顶缩短历史并重推过，就直接拦住重复正文。
# 重推仍是原句就记为 WAIT，得到新正文则提交新正文。阈值至少为 2。
REPETITION_TURNS=3

# 普通解码每次最多生成的 token 数。一个音频包可能包含多轮，每轮单独计算。
MAX_NEW_TOKENS=64
# 跨轮正文重复时预填 DIRECT 重推的 token 上限。连续 WAIT 的自由复核使用 MAX_NEW_TOKENS。
# vLLM 实际使用本值与 MAX_NEW_TOKENS 中较小的一个。
FORCED_MAX_NEW_TOKENS=64
# 单轮重复看“一次解码里连说了几遍”。例如同一轮生成「对的吧，」连续 10 遍，
# vLLM 可以在生成过程中提前停止，本轮写入 WAIT。遇到换人标记，从标记后检查。
# 设为 0 关闭单轮检查，开启时至少为 2。跨轮规则由上面的 REPETITION_TURNS 单独控制。
HTTP_REPEAT_EARLY_STOP_COUNT=10

# readable 按会议写 events.jsonl。查哪一轮换了人，搜“说话人切换”即可，无需开启 detailed。
# “首次候选”保留模型输出的 <|SPK_CHANGE|> 及其位置；“最终提交”显示本轮采纳的正文和标记。
# 若跨轮重推也带换人标记，可看“跨轮重复重推”。“换人延迟回包”记录释放原因、触发轮和实际返回的正文。
# “说话人合并复核”可对照暂存正文、合并回复、采用正文和耗时。“返回”里的 src 是客户端实际收到的正文。
# detailed 额外写 trace.jsonl，记录模型输入消息、输出和解码耗时。
HTTP_EVENT_LOG_MODE=readable
# 开启复核并配置 --debug-dir 时，第一次达到上述复核阈值会自动把触发的几轮补存到
# 会议号目录的 audio/，文件名含场次标识和轮号；此后每轮保存至本场结束。
# 下面的开关控制原有第 11 轮 WAIT 留档策略。
HTTP_SAVE_WAIT_AUDIO=false

# 启动器传给 HTTP 服务的参数。引用上面变量的参数，只需在上面改值。
HTTP_ARGS=(
  # 监听所有本机 IPv4 网卡。客户端用服务器实际 IP 和下面的端口连接。
  --host 0.0.0.0
  # HTTP 监听端口。客户端连接地址形如 http://服务器IP:18892。
  --port 18892
  # 推理后端。vllm 使用异步引擎调度多个会议的解码请求。
  --backend vllm
  # 模型的输出协议，需与所载模型匹配。speaker 支持 DIRECT、WAIT 和换人标记。
  # 普通解码和 WAIT 复核共用上面的 HTTP 换人回包配置。auto 可从模型清单选择协议。
  --protocol speaker
  # 模型每轮接收的新增音频，单位毫秒。1000 表示每秒判一次，收到 5 秒整包会依次处理 5 轮。
  --chunk-ms 1000
  # 单场会议送给模型的音频历史窗口，单位秒。长会议会滚动窗口，会议可以继续。
  --window-seconds 60
  # 超过窗口时，从最早的历史中移出的秒数。按 1 秒整轮，第 61 轮移出最早 50 秒，
  # 再用留下的 10 秒历史和新到的 1 秒推理。
  --discard-seconds 50
  # 单次推理的总 token 预算，需容纳系统提示、历史音频展开后的 token、历史文本和预留输出。
  --max-context-tokens 4352
  # 将上方的普通输出上限、强制输出上限和单轮重复阈值交给服务。
  --max-new-tokens "$MAX_NEW_TOKENS"
  --forced-max-new-tokens "$FORCED_MAX_NEW_TOKENS"
  --repeat-early-stop-count "$HTTP_REPEAT_EARLY_STOP_COUNT"
  # 允许 vLLM 复用相同输入前缀的 KV 缓存。窗口裁剪后按实际前缀匹配。关闭用 --no-prefix-caching。
  --prefix-caching
  # 连续 WAIT 的复核轮数，以及跨轮正文重复的重推阈值。
  --recovery-wait-turns "$RECOVERY_WAIT_TURNS"
  --repetition-turns "$REPETITION_TURNS"
  # 同时保留多少个会议的状态和历史。两次发包之间的会议也占名额。
  --max-meetings 16
  # 同时允许多少个会议请求处于上传或处理阶段。全局满额时，新请求会收到 429。
  # 同一会议须顺序发包，上一包仍在处理时再次发包会收到 409 in_flight。
  --max-in-flight 8
  # vLLM 同时调度的解码序列数。最多 4 路，有空位即可调度下一路。
  --batch-size 4
  # 客户端每个 HTTP 音频包的时长上限，单位秒。超过 8 秒返回 413。
  --max-packet-seconds 8
  # 全服务共用的请求日志，记录会议号、请求号、状态码和耗时等，按大小轮转。
  --request-log logs/http-requests.jsonl
  # 按会议和会话分别保存调试记录的根目录。逐轮结果见对应目录下的 events.jsonl。
  --debug-dir logs/http-debug
)
# 将复核开关转换为 HTTP 启动参数。
case "$RECOVERY_ENABLED" in
  true) HTTP_ARGS+=(--recovery) ;;
  false) HTTP_ARGS+=(--no-recovery) ;;
  *) echo 'RECOVERY_ENABLED must be true or false' >&2; return 2 ;;
esac
