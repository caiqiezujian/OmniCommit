# OmniCommit ASR

这个分支可以独立部署会议转录 HTTP 接口和 Web 页面。两个服务共用仓库根目录的 `omnicommit_asr/` Python 包，直接读取已有的 OmniCommit 合并模型。

## 启动

在部署机的推理容器中运行。现有 Flex_web 环境使用 vLLM 0.11.1。模型目录需包含权重、tokenizer 和 `omnicommit_tokens.json`。首次部署可以在容器中补齐服务依赖。

```bash
git clone --branch omnicommit_asr --single-branch https://github.com/caiqiezujian/OmniCommit.git OmniCommit-ASR
cd OmniCommit-ASR
python3 -m pip install -r requirements-web.txt
```

| 服务 | 先修改 | 启动命令 | 如何确认启动成功 |
| --- | --- | --- | --- |
| HTTP 接口 | `http_config.sh` 中的 GPU、`ASR_MODEL` 和监听端口 | `bash start_http.sh` | 查看 `logs/http-server.log`，然后访问 `/health` |
| Web 会议页 | `web_config.sh` 中的 GPU、`ASR_MODEL`、端口、HTTPS 地址、证书目录 | `bash start_server.sh` | 在浏览器打开启动日志给出的 HTTPS 地址 |

HTTP 默认在后台运行。需要在终端直接排查启动问题时，用 `bash start_http.sh --foreground`。两个服务在同一台机器上运行时，应分别配置端口，并预留各自加载模型所需的显存。使用本地 CA 时，客户端信任证书目录中的 `root-ca.crt` 后即可打开 HTTPS 页面。

### HTTP 推理速度对照

新版 `http_config.sh` 配置了 `HTTP_ENFORCE_EAGER=false`，允许 vLLM 编译并使用 CUDA Graph。首次启动可能更慢，也可能需要更多显存。遇到编译失败或显存不足时，改为 `true` 再重启。旧配置缺少这一项时仍使用原来的 Eager 模式。直接指定模型路径会跳过配置文件，此时可传 `--no-enforce-eager` 试用加速。Web 保持原模式。

启动后可用 `curl -fsS http://127.0.0.1:18892/health | python3 -m json.tool` 查看引擎返回的 `enforce_eager` 和 `cudagraph_mode`。其中 `NONE` 表示图模式关闭。其他模式表示配置允许使用图，单次请求是否用到图还取决于运行时调度。

在测试服务上，分别用 `true` 和 `false` 启动，保持模型、分包、并发和测试音频相同。可先用其他音频预热。下例使用至少 390 秒的 16 kHz 单声道 PCM16 WAV，每档并发的每路取 30 秒不重叠的音频。

```bash
python3 tools/bench_http.py meeting.wav --url http://127.0.0.1:18892 \
  --concurrency 1 4 8 --seconds 30 --packet-ms 3000 --slo-ms 1000
```

对比各档的 `post_latency_ms.p95` 和 `timely_percent_of_planned`（计划请求中 1 秒内成功返回的占比），同时核对错误数和正文。首行的 `meeting_prefix` 可用于查找本次测试的会议日志。普通 `events.jsonl` 的「逐轮 → 实际模型调用」分开记录首解和复核。排队、调度至首 token、首至末 token 都包含在引擎耗时内，不要重复相加。生成超过一个 token 时，用「首至末token_ms」除以「生成token − 1」可估算每个后续 token 的平均耗时。引擎未提供的时间戳会省略。

## Web 逐轮转录

麦克风、系统声音和上传文件都按配置步长转录，默认每秒调用一次模型。静音也交给模型判断。连续 5 轮返回 `WAIT` 后，第 6 轮按原历史追加新音频，系统提示词仍只在上下文开头出现。模型给出换人标记时，网页按原规则换行展示。

只有空白或换人标记的 `DIRECT` 按 `WAIT` 处理。达到生成上限时，页面标记待核对区间，服务丢弃未完成的候选，下一轮从空历史继续。正常的窗口裁剪和 KV 前缀缓存保持不变。

升级时请使用新版 `web_config.sh`，将自己的 GPU、模型路径和 HTTPS 配置填回去。旧版 Web 的 Silero、连续 WAIT 复核和每轮提示词参数已移除。Web 的 `/health` 会显示 `"decode_policy":"single_pass"`。

## HTTP 收包和回包

向 `POST /v1/meetings/{meeting_id}/chunks` 发送 16 kHz 单声道音频。可以传 PCM16 LE、PCM16 WAV，也可以传 JSON，其 `data` 为 float32 LE 原始采样的 Base64。JSON 可附带整包的 `tail_silence`，单位是秒。同一会议按顺序发包，每个成功的请求返回一次 JSON，例如 `{"src":"明天九点开会。"}`。本次没有可交付正文时，返回 `{"src":""}`。

**一包就是一轮。** 发来 3 秒，模型的本次输入就是整段 3 秒。发来 8 秒，本次输入就是整段 8 秒。兼容不足半秒的短包，模型输入按现有短尾规则补零到半秒，计时和 WAV 留档均按原始采样数。连续 WAIT、重复输出等保护触发时，服务可以在这次请求内复核。Web 仍使用网页配置的步长接收麦克风、系统声音和文件音频。

### 一包有多个说话人

开启换人延迟回包时，`<|SPK_CHANGE|>` 标记新说话人的开头，服务只暂存最后一个新说话人的文字。例如第一包识别出「下午三点。〈换人〉好的。〈换人〉我来订会议室。」：

| 本次输入 | 客户端本次收到的 src |
| --- | --- |
| 第一包 | `下午三点。<\|SPK_CHANGE\|>好的。` |
| 下一包续说「订好发给你。」 | `<\|SPK_CHANGE\|>我来订会议室。订好发给你。` |
| 如果下一包给了 WAIT | `<\|SPK_CHANGE\|>我来订会议室。` |

若下一包又有换人，先发送上一包暂存内容以及本包最后一次换人之前的正文，仅暂存新的末段。这个处理只决定 HTTP 何时发文字，模型历史保留各包真实的音频和动作。

### 连续 WAIT 时按秒复核

例如前两包分别为 3 秒和 2 秒，普通识别都给 WAIT，累计达到 5 秒。服务将这两包连成一个 5 秒音频，独立解码一次，模型仍可以选择 WAIT。若再次 WAIT，下一包到来时窗口至少移出一个最早的完整包，并继续移出最早包，直到总长不超过 8 秒。

| 下一包长度 | 从失败窗口 `[3, 2]` 滑动后的复核输入 |
| --- | --- |
| 3 秒 | `[2, 3]`，合计 5 秒 |
| 6 秒 | `[2, 6]`，合计 8 秒 |
| 7 秒或 8 秒 | 只用本次的 7 秒或 8 秒 |

一旦独立复核识别出有效正文，以成功窗口的合并音频和模型回复建立后续历史。下一包在这段历史上继续增量识别。例如 `[2, 6]` 成功后，下一轮看到一段 8 秒音频、对应文本以及新包。

### 暂停、结束与日志

调用 `POST /v1/meetings/{meeting_id}/end`，传 `{"post_msg_end_msg":false}` 表示暂停，释放待发正文，会议号可以继续使用。传 `{"post_msg_end_msg":true}` 表示真正结束。有暂存的说话人末段时，读取这次响应的 `src`。

按 `http_config.sh` 中的 `--debug-dir` 查找会议号对应的目录。`events.jsonl` 的「收包」记录音频区间，「逐轮」记录识别结果，「返回」中的 `src` 是客户端实际收到的正文。使用 `HTTP_EVENT_LOG_MODE=detailed` 时，还会生成 `trace.jsonl`，可核对模型每次收到的音频长度及上下文。
