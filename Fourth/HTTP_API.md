# Fourth 会议转录 HTTP 接口

每次成功处理一包音频，服务返回 **HTTP 200** 和一个字符串字段 `src`。无论换人晚发是否开启，`src` 都只含转录正文。调用方按顺序原样追加，保留正文中的空格，空字符串可以略过。默认启用换人晚发，服务使用模型的 `<|SPK_CHANGE|>` 判断何时暂存和交付正文。

模型某轮仅返回空白、空的 `<|DIRECT|>` 或只有说话人切换标记时，服务将该轮记为 `WAIT`，保留音频并继续处理同一会议。修正后的音频轮也计入换人晚发轮数。同一包里其他轮已提交的正文仍参与本包回包处理。若正文后面多出一个空的说话人切换标记，会保留前面的正文。`events.jsonl` 的「模型回复修正」字段标出发生修正的轮次。

例如第 4 轮输出空 `DIRECT`，第 5 轮的输入会沿用窗口内的前三轮，接上第 4 轮音频、修正后的 `<|WAIT|>` 和第 5 轮音频。启用 `--prefix-caching` 时，vLLM 可以复用仍驻留缓存的相同前缀块。

当推理引擎仍然健康，但某轮回复格式损坏或单次解码抛出可恢复异常时，服务记录该轮的解码缺口，继续处理本包后续音频。成功提交的轮次仍按相同的换人规则生成 `src`。包含缺口的响应另带 `X-ASR-Gap-Count`，取值为本包的缺口数。调用方照常发送下一包，无需重发已接收的音频。可在 `events.jsonl` 查「解码缺口」和「缺口原因」，或从 `GET /v1/meetings/{meeting_id}/result` 的 `gaps` 查看最近一包的细节。

普通的单轮异常保留当前窗口和该轮音频，模型历史以 `WAIT` 占位，逐轮诊断中的 `action` 为 `null`。若模型输入超出上下文预算，服务记录缺口并清空该会议的超限窗口，下一轮从新音频继续。

如果已接收的包遇到逐轮保护之外的异常，HTTP 500 只表示本次处理失败，**下一包继续使用原会议号**。记录响应头 `X-Request-ID`，并把错误响应中的 `text` 追加一次。若本包在报错前已有成功提交的正文，`text` 会按顺序带回上次暂存和本包已提交的全部正文，并清空这份暂存。若本包尚未提交正文，`text` 为空，上次暂存留给后续成功的响应，按下文的换人或收尾规则返回。服务放弃不可信的推理窗口，从该包末尾的录音时间接收新音频。直接发送下一包即可，重发整包可能导致重复转录。

每次模型解码都有独立的 vLLM 请求 ID 和结果流。开启单轮重复早停时，服务检查当前请求正在生成的文字，调用方仍只收到整包最终的 `src`。

### 单轮重复早停和固定短句过滤

这两项规则用于 Fourth HTTP 的流式转录。按默认 1 秒步长，一包 5 秒音频会依序判断 5 轮，按时间顺序拼接各轮提交的正文。网页和离线测试集使用各自的推理流程。

- **单轮重复早停。** vLLM 在普通解码和预填 `DIRECT` 的解码过程中检查当前候选的尾部。默认同一片段连续出现 10 次时停止本次生成，丢弃整轮候选并记为 `WAIT`。例如同一轮末尾连续说 9 遍“对的吧”仍可继续，第 10 遍触发。若收到的更新末尾已经有新正文，则按新的尾部判断。HTTP 的 HF 和 replay 后端在拿到完整候选后检查尾部。真实说话中连说同一短句也可能命中。
- **固定短句过滤。** 完整解码后，去掉协议动作、说话人切换标记和首尾空白，若整轮可见正文恰好等于 `Thank you.`，首次记为 `WAIT`。同一会议紧接着的下一轮音频若再次解出完整的 `Thank you.`，就按 `DIRECT` 正常提交一次。两轮可以在同一 HTTP 包，也可以跨包。中间如果有一轮模型自然输出 `WAIT` 或其他正文，上次拦截的确认机会就过期。放行后的下一次匹配重新按首次处理。比较区分大小写和标点。`Thank you for coming.`、`Thank you. Next slide.`、`thank you.` 都可以正常提交。逐轮日志的「固定短句放行」记录上次拦截轮号和本次提交的正文。

两种拦截都保留一次本轮音频，模型历史写入 `<|WAIT|>`，本轮没有新增正文。本轮到此结束，下一轮继续使用窗口内的历史解码。之前已发给调用方的正文保留。在会议 `events.jsonl` 的逐轮记录中查看「本轮输出拦截」，可对照命中规则、被拦截的候选和最终结果。

`Fourth/http_config.sh` 中三个参数控制每次生成的预算和单轮重复次数。修改后重启 HTTP 服务。

| 配置 | 默认值 | 含义 |
| --- | --- | --- |
| `MAX_NEW_TOKENS` | 64 | 普通解码最多生成的 token 数。显式启动参数为 `--max-new-tokens`。 |
| `FORCED_MAX_NEW_TOKENS` | 64 | vLLM 对跨轮重复重推的强制 DIRECT 使用的输出上限。有效值取它与普通上限中的较小值。WAIT 复核使用普通上限。 |
| `HTTP_REPEAT_EARLY_STOP_COUNT` | 10 | 单次生成尾部的连续重复次数。设为 0 关闭单轮重复检查，启用时至少为 2。显式参数为 `--repeat-early-stop-count`。 |

`GET /health` 返回生效的 `max_new_tokens`、`forced_max_new_tokens` 和 `repeat_early_stop_count`。跨轮重复另由下面的 `REPETITION_TURNS` 控制。

### 可选的 MOSS 说话人时间线

要用已有的本地 MOSS-Transcribe-Diarize 权重试跑，可以编辑 `Fourth/http_config.sh`。以下路径为示例：

```bash
MOSS_MODEL_DIR='/data/models/MOSS-Transcribe-Diarize'
MOSS_PYTHON='/data/venvs/moss/bin/python'
MOSS_DEVICE=cpu
MOSS_CUDA_VISIBLE_DEVICES=''
```

用 `bash Fourth/start_http.sh` 启动。模型目录留空即关闭。MOSS 独立 Python 环境须能导入其官方推理包 `moss_transcribe_diarize`、兼容的 Transformers 和 PyTorch。已按官方 quickstart 配置过的环境可以直接复用；新环境可按官方仓库的环境安装步骤操作。如果分配给 MOSS 的是容器内另一张 GPU，例如编号 1，则设置 `MOSS_CUDA_VISIBLE_DEVICES=1` 和 `MOSS_DEVICE=cuda:0`，后者使用子进程自己的卡号。[MOSS 官方推理环境](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize#quickstart)

配置 MOSS 后，服务启动时会在独立进程加载本地权重。后台每积累 8 秒已接收的 16 kHz 单声道音频就处理一个窗口，暂停或正式结束时也处理剩余音频。模型在一次推理中给出时间和局部标签。为尝试在长会议里认回老说话人，服务将本场已登记的短参考音频与下一窗口一起推理，通过参考音频所在位置映射回本场编号。此法属于实验性匹配，短声、模型报告的重叠及无法确定的映射可返回 `speaker_id: null`。当前最多保留 8 位说话人的参考音频，超过时仍处理新音频。

可用下列命令查看实际状态。端口及会议号替换为部署值：

```bash
curl -s http://127.0.0.1:18892/health
curl -s http://127.0.0.1:18892/v1/meetings/12345/speakers
```

- `/health` 的 `moss_model.state` 为 `loading` 时正在读权重，`ready` 表示处理器、模型和配置的设备都已加载，`failed` 时可查看 `error`。修复模型路径或环境后重启即可。每个音频窗口的推理结果见时间线。Fourth 的转录可以在编号模型加载或故障时继续运行。
- `/speakers` 按场次返回 `session_id` 和一组窗口事件。每段含 `start_sample`、`end_sample`、`speaker_id`，样本位置除以 `sample_rate` 即录音秒数。空窗口表示本窗没有识别出发言段。`kind: gap` 表示该时间范围缺少 MOSS 结果，原因见 `reason`。开启会议日志时也可在 `events.jsonl` 搜索「MOSS说话人时间线」。这里给出的是音频发言区间；Fourth 的晚发正文可能来自更早的音频，不能直接把当前包的编号贴给当包 `src`。
- `received_samples` 是已收到的样本数，`processed_samples` 是已经产生结果或记录缺口的位置。`status: finishing` 表示会议已结束、剩余编号仍在后台计算。`status: finished` 表示已处理完。轮询返回最近的事件（最多 256 个），可按 `session_id` 和 `event_id` 去重；客户端如需整场历史应持续读取或使用会议日志。进程重启会开始新的编号场次。

### 提交前处理重复正文

带 `DIRECT` 的 HTTP 协议在回包前按**有正文的轮次**检查重复。可在 `Fourth/http_config.sh` 设置 `REPETITION_TURNS=3`，显式启动时用 `--repetition-turns 3`。阈值最小为 2，修改配置后需重启服务。每轮按客户端可见正文比较，句首或句中的换人标记都不重置计数。整轮正文只包含同一句时计一轮，中间的 `WAIT` 跳过。即使不同说话人确实连续说了同一句，也会触发这项检查。出现“我知道，但是预算变了”这样的新正文时，服务正常提交。

下表以 `A` 表示“我知道”，`AA` 表示单轮生成“我知道，我知道”，阈值取 3。所有重推均保留系统提示。

| 各轮首次解码 | 触发轮 | 重推时送入模型 |
| --- | --- | --- |
| 1 A，2 A，3 A | 3 | 音频3，预填 DIRECT |
| 1 A，2 WAIT，3 A，4 WAIT，5 WAIT，6 A | 6 | 音频4、WAIT、音频5、WAIT、音频6，预填 DIRECT |
| 1 A，2 AA，3 WAIT，4 A 或 AAA | 4 | 音频3、WAIT、音频4，预填 DIRECT |

命中时先扣住候选，再从上次提交正文之后保留下来的连续 WAIT 音频开始，接上当前音频重推。下一轮沿用这段局部历史。裁剪只作用于当前会议的模型输入。调用方已经收到的正文保留。

每轮最多重试一次。重推给出新正文时该轮提交新正文；重推依然只有原句或没有正文时，该轮记作 `WAIT`。如果之后又生成同一句，服务可以立即再次拦截。判断依据是生成文本，真实连续重复同一句也可能命中。

### 连续 WAIT 后如何提交正文

在 `Fourth/http_config.sh` 中设置 HTTP 的 WAIT 复核方式，重启服务后可在 `GET /health` 查看生效的 `recovery_mode`。

~~~bash
RECOVERY_ENABLED=true
RECOVERY_WAIT_TURNS=5
RECOVERY_MODE=merged_audio
~~~

第 5 轮普通解码也给出自然 `WAIT` 时，服务在这一轮复核最近 5 段音频，让模型自行选择 `WAIT` 或 `DIRECT`。两种方式的差异在于复核怎样听音频，以及下一轮怎样构造输入。以下示例使用 1 秒步长，第 4～8 轮连续等待。

| 配置 | 第 8 轮复核的输入（系统提示之后） | 第 9 轮的输入（系统提示之后） |
| --- | --- | --- |
| `merged_audio`（方案 1，随仓库配置启用） | 音频 4～8 顺序拼成一段 5 秒音频 | 复核得到有效回复时，从「这段 5 秒音频、复核回复、音频 9」继续。复核回复可以是 WAIT 或带正文的 DIRECT。 |
| `per_turn`（方案 2） | 音频 4、WAIT、音频 5、WAIT、音频 6、WAIT、音频 7、WAIT、音频 8 | 沿用会议窗口内的历史，在音频 8 后写入本轮最终回复，再接音频 9。 |

两种方式都保留客户端已收到的全文。方案 1 只在复核回复通过校验后替换本会议的模型上下文。复核触顶、回复被过滤或出错时，沿原窗口继续。vLLM 按实际提示前缀复用缓存。旧配置或手动启动命令省略 `--recovery-mode` 时沿用 `per_turn`。

同一段连续 WAIT 只触发一次。如果第 8 轮复核仍是 WAIT，第 9 轮照常解码，即使再等几十轮也不会重复复核。第 20 轮提交有效正文后，第 21～25 轮若又都自然等待，第 25 轮即可再次复核。如果复核引擎临时出错且仍可用，当前轮照常返回 WAIT。下一轮开始重新计数，满 5 个新的自然 WAIT 才再试一次。阈值取自 `RECOVERY_WAIT_TURNS`。复核输入和主请求完全相同时，服务记录触发并跳过重复计算。

启用换人晚发时，一识别到换人并暂存正文，之前的连续 WAIT 数就清零。从换人开始直到合并解码到期，这段时间只计换人等待轮数。中途再次换人，就按新说话人的到期轮继续等待。释放后从下一个实际音频轮重新统计普通 WAIT，每个凑满步长的音频轮独立计数，即使它们在同一个 HTTP 包里。

复核采纳的正文与普通解码共用 HTTP 换人回包规则。五轮 WAIT 复核在第 487 轮产生带换人标记的新发言时，晚发起点是第 487 轮。五秒复核只占一次音频轮，复核使用的前四轮不重复计数。逐轮复核详情见会议 `events.jsonl` 和 `GET /v1/meetings/{meeting_id}/result` 的 `turns[].recovery`。

### 包内换人时如何返回正文

在 `Fourth/http_config.sh` 配置下列两项，重启 HTTP 服务后可在 `GET /health` 查看 `speaker_delay_enabled` 和 `speaker_delay_turns`。命令行对应 `--speaker-delay`、`--no-speaker-delay` 和 `--speaker-delay-turns N`。

~~~bash
HTTP_SPEAKER_DELAY_ENABLED=true
HTTP_SPEAKER_DELAY_TURNS=2
~~~

- 开关为 `false` 时，每个请求直接返回本包全部已提交的纯正文，同包内各人的文字按顺序拼接。
- 开关为 `true` 时，普通正文立即交付。换人标记后有正文就暂存新人的发言，保留对应音频和这段音频开始前的模型上下文。句首、句中以及会议首轮出现的换人标记都适用。
- 第 T 轮换人，等待轮数为 N，则 T 至 T+N−1 轮暂存，T+N 轮到期。WAIT 和 DIRECT 都算一轮。提前出现下一位说话人时，上一段可以当轮交付，新人从换人当轮重新计时。尚未攒满一个音频步长的请求不增加轮数。
- 到期轮先做整段解码。例如 a 换人、b 续说、c 到期时，用「a 之前的上下文 + 一段 abc 音频」解码一次。单人段得到有效 DIRECT 时，交付合并回复的正文。如果 abc 给出 WAIT，且已经暂存了有效逐轮正文，就沿原逐轮历史解码最新的 c。c 也给 WAIT 时交付原暂存正文，c 有同一人的新词时一起发，c 换人时按原来的换人顺序分别交付。下一轮沿用对应的逐轮音频和回复。日志「说话人合并复核」会记录复核候选、采用正文及原因。
- 跨轮重复按正文计数。例如前两轮都说“我知道”，第三轮是“换人＋我知道”，就触发第三次重复处理。若第三轮是“换人＋明天几点开会？”，暂存新正文时旧计数清零。此时合并复核即使又输出“我知道”，也算新段第一次。暂存期间后续出现不同正文同样打断旧计数。WAIT、单独的标点和换人标记本身都不打断。采纳合并结果时，整段只计一轮，下一轮沿用合并音频和实际采纳的回复。
- 采纳后，下一轮 d 的输入为「a 之前的上下文 + 一段 abc 音频 + 合并回复 + d」。a、b 暂存时产生的候选退出这段历史。合并回复里的说话人标记用于内部归属，客户端只追加纯正文。同包里还有后续轮次时，按同样的顺序处理。
- 换人在一轮中间时，服务按换人位置及相邻说话人的文字核对归属，每次只交付轮到发送的那位说话人的正文。待合并音频超过历史窗口或引擎的单段容量、整段回复触顶、触发输出保护、解码失败或混合说话段的归属无法核对时，服务沿用逐轮路径。一位说话人只有一个原音频单元、随即又换人时，可以直接交付该轮已确认的正文。
- 一包可含多个模型轮次。每个正常 `/chunks` 回包最多交付队首一个发言段，其余就绪段在后续回包按序交付。暂停或结束调用 `/end` 时会一次取回剩余的纯正文。

例如 N=2，每包一轮，表中「换人」表示模型输出中的 `<|SPK_CHANGE|>`。假设会议中已经有 A 发言。

| 音频轮 | 逐轮解码 | 本包如何处理 |
| --- | --- | --- |
| 1 | A 说「明天见。」换人，B 说「我想」 | 返回 `明天见。`，暂存 B |
| 2 | B 说「补充一点。」换人，C 说「可以。」 | B 提前到期。用音频 1、2 复核，若能分出 A、B、C，回 B 的正文，例如 `我想补充一点。`。C 从第 2 轮开始暂存 |
| 3 | WAIT | 返回空 |
| 4 | 到期，先做整段解码 | C 到期。核对合并音频中的换人位置后，只回 C 的正文。 |

如果 B 在一轮开头说「好的。」，下一轮从开头就换成 C，B 只对应前一轮音频。服务当包先回 `好的。`，C 从这一轮起计时。

五秒 WAIT 复核同样适用。第 483～487 轮的合并音频若解出 `前一句。<|SPK_CHANGE|>后一句，`，第 487 包先发 `前一句。`。配置 N=2、随后两轮没有换人时，第 489 轮交付前可以复核「原先这五秒 + 第 488、489 轮音频」。按默认步长，复核实际听到七秒，晚发计时从第 487 轮开始。前面已发的 `前一句。` 不会随新人正文再次返回。

如需核对，在本包完成后、发送下一包之前读取 `GET /v1/meetings/{meeting_id}/result`。成功处理的音频包在此处的 `text` 与该包 POST 返回的 `src` 相同。`turns[].transcript_parts` 记录本包每个解码轮次的正文及布尔值 `speaker_change`，包括本包暂存的后半段。轮询仅用于查看，调用方只追加一次 POST 回包。WebSocket 的 `result` 事件也包含 `transcript_parts`，网页据此在换人处另起一段。

## 上传音频

`POST /v1/meetings/{meeting_id}/chunks`，请求头为 `Content-Type: application/json`。

~~~json
{"data":"<音频的 Base64 字符串>"}
~~~

`data` 是 16 kHz、单声道、小端 float32 原始波形的标准 Base64 编码，幅值归一化到 `[-1, 1]`。1 秒是 16000 个样本。调用方直接发送已有的 Base64 字符串即可。

假设一包有 3 秒。第 1 秒提交“请联系”，第 2 秒等待，第 3 秒提交“张伟。”。调用方只会收到一次响应：

~~~json
{"src":"请联系张伟。"}
~~~

整包没有新增正文，也没有到期的换人暂存正文时返回 `{"src":""}`。同一会议使用同一 ID，等到这一包返回后再发送下一包。一次请求包含多秒音频时，服务依序完成各个模型步长再返回。同步耗时随音频长度、GPU 负载和生成的字数变化。

### 用 `/end` 处理尾音或结束会议

`POST /v1/meetings/{meeting_id}/end` 读取 JSON 请求体。gRPC 调用方通过 `json={"post_msg_end_msg": post_end_msg}` 传递布尔值。普通收尾和正式结束成功时，都在一个 `src` 中依次返回此前暂存的全部正文和尾音新解出的全部正文。即使没有尾音或尾轮为 `WAIT`，也会交付此前暂存的正文。两部分都为空时返回 `200 {"src":""}`。成功收尾后暂存清空，同一段文字只返回一次。

| 请求体 | 成功后的会议状态 |
| --- | --- |
| `{"post_msg_end_msg": false}`、`{}` 或空请求体 | 取出暂存尾音，同一会议号可以继续发音频。上下文仍在时沿用此前的转录历史和录音时钟。 |
| `{"post_msg_end_msg": true}` | 取出暂存尾音，释放本场推理会话。在结束记录保留期间，重复调用 `/end` 返回 `200 {"src":""}`，同一 ID 再发 `/chunks` 返回 `409 ended`。 |

例如步长为 1 秒，发送 3.4 秒音频后，余下 0.4 秒暂存。发送 `false` 会取出这 0.4 秒对应的新增正文。随后再发 1 秒，服务处理第 3.4 至 4.4 秒。此时发送 `true`，缓冲区已空，服务返回空正文并结束会议。若直接在 3.4 秒时发送 `true`，这 0.4 秒的新增正文随正式结束响应返回。字段使用 JSON 布尔值，字符串 `"true"`、`"false"` 会返回 `422`。

会议挂着或普通收尾后暂停，都可以在茶歇后向原会议 ID 的 `/chunks` 继续发音频。服务按原场次接着转录，空闲时间没有上限。仅在会议名额已满且有新会议进入时，普通收尾后暂停的场次可被回收；此时再向原 ID 发音频，会自动以新窗口继续。两场实际不同的会议应分配不同 ID。

同一会议应按顺序发送请求，等上一包 `/chunks` 返回再发 `/end`。上一包音频仍在上传或转录时，`/end` 可返回 `409 in_flight`，此时结束信号尚未生效。普通收尾过程中收到正式结束信号时，服务只处理一次尾音，最先处理尾音的请求返回新增正文。

### 上报整包静音时长

每个 JSON 音频包可用 `tail_silence` 传入调用方统计的整包累计静音时长，**单位为秒**，支持非负浮点数。例如 `"tail_silence": 0.3` 表示 300 毫秒。已有调用方可继续用 `silence_ms` 或 `trailing_silence_ms` 传毫秒数。每包可传其中一个字段。这个值作为请求元数据留档，正文保留模型原标点。`GET /v1/meetings/{meeting_id}/result` 中的 `silence_ms` 以及调试日志统一使用毫秒。

~~~json
{"data":"<音频的 Base64 字符串>","tail_silence":0.13}
~~~

### Python 对接示例

~~~python
import logging
import requests

meeting = "http://服务器内网IP:18892/v1/meetings/meeting-001"

# 每来一包就调用一次，audio_base64 是上游已有的字符串。
def transcribe(audio_base64, tail_silence=None):
    packet = {"data": audio_base64}
    if tail_silence is not None:
        packet["tail_silence"] = tail_silence  # 秒
    response = requests.post(meeting + "/chunks", json=packet, timeout=60)
    if response.status_code == 500:
        # 已接收的包处理失败时仍可提交部分正文。下一次调用发送下一包新音频。
        outcome = response.json()
        if outcome.get("status") == "error" and "text" in outcome:
            logging.error("ASR packet failed, request_id=%s: %s",
                          response.headers.get("X-Request-ID"), outcome.get("error"))
            return outcome["text"]
    response.raise_for_status()
    return response.json()["src"]

# 暂时收尾时传 False，整场会议结束时传 True。
def flush_tail(post_end_msg=False):
    response = requests.post(meeting + "/end", json={"post_msg_end_msg": post_end_msg}, timeout=60)
    response.raise_for_status()
    return response.json()["src"]
~~~

### 在服务器上测试一包 WAV

用 16 kHz、单声道、PCM16 WAV 可以直接检查服务。接口也支持裸 PCM16 小端样本，请求头为 `Content-Type: audio/pcm`。

~~~bash
curl -fsS -H 'Content-Type: audio/wav' --data-binary @chunk.wav \
  http://127.0.0.1:18892/v1/meetings/demo-001/chunks
curl -fsS -H 'Content-Type: application/json' -d '{"post_msg_end_msg":true}' \
  http://127.0.0.1:18892/v1/meetings/demo-001/end
~~~

## 部署

在 `Flex_web` 容器中编辑 [http_config.sh](http_config.sh)。`ASR_MODEL` 填训练后合并的 HF 模型目录，`CUDA_VISIBLE_DEVICES` 填服务使用的 GPU。`HTTP_ARGS` 中的 `--port` 填调用方访问的端口。仓库配置使用 GPU 6、checkpoint 2721、端口 18892 和 1000 ms 步长。保存后从仓库根目录启动，修改配置后重启生效。

~~~bash
cd /data/yb/Code/OmniCommit
bash Fourth/start_http.sh
~~~

不带参数时，脚本用 `nohup` 在后台加载模型，打印进程 PID 和日志路径后立即交还终端。加载进度和报错会追加到 `Fourth/logs/http-server.log`。查看实时日志可以用 `tail -f Fourth/logs/http-server.log`，按 Ctrl+C 退出查看。模型加载完成后检查服务是否就绪。

~~~bash
curl -fsS http://127.0.0.1:18892/health
~~~

服务就绪后，健康检查中的 `action_protocol` 应为 `speaker`。要停止后台服务，运行 `kill <PID>`，将占位符替换为启动时打印的数字。需要前台运行时，用 `bash Fourth/start_http.sh --foreground` 读取同一份配置。显式运行 `bash Fourth/start_http.sh MODEL [参数...]` 时，在前台使用调用方的 GPU 环境和命令行参数。网页的启动参数在 `Fourth/web_config.sh`。

HTTP 默认按 1 秒步长解码，单包最长 8 秒。如果对方每包最长 30 秒，将配置中的 `--max-packet-seconds` 改为 `30`。默认每轮输出上限 64 token，总上下文 4352 token，音频窗口 60 秒，每次裁剪 50 秒。默认最多保留 16 场会议、同时接收或处理 8 个请求、每批至多 4 路。前端或其他服务已在使用 GPU 时，应按 `nvidia-smi` 的实际空闲显存选卡。

默认配置下，第 60 轮正好装满窗口。处理第 61 轮时，即使此前全是 `WAIT`，服务也会把最早 50 秒的音频和对应回复移出模型历史。每次实际裁剪都会在本场 `events.jsonl` 单独记一条 `窗口裁剪`，与会议是否触发音频留档无关。下面是这次裁剪的关键字段，所有区间都按会议开始后的秒数计。

~~~json
{"事件":"窗口裁剪","轮":61,"原因":"窗口达到上限","移出旧历史_s":[0,50],"保留旧历史_s":[50,60],"本轮音频_s":[60,61],"轮后窗口_s":[50,61]}
~~~

若是解码重试缩短了历史，或解码缺口导致历史清空，查看同一行的 `原因` 和 `首次推理窗口起点_s`，再与 `轮后窗口_s` 对照。区间值为 `null` 表示该区间为空。

HTTP 的 vLLM 后端使用 0.11.1 的 `AsyncLLM.generate()`。每个会议就绪的音频轮直接送给同一个引擎，由 vLLM 做连续批处理。例如 A 的一秒音频得到 `WAIT`，可以返回 `200 {"src":""}`，此时 B 仍可生成正文。同一会议按顺序发包，一个多秒包在自身所有轮次结束后一次返回。[vLLM 0.11.1 的异步生成接口](https://docs.vllm.ai/en/v0.11.1/api/vllm/v1/engine/async_llm/#vllm.v1.engine.async_llm.AsyncLLM.generate)

`--batch-size` 对应 vLLM 的 `max_num_seqs`，限制每次迭代可调度的序列数。HTTP 的 `--max-in-flight` 另行限制同时接收或处理的会议请求。服务将已就绪的模型请求直接提交给 vLLM，引擎按可用的序列名额、token 预算和显存调度。旧命令中的 `--batch-wait-ms` 仍可解析，vLLM 模式下实际等待凑批时间为 0。

查看 `GET /health`，`scheduling_mode: "async_llm"` 表示服务使用官方异步引擎。`batch_stats` 中的 `submitted_decodes`、`in_flight_decodes` 和 `peak_in_flight_decodes` 分别是服务接收的模型解码请求总数、尚未返回的数量、尚未返回数量的峰值。后两项可包含仍在等待引擎调度的请求。

服务检测到共享 vLLM 引擎退出或底层调度失效后，`GET /health` 会报告 `ready: false`。当时正在解码或排队的请求可能返回 HTTP 500，引擎不可用期间新请求返回 HTTP 503。重启服务会清空内存中的会议上下文。

音频格式错误或超长、同一会议重叠发包、容量已满、引擎失败，都会返回相应的非 200 状态码。网络超时时，已经接收的包可能仍在处理，重复 POST 会有重复转录的风险。 需要补查时，先读本场 `GET /v1/meetings/{meeting_id}/result`。服务只保留最近一次结果，下一次成功操作可覆盖它，暂停后的会话回收也会释放它。部署方排查截断时可以查看服务日志或最近一包的诊断记录 `GET /v1/meetings/{meeting_id}/result`。正常对接只用两个 POST 接口。

### 从 HTTP 错误定位到具体请求

新版服务会把拒绝原因和推理异常同时打印到启动终端的标准错误。即使用原来的 `> logs/service.log 2>&1` 方式启动，也能在这个文件中搜索 `request_rejected`。例如同一会议的上一包还在推理时，日志会给出 `reason=in_flight`、`blocking_phase=processing`、阻塞请求的 ID 和已耗时的毫秒数。

调用方可在 `raise_for_status()` 之前读取 JSON。被拒绝的包带有 `accepted: false`、`reason`、`detail` 和 `request_id`。已接收但处理失败的包带有 `accepted: true`、`error_type`、`error` 和已提交的 `text`，重发整包可能重复提交音频。

~~~python
if not response.ok:
    print(response.headers.get("X-Request-ID"), response.text)
~~~

服务默认将全局请求日志追加到仓库下的 `Fourth/logs/http-requests.jsonl`。可在启动命令中加 `--request-log /data/logs/fourth-http.jsonl` 指定位置。启动时会打印实际路径，目录无法写入时改写到标准错误。每条记录使用 UTC 时间，文件达到 20 MiB 后轮转，最多保留 5 个历史文件。用这份日志查请求号、状态码、耗时和转录字符数。要看每轮正文，打开下文的会议日志。

在仓库根目录执行以下命令，按会议或请求查询。较早的记录也可能在同目录的 `.1` 至 `.5` 文件中。

~~~bash
jq -c --arg m 'meeting-001' 'select(.meeting_id == $m)' Fourth/logs/http-requests.jsonl
jq -c --arg r '替换为请求ID' \
  'select(.request_id == $r or .blocking_request_id == $r or .last_request_id == $r)' \
  Fourth/logs/http-requests.jsonl
~~~

- `request_rejected` 且 `reason=in_flight` 表示本次请求被拒绝。用 `blocking_request_id` 查上一条请求。`blocking_operation` 标识正在执行的操作，`blocking_phase=upload` 表示还在收包，`processing` 表示正在处理。每个会议串行发包，最后一包返回后再调用 `/end`。
- 若上一包正在处理具体音频轮，`409 in_flight` 还给出 `blocking_turn` 和 `blocking_turn_elapsed_ms`，便于直接定位到该会议的逐轮日志。
- `/health` 中的 `idle_timeout_seconds` 为 `null`，表示服务会在两次音频请求之间持续等待。旧启动命令中的 `--idle-timeout-seconds` 已停用。
- `429 meeting_capacity` 和 `429 inference_capacity` 分别表示会议容量和并发请求容量已满。响应的 `used` 和 `limit` 给出当前占用和配置上限。引擎不可用时，新请求收到 `503 model_unavailable`。
- `reason=ended` 表示该会议已正式结束。可用 `last_request_id` 查相应的结束请求，检查调用方发送 `true` 的时机。
- 成功请求的 `request_finished` 给出耗时 `duration_ms` 和新增文本的字符数 `src_chars`。`src_chars=0` 是有效结果。如果前一包在客户端超时，服务器可能仍在处理，先查该会议的日志或 `GET /v1/meetings/{meeting_id}/result`。该接口返回最近一包的状态，自动重发同一包可能重复转录。

### 按会议号查看逐轮转录

默认 HTTP 配置使用 `HTTP_EVENT_LOG_MODE=readable`。每次会话写一份 `events.jsonl`，例如

~~~text
Fourth/logs/http-debug/6424126945/2026-11-27_14-32-05_8e10cfcff830/events.jsonl
~~~

第一层是调用方的会议号，第二层是北京时间的开始时间和本次会话的短 ID。同一会议号再次开会时会生成新的场次目录。新会议因容量已满被拒绝时，可以在全局请求日志中按会议号和请求号查询。已有会议的拒绝事件也记入该场次日志。含路径分隔符等特殊字符或过长的会议号会以可读前缀加摘要保存，日志中有完整会议号。在仓库根目录用以下命令可以跟随该会议号最近写入的日志。

~~~bash
meeting=6424126945
file=$(ls -t "Fourth/logs/http-debug/$meeting"/*/events.jsonl | head -n 1)
tail -n 20 -f "$file"
~~~

| 事件 | 看什么 |
|---|---|
| 收包 | 音频通过校验后写入包号与录音起止秒数。用请求号对照调用方记录。 |
| 逐轮 | 查看轮号、新增音频区间、`DIRECT` 或 `WAIT` 和本轮耗时。`模型正文` 是该轮最终采用的可展示文字。「本轮输出拦截」记录单轮重复早停或固定短句命中时的候选和最终结果。「重复处理」记录跨轮重复触发的处理。 |
| 说话人切换 | 在 `readable` 模式即可查看。「逐轮」按解码阶段列出带 `<\|SPK_CHANGE\|>` 的候选，保留标记在文字中的原位置。「最终提交」展示实际采用的带标记正文，WAIT 时为空字符串。触及 token 上限的候选单列在「解码触顶」事件中，可查看完整候选和换人标记数。 |
| 换人延迟回包 | 按包号对照「上次暂存」「本次返回正文」「本包结束后暂存」和「待发说话段数」。暂存时可查看「换人暂存起始轮」「计划释放轮」，释放时可查看「触发释放轮」「释放原因」。 |
| 说话人合并复核 | 查看「复核音频_s」「复核候选」「采用正文」及耗时。「到期轮直接合并解码」记录本轮的解码路径，「合并历史已采用」记录下一轮是否沿用整段音频与回复。到期轮直接采纳合并结果时，「原逐轮正文」仅含之前暂存的词句。本包实际交付的全文见「返回」事件中的 `src`。 |
| 逐轮 · 连续WAIT复核 | 对照「首次候选」「复核候选」「最终动作」以及复核音频的起止轮。后续提交有效正文时，「连续WAIT复核已重新启用」标出下一段 WAIT 可以重新计数的轮次。 |
| 解码触顶 | vLLM 报告达到生成长度上限时立即写入。按包号和轮号查看完整未提交候选、实际输入历史、连续重复和历史正文匹配的线索。 |
| 窗口裁剪 | 查轮号、裁剪原因，以及移出和保留的录音区间。模型上下文的裁剪不会移除已归档的 WAV。 |
| 开始保存音频 | 查起录的会议轮号 `触发轮` 和当时的 `连续WAIT轮数`。 |
| 返回 | `HTTP` 为服务端响应码，成功时 `src` 是服务写入响应的字段值。遇到暂存、解码缺口或失败也在这一行注明。 |
| 拒绝 | 同一会议收到 409 时，用占用中的包号和轮号追查慢请求。占用方仍在上传时尚无轮号。 |
| 收尾请求 / 会议结束请求 | 记录 `/end` 的 `post_msg_end_msg` 布尔值。普通收尾后可续传。正式结束成功后释放活动会话。 |

例如第 7 包依次有第 19 轮提交“我觉得”、第 20 轮提交“可以。”、第 21 轮等待，返回行会记录 `"src":"我觉得可以。"`。请求号对应响应头 `X-Request-ID`。包号按本场收到的音频请求依次编号，包含被拒绝的请求。

默认 `readable` 模式就能排查解码触顶。需要查看平常各轮的模型输入、原始回复或解码耗时细项时，在 `Fourth/http_config.sh` 设置 `HTTP_EVENT_LOG_MODE=detailed` 并重启。同一场次目录会额外写入采用 UTC 时间的 `trace.jsonl`。两种模式下的 `events.jsonl` 使用相同的简洁格式。用 `GET /health` 的 `event_log_mode` 可查看当前模式。

### 排查连续 WAIT

默认 HTTP 配置启用复核并指定 `--debug-dir`。该会议首次达到复核阈值时，服务把触发的全部音频轮写入 `<debug-dir>/<会议号>/audio/`，此后逐轮保存到本场结束。文件名包含场次 ID 和轮号，例如 `<session_id>-turn-000008.wav`。即使复核仍是 WAIT，之后出的正文也继续留档。比如第 4～8 轮触发，第一批 WAV 对应第 4、5、6、7、8 轮，后续文件按会议轮号接续。

独立的 `HTTP_SAVE_WAIT_AUDIO` 控制原有连续 11 轮 WAIT 留档；上述复核留档在 `HTTP_SAVE_WAIT_AUDIO=false` 时也生效。两种日志模式都支持复核留档。`GET /health` 的 `wait_review_audio_capture` 表示是否启用复核触发留档，`save_wait_audio` 表示是否开启旧策略。

只开旧策略时，例如第 71～81 轮全部 WAIT，场次目录的 `audios/turn-000081.wav` 是第一份文件。复核自动留档可在会议号目录的 `audio/` 按场次 ID 查找。

~~~bash
jq -c 'select(."事件" == "开始保存音频" or has("连续WAIT复核") or has("连续WAIT复核已重新启用"))' "$file"
~~~

每个 WAV 只含当轮新增音频，格式为 16 kHz、单声道、小端 IEEE float32。复核目录 `audio/` 的短尾轮按实际样本保存；旧目录 `audios/` 的短尾轮包含模型使用的补零。一个 5 秒的 HTTP 包按默认步长会拆为 5 轮。遇到写盘错误，可按会议号在 `http-requests.jsonl` 中查 `debug_archive_error`。

用前面设置的日志路径 `$file` 运行下面这行，可按“轮号、录音区间、动作、模型正文、音频文件”的顺序列出成功保存的逐轮记录。`音频文件` 相对于该 `events.jsonl` 所在的场次目录。保存的 `WAIT` 轮在日志中明确记录 `"模型正文":""`。如果下一轮 `DIRECT` 提交了一句长话，正文也可能包含前几轮已经听到的词。

~~~bash
jq -r 'select(has("音频文件")) | [."轮", (."新增音频_s" | tojson), ."动作", (."模型正文" | tojson), ."音频文件"] | @tsv' "$file"
~~~

触发时一次补写的 WAV 列在「开始保存音频」的 `回补音频` 数组里，每项对应一个轮号和一个文件路径。触发前已经写出的逐轮日志保留原样。

要找某场会议耗时超过一秒的轮次，沿用上面的 `$file`，直接查看这些轮的全部字段：

~~~bash
jq -c 'select(."事件" == "逐轮" and ."本轮耗时_ms" >= 1000)' "$file"
~~~

筛选本轮输出被拦截的记录，逐条对照模型原候选、写入历史的回复和实际提交的正文。

~~~bash
jq -c 'select(has("本轮输出拦截")) | {"包": ."包", "轮": ."轮", "本轮输出拦截": ."本轮输出拦截"}' "$file"
~~~

### 排查一轮生成到长度上限

在 `events.jsonl` 中先查「解码触顶」，再按同一包号查看收包、逐轮和返回。下面的命令可以先列出触顶的包与轮，再展开某一包的完整记录。

~~~bash
jq -c 'select(."事件" == "解码触顶") | {"包": ."包", "轮": ."轮", "请求号": ."请求号"}' "$file"
jq 'select(."包" == 318)' "$file"
~~~

「解码触顶」在本次生成结束、下一次尝试开始前落盘，随事件保存被丢弃的完整候选，包括模型生成的特殊标记与换行。先对照送入本次模型的历史和候选，查看是否连续重复某个短句，或复述了哪轮历史正文。匹配结果只能说明字符串相同。某条候选与历史中的真实发言相同，也可能是说话人确实又说了一遍。

若缩短历史后重试，在后面的逐轮记录查看该次尝试耗时和最终动作，并用同包的 `返回.src` 核对调用方收到的正文。一次异常轮可能导致后续多个请求被 409 拒绝，这些拒绝只需追到同一个占用包和轮。旧日志写入时已经丢弃的候选无法从最终回复还原。

只看重复处理的轮次可以运行下面的命令。核对“命中轮及原文”和“阈值_正文轮数”可看出为什么拦截；“重推输入”列出实际送入的历史 WAIT 音频轮、当前音频轮及预填前缀。“拦截的原候选”“重推正文”“本轮提交正文”依次对应三份文本。下一次解码使用的局部历史从“下一轮历史起始轮”开始。一个 HTTP 包可能包含多轮，整包返回值见同包的 `返回.src`。若本轮已因长度上限用过一次重试，“已执行局部重推”为 false，日志会注明原因。

~~~bash
jq -c 'select(has("重复处理")) | {"轮": ."轮", "录音": ."新增音频_s", "处理": ."重复处理"}' "$file"
~~~

## 用真实音频测延迟

~~~bash
python Fourth/tools/bench_http.py /data/test/meeting.16k.wav \
  --url http://127.0.0.1:18892 --wire-format json-f32 \
  --concurrency 1 2 4 8 --seconds 16 --slo-ms 1000
~~~

该示例需要至少 240 秒的 16 kHz 单声道 PCM16 WAV。每个模拟会议取不同的片段，按音频就绪时间发包，测量调用方实际拿到 `src` 的耗时。空字符串也算一次成功的 HTTP 回复，压测会单独统计空结果。
