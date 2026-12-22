# Fourth · 多语言流式 ASR

Fourth 从带语种、说话人和逐段时间戳的原始 JSONL 构建流式 SFT 数据。默认每轮接收 1 秒音频。模型提交原语言正文时先输出 `<|DIRECT|>`，无正文时单独输出 `<|WAIT|>`。换人时在新说话人的第一段正文前输出 `<|SPK_CHANGE|>`。同一人换语种时，`build_sft.py` 直接续写，独立的 `recast_1s.py` 沿用语种或说话人任一变化就标记切换的规则。

## 1. 从原始标注生成训练集

### 更新已有训练 JSONL 的 system prompt

`build_sft.py` 和 `recast_1s.py` 在默认的 `speaker`、`normalized` 配置下，把下面这条指令直接写入每条样本的 `messages[0].content`。

~~~text
Transcribe new speech. Use <|DIRECT|> for text, <|WAIT|> to wait, and insert <|SPK_CHANGE|> when the speaker changes. Use digits for numbers. Transcribe in the original language. Do not translate.
~~~

Web 和 HTTP 在默认的 `speaker`、`normalized` 配置下使用下面的原语转录指令。已有训练集可以通过替换脚本换用同一条指令，保留音频、正文、动作和换人位置。重铸脚本的默认指令保持不变。

~~~text
Transcribe speech exactly as spoken. Always follow the language of the current speech, regardless of the language of previous transcripts. Preserve all language switches. Never translate or paraphrase.

Use <|DIRECT|> for new text and <|WAIT|> when no text is ready. Insert <|SPK_CHANGE|> when the speaker or language changes. Use digits for numbers.
~~~

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u Data-Scripts/replace_sft_prompt.py datasets/sft90_gspo10_1128/residual_20000/train/train.1000ms.jsonl
python3 SFT-Scripts/check_sft.py datasets/sft90_gspo10_1128/residual_20000/train/prompt_v3/train.1000ms.jsonl --rows 100
~~~

脚本逐行匹配两版旧的完整 speaker 指令，分别以 `Use digits for numbers.` 和 `Do not translate.` 结尾。终端汇总中的 `replaced` 表示本次替换数，`already_current` 表示已是新版，`other_prompts` 表示原样保留的其他指令。若 `other_prompts` 大于零，训练前请确认这些指令符合预期。

默认写入输入文件旁的 `prompt_v3/`，文件名保持不变。脚本会复制配套的 token 清单，纯 speaker 数字规范化数据缺清单时会补齐。同目录有 `turns.jsonl` 时，先核对每行原始校验值，再同步写出新索引。如果手工拼接的最终训练集和该索引无关，加 `--no-turns` 跳过索引。可以用 `--output 新目录/train.jsonl` 自选输出位置，或用 `--in-place` 在校验通过后替换原文件。请预留一份训练集和索引的磁盘空间。**换指令后，用新文件重新构建 packing cache。**

### 从两个静音目录全量构建一份 1 秒 SFT 文件

把下面的两个目录改为已确认没有人声的音频目录。`--timestamps` 指向划分前的完整标注，这样预留的 10% 录音也会排除。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u Data-Scripts/build_silence_sft.py \
  /data/silence_a /data/silence_b \
  --timestamps /data/yb/Code/OmniCommit/Fourth/datasets/timestamps/All_data/Train_data/timestamped.jsonl \
  --output /data/yb/Code/OmniCommit/Fourth/datasets/sft90_gspo10_1128/train.silence.1000ms.jsonl \
  --workers 32
~~~

脚本递归扫描两个目录，按完整文件名匹配原始记录的 `audios`，包含扩展名、区分大小写、忽略目录。原始标注中已有的文件名一律排除。两个目录及其子目录有同名文件时，按输入目录顺序选第一份可解码的文件。不同录音如果同名也会合并，改名复制件不会按内容比对。遇到时间戳格式错误会报告行号并停止。

双目录模式没有抽样上限，只写 `--output` 指定的 JSONL，已有文件不会被覆盖。每条录音一行，每秒一个 `<|WAIT|>`，不足一秒的尾块仍保留，结束轮再给一个 `<|WAIT|>`。脚本不做 VAD，跳过损坏、空文件和训练读取器无法解码的文件。拼接后沿用正常 SFT 的 token 清单，训练时仍需能读取原音频。

### 旧版单目录抽样生成最多 3000 条全 WAIT 样本

传入已确认全程无人说话的音频根目录，脚本会递归查找各层子目录中的 WAV 等音频文件。每条录音占一行，按可解码的真实帧数构建 Fourth 的虚拟音频引用，默认每 1000 ms 一轮。音频轮和最后的 `<end_of_audio>` 均监督 `<|WAIT|>`。例如 2.35 秒录音有 3 个音频轮和 1 个结束轮。尾块覆盖最后 0.35 秒，训练读取时按既有规则补齐输入。采样假设文件夹已按无人声筛选，生成时无需运行 VAD 或 ASR。

~~~bash
cd /data/yb/Code/OmniCommit
python Fourth/Data-Scripts/build_silence_sft.py /data/silence_wavs \
  --output-dir datasets/silence_3000
python Fourth/SFT-Scripts/check_sft.py datasets/silence_3000/train.1000ms.jsonl --decode
~~~

将 `/data/silence_wavs` 换成训练容器可持续读取的真实目录。默认 `--count 3000 --seed 42 --chunk-ms 1000 --number-format normalized`。`--count` 是有效录音上限。有效录音不超过 3000 条时全部写入，超过时按固定种子抽取 3000 条。脚本跳过损坏、零时长的文件，同一源文件的多条链接只计一次。如果可用录音为 0，脚本会报错。

输出目录包含 `train.1000ms.jsonl`、`token.txt` 和 `train.1000ms.jsonl.tokens.txt`。两个 token 文件都沿用 Fourth 的完整协议，静音样本的每个 assistant 目标只有 `<|WAIT|>`。`recast.events` 中的 `silence_only` 供数据校验使用。按下例合并到现有 1 秒语音训练集，沿用原 SFT 命令。

~~~bash
cat datasets/fourth_merged_1s_v2/train.1000ms.jsonl datasets/silence_3000/train.1000ms.jsonl \
  > datasets/train.with_silence.1000ms.jsonl
cp datasets/fourth_merged_1s_v2/train.1000ms.jsonl.tokens.txt \
  datasets/train.with_silence.1000ms.jsonl.tokens.txt
~~~

### 直接用现有分段做 1 秒重铸

如果一条音频已经有合适的分段，用 `Data-Scripts/recast_1s.py`。传入原始 JSONL：每行需要 `audios`、带语种和说话人的 assistant 参考转录、`output.segments[].source_text`，以及与原段一一对应的 `timestamps[].start_ms/end_ms`。时间相对当前音频起点，以毫秒计。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python Data-Scripts/recast_1s.py \
  /data/yb/Code/OmniCommit/datasets/timestamped.jsonl \
  --output-dir /data/yb/Code/OmniCommit/datasets/fourth_source_1s

python SFT-Scripts/check_sft.py \
  /data/yb/Code/OmniCommit/datasets/fourth_source_1s/train.1000ms.jsonl \
  --rows 100 --decode
~~~

每个原段结束后才允许提交，按原文顺序处理。若最后一个切换片段在本轮起声且已有可提交正文，就把它连同 `<|SPK_CHANGE|>` 留到下一轮。前面已有的文字照常提交，没有文字时才输出 `<|WAIT|>`。下一轮即使静音或再次换人，也会先交付上轮暂存的内容。最后一个有效音频轮释放全部剩余正文，包括不足一秒的尾轮。

| 音频输入（/ 分隔相邻的 1 秒轮） | 逐轮训练目标（换表示 `<|SPK_CHANGE|>`，省略 `<|DIRECT|>`） |
|---|---|
| A / B₁ / B₂ | A / WAIT / 换B₁B₂ |
| AB / C₁ / C₂ | A / 换B / 换C₁C₂ |
| AB₁ / B₂ / C₁ / C₂ | A / 换B₁B₂ / WAIT / 换C₁C₂ |
| A / B / C（末轮） | A / WAIT / 换B换C |

起声早于当前轮的片段已经自然等待过，原段结束时即可提交。段内有经过校验的子时间戳时用它定位切换，否则用原段起点。构建器只改标签提交时间，继续引用原 WAV，不切文件。每条记录的 `recast.events` 用 `switch_deferred` 标出实际推迟的轮次，`speaker_change` 标出最终提交标记的轮次。总推迟轮数见 `summary.json` 的 `by_chunk_ms.1000.switch_deferred_turns`。

`recast_1s.py`、`recast_terms_1s.py` 和 `build_full_sft.py` 默认启用 `--tail-policy short-open` 和 `--continuation-gap-ms 300`。尾隙严格小于 1 秒时，训练引用截止到标注结束，去除普通末尾句号，不追加结束轮。需要保留原有标点和完整音频时可显式指定 `--tail-policy keep --no-continuation-punctuation`。`recast_1s.py --legacy` 保留旧默认值。三份数据合并训练见[全量构建说明](Data-Scripts/full_sft.md)。

大批量重铸可以追加 `--workers 4`。每个 CPU 进程独立处理不同记录，主进程按源行顺序写训练文件和拒绝记录。默认使用 1 个进程，进度日志中的 `rows/s` 是从启动起的平均处理速度。

句中规则检查同一人、同一语种的中英文相邻片段。两段的标注间隔须在 0 到指定毫秒数之间，且文字须命中明确的接续句式。例如“从目录上。｜也能反映”会去句号，“如果明天下雨。｜我们就改线上”会改为逗号，“我知道。｜这件事我来处理”会保留句号。`｜` 代表原有段界。

换人、换语种和重叠发言处保留原标点。拼接录音只处理 `synthesis.clips` 能确认属于同一素材的相邻两段。英文去句号后若两词会粘连，补一个空格。录音末尾仍由 `--tail-policy` 单独控制。

结果直接写入 `train.1000ms.jsonl`。在 `summary.json` 的 `by_chunk_ms["1000"]` 中，`internal_period_candidates` 是通过间隔、归属和基本字形筛选的句号数，`internal_periods_removed` 是句中去掉的句号数，`internal_periods_to_comma` 是句中改为逗号的数量，`terminal_periods_removed` 单独统计录音末尾。

### 已跑完第一步合并的训练集

`merge_timestamped_segments.py` 完成时才发布 `full_10000h_augmented.merged_v2.jsonl`。每行保留原音频路径和参考转录，`output.segments` 存新分组，`timestamps` 存对应区间。新合并组的 `timestamps[].spans` 保留细时间，`merge_source_units` 指向原段。合并阶段保留末尾标点，也没有添加录音自然结束标记。可直接把这份输出交给第二步。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python Data-Scripts/build_sft.py \
  /data/s50062929/FLEX/SFT_data/full_10000h_augmented.merged_v2.jsonl \
  --output-dir /data/yb/Code/OmniCommit/datasets/fourth_merged_1s_v2 \
  --chunk-ms 1000 --release-on merged-unit --tail-policy short-open

python SFT-Scripts/check_sft.py \
  /data/yb/Code/OmniCommit/datasets/fourth_merged_1s_v2/train.1000ms.jsonl \
  --rows 100 --decode
~~~

`merged-unit` 直接使用已合并语义段。在每个音频窗口结束时，按参考顺序一次提交所有已说完的连续段，没有可提交内容才产生 `<|WAIT|>`。同一人换语种时直接转录新语种的正文；每次换人在新人的第一段正文前插入 `<|SPK_CHANGE|>`。例如 A 的“准备好了吗？”在 0.55 秒结束，B 的“好。”在 0.78 秒结束，B 随后的英语在 1.25 秒结束。第一秒的目标是 `<|DIRECT|>准备好了吗？<|SPK_CHANGE|>好。`，英语在下一轮交付。混合归属段有可靠子时间时可以分归属提交，只有整段时间时要等段末。重叠发言维持参考顺序。

| 尾部选项 | 适用数据与训练行为 |
| --- | --- |
| `keep`（默认） | 完整录音。处理到 WAV 末尾，保留参考标点，再训练 `<end_of_audio> → <\|WAIT\|>`。 |
| `short-open` | 本次截取数据的启发式选项。以 WAV 总长减去最晚标注结束时间，尾隙严格小于 1000 ms（含零）时，按开放尾部处理。正好 1000 ms 及以上走完整录音流程。 |
| `annotated-prefix` | 整批都只保证前缀有转录时使用。所有样本在标注结束处停止，长尾也不产生无标注音频轮。 |

开放尾部仅生成到最后有效标注的虚拟音频引用，最后一个音频回复有正文，后面不追加结束事件。尾隙不足一秒时可移除最后一个独立的句末句点，保留原词、内部标点、问号、感叹号、省略号以及规则能识别的缩写。若句号单独占一个有时间的段，移除后可回退到上一段正文的结束时间。源 WAV、合并标注及参考原文保持原样。`short-open` 也会命中快速收尾的完整句子，时间差本身无法鉴定音频是否被截断。

在 `summary.json` 的 `by_chunk_ms` 中查看 `open_ended_rows` 和 `terminal_periods_removed`。每条开放样本的 `recast.events` 以 `annotation_end` 结束，`supervised_frames` 和 `source_frames` 分别记录监督截止帧和源音频总帧数。

构建结束后，在 Fourth 的 SFT 环境中直接训练这份 `train.1000ms.jsonl`。同目录的 `train.1000ms.jsonl.tokens.txt` 由构建脚本生成，训练入口会自动读取。下面沿用 8 卡、packing 4096、全局 batch 128、1 个 epoch，每 1000 步保存一次。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
mkdir -p logs
nohup bash SFT-Scripts/train_sft.sh \
  /data/yb/models/qwen3_omni_mcore_3.12.1 \
  /data/yb/Code/OmniCommit/datasets/fourth_merged_1s_v2/train.1000ms.jsonl \
  /data/yb/Code/OmniCommit/output/fourth-merged-1s-v2 \
  --gpu-ids 0,1,2,3,4,5,6,7 --attention_backend flash \
  --packing true --padding_free true \
  --max_length 4096 --packing_length 4096 \
  --micro_batch_size 2 --global_batch_size 128 \
  --max_epochs 1 --split_dataset_ratio 0 --save_interval 1000 \
  > logs/train_fourth_merged_1s_v2.log 2>&1 < /dev/null &
~~~

### 从未合并的原始标注开始

将整个 `Fourth/` 目录放到服务器，确认容器能读取原始音频路径。在已有数据环境中执行：

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python -m pip install -r requirements-data.txt
python Data-Scripts/build_sft.py \
  /data/yb/Code/OmniCommit/datasets/timestamped.jsonl \
  --output-dir /data/yb/Code/OmniCommit/datasets/fourth_1s_v1 \
  --chunk-ms 1000 --short-ms 300
~~~

输入每行应含以下字段。时间单位为毫秒，起点是该行的音频文件起点。

| 字段 | 用途 |
| --- | --- |
| `audios` | 单个可读的源音频。脚本读取真实帧数、采样率和总时长。相对路径默认以 JSONL 所在目录为基准，也可以指定 `--audio-root`。 |
| `messages` | 单条 assistant 参考转录，包含 `<zh><spk1>` 等原始标记。重复的同人同语标记可以提供原始断句依据。支持已有的 `content_original`。 |
| `output` | 对象或 JSON 字符串，含 `segments[].source_text`。脚本利用对应的文本和归属做核验，重新计算每轮动作。 |
| `timestamps` | 与 segments 对应的 `start_ms/end_ms`。有 `spans` 时校验其正文、语种、说话人及起止时间；有 `index` 时依据从 1 开始的索引对应。 |
| `tags` | 可保留源数据已有的蒸馏标签。最终动作由新的提交规则决定。 |

**合并与重铸。** 先在同人同语范围内，利用原始段界、已对齐的短片段、数字连续部分等依据合并。300 ms 是短片段候选阈值。独立短答、跨人和跨语片段各自保留。再按实际音频样本位置逐轮处理：

- 本轮已提交得出一个分句、其后还有新起的零碎尾巴时，优先在已有标点处收住，后续从尾巴接着提交。
- 同一窗口里旧语种或旧人的末尾和新段开头都有标注时，优先发旧段。新段即使已经完整，也可以下一轮才发。下一轮新到的音频可以是静音。
- 上一轮暂存的完整文字按原序释放。一秒内 A→B→A 时，会在 B 和返回的 A 前分别标记换人。长间隔之后只有新人开口时，首个完整单元可以立即提交。
- 短间隔连续对白使用可靠标注边界。粗段缺少内部分时依据时，以有证据的整段释放。重叠发言保留参考顺序。源数据已有的错字、错标点或错误归属需要另外清洗。
- 最后一个实际音频轮释放余文，然后发送文本事件 `<end_of_audio>`，目标为 `<|WAIT|>`。脚本对每条成品比对参考正文、标点、空格与换人顺序，失败行单独记录。

默认按准备好的语义单元提交。若目标是细粒度对照，可以传 `--release-on timed-span`，使用经过校验的子段，已经合并保护的短语保持完整。同时传 `--chunk-ms 800 1000` 会对同一输入分别构建两套数据。输出目录需能容纳整套产物，已有同名文件时选择新目录。

## 2. 查看训练行与构建记录

| 输出文件 | 内容 |
| --- | --- |
| `train.1000ms.jsonl` | 每条有效原始录音一行。模型输入是 `audios` 和 `messages`，附加的 `recast` 用于核对时间和提交行为。 |
| `token.txt` | 本次构建的三行 token 清单。 |
| `train.1000ms.jsonl.tokens.txt` | 与 `token.txt` 相同的逐字节副本。训练和预检通过训练文件名自动找到它。 |
| `rejected.jsonl` | 输入行号和失败原因。单条坏数据会跳过，后续行继续处理。 |
| `summary.json` | 通过/拒绝数、每个步长的合并和延后次数、音频轮数、WAIT 数及最大未标注时间间隔。 |

`audios` 的每个虚拟引用包含原 WAV 路径及截取区间。构建阶段不生成每秒一个新 WAV。训练时按引用裁剪源音频后再做特征提取，请保留服务器上的原文件。

例如同一秒先听到 A 问完、再听到 B 完整回答「能。」，下一秒继续保留在录音中：

~~~text
第 1 轮  0.0–1.0 s     <|WAIT|>
第 2 轮  1.0–2.0 s     <|DIRECT|>能听见吗？
第 3 轮  2.0–3.0 s     <|DIRECT|><|SPK_CHANGE|>能。
结束事件               <|WAIT|>
~~~

这个三轮示例的辅助字段如下。轮次从 1 开始，`audio_end` 标出最后一轮实际音频。多枚换人符号在同一轮时，`speaker_change` 事件只记录一次，具体位置保存在该轮 assistant 正文中。

~~~json
{
  "recast": {
    "source_audio": "/data/meetings/example.wav",
    "chunk_ms": 1000,
    "merged_units": 0,
    "events": [
      {"turn": 2, "kind": "switch_deferred"},
      {"turn": 3, "kind": "speaker_change"},
      {"turn": 3, "kind": "audio_end"}
    ]
  }
}
~~~

`punctuation_deferred` 代表已经到期的尾部因标点截断而延后。单元本身还没有到结束时间时自然等待，不计入延后。用下面的命令逐轮查看第一行，或验证前两行的真实音频引用：

~~~bash
python - /data/yb/Code/OmniCommit/datasets/fourth_1s_v1/train.1000ms.jsonl <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as source:
    row = json.loads(source.readline())
print(row["recast"])
for turn, message in enumerate(row["messages"][2:-2:2], 1):
    print(turn, message["content"])
print("EOF", row["messages"][-1]["content"])
PY

python SFT-Scripts/check_sft.py \
  /data/yb/Code/OmniCommit/datasets/fourth_1s_v1/train.1000ms.jsonl \
  --rows 2 --decode
~~~

### 从成品训练 JSONL 筛选录音

已有 `train.1000ms.jsonl` 可以直接逐行过滤，无需原始分段、模型或 WAV 解码。下面的命令生成一份用于标点对照实验的训练集。保留行沿用输入里的音频引用、正文、轮次和顺序。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python Data-Scripts/filter_final_sft.py \
  /data/yb/Code/OmniCommit/datasets/fourth_source_1s/train.1000ms.jsonl \
  --output-dir /data/yb/Code/OmniCommit/datasets/fourth_filter_v1 \
  --policy strict
~~~

两个模式均使用 Fourth 训练校验器检查动作、消息和虚拟音频引用。**每个音频轮都只输出 `<|WAIT|>` 的有效录音全部保留。** 这个判断直接读取 assistant 各轮的目标，兼容带或不带 `silence_only` 标记的样本，也兼容没有 `recast` 的旧版完整录音。带正文的录音按同一回复及相邻 DIRECT 检查句号，遇到 WAIT 或换人标记就重新计数。

| 模式 | 整条录音的去向 |
| --- | --- |
| `conservative`（默认） | 格式错误、协议不符，或同一段连续正文至少两处命中中英文接续句式的录音进入排除文件。单处命中、连续碎句和句号两侧文字重复进入复核清单，同时留在训练集。 |
| `strict` | 上述复核候选也整条移出训练集。例如“我知道。知道你有点问题。”会被隔离，真实口语重复也可能命中。 |

“连续碎句”取至少四个连续的短陈述句，每句一至三个汉字或一至两个用 ASCII 字母拼写的词，其中至少两句不在常见简答词表中。“句号两侧重复”取前句末尾与后句开头相同的二至八个汉字，跳过词表里的简答。两项都按文字表面形式筛选，其他使用汉字或拉丁字母的语种也可能命中。成品行通常只保留音频块时间，无法还原真实词间停顿。

输出目录在处理完毕后发布。`train.filtered.jsonl` 及同名的 `.tokens.txt` 供原 SFT 启动脚本使用。脚本优先读取输入训练集同名的 `.tokens.txt`。缺少该文件时，采用第一条通过筛选的有正文录音的协议。若所有保留样本均为全 WAIT，则采用其中第一条的协议。混入其他已知 Fourth 协议的全 WAIT 录音时，只调整该行的 system 指令以匹配训练协议，保留原数字格式设置、音频引用和每一轮 WAIT。

终端最后打印有效全 WAIT 录音的保留数和输入数。`summary.json` 中的 `validated_before.silence_only_rows` 和 `kept_after.silence_only_rows` 应相等。`invalid_all_wait_rows` 单列能读出全 WAIT 目标但结构损坏的行数，例如音频引用无效。`rejected.jsonl` 记录原行号、原因和原数据，文本命中附轮次和上下文。`review.jsonl` 只列仍保留的候选。

## 3. 训练

在原来的 MCore / ms-swift 镜像中使用本目录的脚本。以下是已有的八卡、4096 packing、micro batch 2、global batch 128、一轮、每千步保存配方：

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
bash SFT-Scripts/train_sft.sh \
  /data/yb/models/qwen3_omni_mcore_3.12.1 \
  /data/yb/Code/OmniCommit/datasets/fourth_1s_v1/train.1000ms.jsonl \
  /data/yb/Code/OmniCommit/output/fourth-speaker-full-1s \
  --gpu-ids 0,1,2,3,4,5,6,7 --attention_backend flash \
  --packing true --padding_free true \
  --max_length 4096 --packing_length 4096 --micro_batch_size 2 \
  --global_batch_size 128 --max_epochs 1 --split_dataset_ratio 0 --save_interval 1000
~~~

启动日志会显示 `[train] vocab-update=full (word_embeddings and output_layer)`。输入词嵌入表和输出词表整表参与优化，包括普通转录用词、标点和协议 token。Thinker 继续训练 LoRA，音频编码器和对齐层冻结。assistant 的正文和正文中的换人标记一起参与监督。训练时需要为两张完整矩阵保留梯度和优化器状态。之前按本页三枚 token 构建的 Fourth 数据可以直接使用。训练集同名 token 文件按以下顺序保存：

~~~text
<|WAIT|>
<|DIRECT|>
<|SPK_CHANGE|>
~~~

如使用 ms-swift 4.1.3 的 HF 基座入口，选择对应的脚本和原始 HF 模型：

~~~bash
bash SFT-Scripts/train_sft_swift4.sh \
  /data/models/qwen3_omni_original_hf \
  /data/yb/Code/OmniCommit/datasets/fourth_1s_v1/train.1000ms.jsonl \
  /data/yb/Code/OmniCommit/output/fourth-speaker-full-swift4 \
  --gpu-ids 0,1,2,3,4,5,6,7 --save_steps 1000
~~~

如需在训练环境检查编码长度和特殊 token 的监督位置：

~~~bash
python SFT-Scripts/audit_encoded_lengths.py \
  /data/yb/Code/OmniCommit/datasets/fourth_1s_v1/train.1000ms.jsonl \
  --model /data/models/qwen3_omni_original_hf --rows 2 --max-length 4096 \
  --report /data/yb/Code/OmniCommit/datasets/fourth_1s_v1/encoded-audit.json
~~~

## 4. 合并并启动 Web

在 `Fourth/` 目录运行下面的命令。将第二个位置参数替换为实际含有 `adapter_config.json` 和适配器权重的 checkpoint 目录，传入本次训练的 token 清单。脚本在 Swift 写完模型后统一 tokenizer 的特殊标记格式，重新加载 tokenizer 和音频 processor，并将输入和输出词表逐行与 checkpoint 中保存的两张矩阵核对。看到 `[merge] SUCCESS` 后，Web、HTTP、批量推理和 GSPO 都可以使用第三个位置参数指定的同一个 HF 目录。GSPO 使用 `speaker` 协议的 Fourth 模型。

本项目当前训练镜像使用 Swift 3.14.2。Swift 3.12 和 3.14 镜像均走已有的 3.x 合并命令。合并时的实际依赖版本记录在 `omnicommit_merge_report.json` 的 `runtime_versions` 中。Web 的 vLLM 后端在启动日志输出 `[Fourth vLLM]`，GSPO 在启动计划输出自己的 `runtime_versions`。三个位置分别记录各自进程实际使用的环境。

同一个合并目录供以下两个运行环境读取。GSPO 使用训练虚拟环境中启动 `train_gspo.py` 的 Python。

| 入口 | vLLM | Transformers | tokenizers | PyTorch |
| --- | --- | --- | --- | --- |
| Web（`Flex_web`） | `0.11.1+cu129` | `4.57.1` | `0.22.1` | `2.9.0+cu129` |
| GSPO（`flex-gspo-online`） | `0.19.1` | `5.6.2` | `0.22.2` | `2.10.0+cu129` |

~~~bash
bash SFT-Scripts/merge_lora.sh \
  /data/models/qwen3_omni_original_hf \
  /data/yb/Code/OmniCommit/output/fourth-speaker-full-1s/checkpoint-1000 \
  /data/yb/Code/OmniCommit/models/fourth-speaker-full-merged \
  --special-tokens /data/yb/Code/OmniCommit/datasets/fourth_1s_v1/token.txt \
  --gpu-ids 0

python -m pip install -r requirements-web.txt
~~~

### 一条命令启动会议网页

在 `Flex_web` 容器中编辑 [web_config.sh](web_config.sh)。默认使用 GPU 6、checkpoint 2721、1 秒音频步长和 HTTPS 端口 18895。`ASR_MODEL` 指向合并好的 HF 目录。默认 `SILERO_VAD_MODEL=''`，网页和三遍重试的文件评测都将每个音频块送入 Omni。要启用解码前的 Silero 静音过滤，可填入容器中 ONNX 文件的绝对路径。首次启用需要 CPU ONNX Runtime，可通过 `python3 -m pip install 'onnxruntime>=1.20,<2'` 安装。

服务自动识别两种流式 ONNX 接口：旧版的 `input,sr,h,c → output,hn,cn`，以及新版的 `input,sr,state → output,stateN`。启动时用本地权重连续试算两帧，确认状态能传到下一帧后，打印 `[Silero VAD] ready: layout=h/c` 或 `layout=state`，随后加载 Omni。如果已有其中一种兼容权重，直接使用现有文件。[旧版官方流式实现](https://github.com/snakers4/silero-vad/blob/v4.0/utils_vad.py) · [官方 v6.2.3 权重](https://github.com/snakers4/silero-vad/blob/v6.2.3/src/silero_vad/data/silero_vad.onnx)

~~~bash
cd /data/yb/Code/OmniCommit
bash Fourth/start_server.sh
~~~

打开 `https://10.185.1.71:18895`，状态栏分别显示「静音过滤」和「连续 WAIT 恢复」。在 `Fourth/web_config.sh` 顶部设置恢复开关和轮数。

~~~bash
RECOVERY_ENABLED=true
RECOVERY_WAIT_TURNS=5
~~~

模型连续 5 轮主动返回 `WAIT` 时，第 5 轮再把最近 5 轮音频拼成一段，让模型自行决定出字或等待。如果仍然等待，下一个音频轮只做一次滑窗解码。静音门控跳过的音频轮与模型主动等待分别处理。可通过 `RECOVERY_WAIT_TURNS` 调整门槛和窗口轮数，或设 `RECOVERY_ENABLED=false` 关闭此功能，编辑后重启 Web 服务。

例如 1～5 秒合听仍是 WAIT，第 6 秒单独合听 2～6 秒，第 7 秒单独合听 3～7 秒。若第 7 秒返回「明早九点开会」，第 8 秒就从「合并音频 3～7 + 这句话」追加第 8 秒音频。网页逐轮记录显示每次窗口的起止轮；`/health` 的 `gap_recovery` 和 `silence_gate` 分别报告恢复开关和静音过滤状态。

#### 逐轮回听和下载

展开「逐轮日志」，每个音频轮都列出新增音频的时间范围和该轮提交的文字，包括返回 `WAIT` 的轮次。「本轮」播放该轮实际收到的声音，「前一轮 + 本轮」连续播放相邻两轮，「下载本轮 WAV」导出该轮的 16 kHz 单声道音频。文件、麦克风和电脑声音均可回听。选择文件的一段转录时，日志同时标出它在原文件中的位置。

例如上一轮听到「张」并等待，这一轮听到「伟」后提交「张伟」。点「本轮」只听到「伟」，点「前一轮 + 本轮」可以听到完整姓名。文字按模型实际提交的轮次显示。

音频暂存在当前页面，会议结束后仍可回听。刷新页面或开始下一场会议会释放上一场音频，需要留存的片段可提前下载。历史文字日志仍可在本浏览器查看。

#### 启用 Silero 后的静音和句尾处理

| 当前 1 秒的声音 | 网页服务的处理 |
| --- | --- |
| 从开始就安静，或已进入持续静音 | 本轮回 `WAIT`，时钟照常推进，跳过主模型和补识别。默认窗口只保留最近一个连续跳过的音频块，供下次开口时回听。 |
| 刚有过人声或不确定的声音，随后判为安静 | 让主模型正常解码一个安静块，给上一轮的尾字一次提交机会。会议仍在继续。 |
| 新块里出现人声，或者有短促起音让检测结果不确定 | 当轮送入完整原始块，沿用同一场会议和原有窗口。话筒、系统声音及文件输入都使用相同逻辑。 |
| 用户结束时最后一个音频块已被静音过滤 | 结束轮回 `WAIT` 并关闭会话。逐轮日志可以区分模型返回的 `WAIT` 和静音跳过。 |

Silero 在 CPU 上计算人声概率，16 kHz 下默认每帧 32 ms。旧版 h/c 图如果声明固定的 64 或 96 ms 帧，则使用其声明的长度。模型权重由网页进程加载一次，每场会议独立维护状态。默认静音上限为 `SILERO_QUIET_THRESHOLD=0.10`，降低它会让更多可疑音频进入 Omni。检测到人声只决定是否送入 ASR。房间内其他人在说话、背景视频有人声等情况仍可能触发转录。

### 已经合并的旧模型

如果启动在 `AutoTokenizer.from_pretrained` 报 `'list' object has no attribute 'keys'`，或 GSPO 报 `Protocol token is not registered special`，在仓库根目录执行一次以下命令。`MODEL` 指向已经合并的 HF 模型，运行时请让该目录处于无写入状态。

~~~bash
cd /data/yb/Code/OmniCommit
MODEL=/data/yb/Code/OmniCommit/output/fourth-merged-1s-v2/v0-20261121-063241/sft-checkpoint-2721
python3 ASR-GSPO/repair_tokenizer.py "$MODEL" --apply
~~~

工具先在临时目录整理特殊标记，再按 `omnicommit_tokens.json` 验证训练 ID、音频占位符、tokenizer/processor 和权重行覆盖。返回 `repaired` 或 `already_valid` 即可对同一目录运行原启动命令。省略 `--apply` 可只读诊断。此操作只发布通过校验的 tokenizer 文件，权重无须重新合并。

将配置中的 `10.185.1.71` 换成访问者实际使用的内网 IP 或域名。首次启动需要服务器安装 OpenSSL 1.1.1 或更高版本。将已配置证书目录（默认 `/data06/yb/Code/OmniCommit/certs`）中的 `root-ca.crt` 复制到访问网页的 Windows 电脑，在该文件所在目录执行 `certutil -user -addstore Root .\root-ca.crt`，重新打开浏览器。私钥留在服务器。此后使用同一个证书目录即可复用信任。

如果这台电脑已信任 FLEX，并且服务器访问地址在原证书内，可把配置中的 `--https-host` 和 `--cert-dir` 两项换成 `--ssl-certfile /实际FLEX证书目录/server.crt --ssl-keyfile /实际FLEX证书目录/server.key`。服务器可用 `curl --cacert /实际证书目录/root-ca.crt https://10.185.1.71:18895/health` 验证证书和服务状态。

网页中选择「电脑声音」并点击「开始转录」，在浏览器弹窗选中正在播放的标签页或系统支持的屏幕来源，勾选共享音频。声音来自访问网页的电脑，通过同一端口的 WSS 发送。网页也支持麦克风、音视频文件、文件起止时间和会议上下文窗口设置。[Chrome 共享音频说明](https://developer.chrome.com/docs/web-platform/screen-sharing-controls#the_systemaudio_option)

新协议在健康检查中显示 `action_protocol=speaker`。网页按换人标记分段显示，同一人后续提交继续接在已有正文后。标记表示发言人变化，无法判断这一位是否曾经发过言。通过 `--window-seconds`、`--discard-seconds` 配置滚动上下文。推荐和训练使用相同步长。

提供给其他程序的 HTTP 接口仍返回 `{"src":"本包新增正文"}`。服务命令、日志和调用方式见 [HTTP API](HTTP_API.md)。

## 5. 多语种测试集批量推理

全量覆盖入口为 `tools/transcribe_manifests.py`，只补缺失或空结果的入口为 `tools/transcribe_missing_manifests.py`。两者都使用 Fourth 网页的文件推理流程，清单评测会显式关闭连续 WAIT 恢复。模型、精度、GPU、协议、音频步长、窗口和 Silero 设置仍从网页配置读取。脚本在推理容器内直接加载模型，需要 FFmpeg，以及可读取的 WAV、合并模型和已启用的 Silero ONNX。对照网页时，请使用同一配置和窗口，确认网页的连续 WAIT 恢复已关闭，再播放完整文件。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python tools/transcribe_manifests.py
~~~

脚本顶部的 `ROOT` 默认为 `/data/yb/Code/OmniCommit/datasets/all_audios`，结果字段 `FIELD` 默认为 `OmniCommit_Fourth`。也可以用 `--root`、`--field` 指定。若网页已经占用配置中的 GPU，`--gpu-ids 0` 可让评测在另一张空闲卡上加载同一模型。网页的张量并行度仍然生效。可通过 `--web-config /path/to/web_config.sh` 选择另一份网页配置。

每个语种目录包含 `splited_audios/` 和一个 JSON 数组清单 `splited_manifest.json` 或 JSONL 清单 `splited_manifest.jsonl`。若两者都有，设置脚本顶部的 `MANIFEST_NAME`。脚本取记录中 `audio` 的文件名，从本语种的 `splited_audios/` 读取 WAV。

每条 WAV 单独建立流式会话，处理完整文件后发送结束轮。模型某轮返回 `WAIT` 时，本轮正文为空，脚本继续处理下一块。清单只保存已提交正文，同一说话人的连续输出直接拼接，换人时换行。动作和换人 token 仅保留在模型会话中。缺口位置和错误信息保存在诊断清单。

默认重新转录并覆盖选中的字段。每个进程只加载一次模型，默认 `--batch-size 1` 使用网页的单请求推理。出现解码缺口、读取或解码错误、整条无正文时，下一遍从文件开头建立新会话。优先保存完整的一遍。三遍均未完整时，保留最后一遍实际出过字的正文，诊断清单记作 `partial_transcript` 并注明 `retained_attempt`。三遍均无正文才写空字符串，其他录音继续处理。每累计 20 次结果写入及每遍结束时原子保存清单。`--resume` 只跳过已有非空正文的行。要比较旧版和新版，可使用独立结果字段。

~~~bash
python tools/transcribe_manifests.py --field OmniCommit_Fourth_web
~~~

**只补缺失或空结果**时，在同一目录运行下面的脚本。指定与上一次完全相同的字段名。假设清单有 100 条，其中 96 条已有转录，日志会显示「总计 100，已有结果跳过 96，待识别 4」。只有这 4 条进入推理和后续失败重试。目标字段缺失、`null`、空串、纯空白、空数组、空对象或仅含动作和换人标记，都视为没有正文。

~~~bash
python tools/transcribe_missing_manifests.py --field OmniCommit_Fourth_web
~~~

主脚本加 `--fill-missing` 或原参数 `--resume` 也会执行同样的补跑。要全部重算，使用主脚本的 `--overwrite` 或默认模式。两种入口共享 `--root`、`--web-config`、`--gpu-ids` 和 `--retry-list`，每条选中的 WAV 最多从头跑三遍。

每次运行会在 `ROOT` 下生成 `failed-<字段>-*.jsonl`。其中 `all_wait` 表示所有实际主解码均返回 WAIT 且最终无正文，`silence_gated` 表示整条都由静音门控跳过，`decode_gap` 表示出现缺口且无正文，`error` 记录异常位置。每遍进度显示已处理和成功的文件数。已有 TSV 补跑名单每行依次为语种、清单原行号（从 0 开始）和 WAV 文件名，以制表符分隔。

~~~bash
python tools/transcribe_manifests.py --retry-list /data/yb/Code/OmniCommit/datasets/retry.tsv
~~~

补跑清单中带有部分正文的记录时，使用上面的命令。`--resume` 会跳过这些已有非空字段的记录。

### 加快整套测试集的推理

两个入口都支持 `--batch-size` 和 `--languages`，默认一次处理一条 WAV，依次处理全部 12 个语种。脚本读入完整文件后立即逐块推理，无需等待播放器。60 秒录音按 1 秒步长会产生 60 个音频轮和 1 个结束轮，同一条录音的下一轮依赖上一轮输出。

每个语种结束时会打印完整成功录音的总时长、处理耗时和实时倍速。处理耗时包含重试和写盘，从模型就绪后开始计算。单请求模式另列完整成功录音的逐轮推理耗时。

**单卡合批**。使用 vLLM 时，`--batch-size 4` 允许同一引擎把最多四条不同录音当前准备好的轮次一起解码，每条录音保留自己的音频和历史。三遍的 WAV 并发上限依次为 `N`、`max(1, N // 2)`、`1`。吞吐提升取决于实际合批和 GPU 负载。GPU 合批输出可能与单请求有少量差异。单卡全量覆盖示例如下。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python tools/transcribe_manifests.py --gpu-ids 0 --batch-size 4 --field OmniCommit_Fourth
~~~

**多卡保留单请求路径**。如果模型可单卡运行，且网页配置的张量并行度为 1，可以给每张空闲卡分配不同语种的清单。下面两条命令并行补空，每个进程各自加载模型，写入各自语种的文件。需要全量覆盖时，将两个脚本名都改为 `transcribe_manifests.py`。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python tools/transcribe_missing_manifests.py --gpu-ids 0 --batch-size 1 --languages ar de en es fr it --field OmniCommit_Fourth &
pid0=$!
python tools/transcribe_missing_manifests.py --gpu-ids 1 --batch-size 1 --languages ja ko pt ru th zh --field OmniCommit_Fourth &
pid1=$!
wait "$pid0"
wait "$pid1"
~~~

### TSC 和 Byte 的双字段 JSONL

`tools/transcribe_tsc_byte.py` 按音频文件名匹配 JSONL 的 `vid`。每成功处理一条，就将两个字段一起原子写回原文件。以 `OmniCommit_Fourth` 为前缀时，`OmniCommit_Fourth_asr` 保存 Fourth 对音频的实际转录，移除三个协议标记。`OmniCommit_Fourth_trans` 逐字复制同一行的 `translation`，包括原有空格、换行和空字符串。模型只接收流式音频、协议提示和本条音频自己的推理历史。

在脚本顶部把 `DATASETS` 中的 TSC、Byte 音频目录和 JSONL 目录改为服务器实际路径，并检查 `MODEL`。运行第一条命令可预览匹配数，第二条命令处理两个数据集。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python tools/transcribe_tsc_byte.py --check-only
python tools/transcribe_tsc_byte.py
~~~

也可以直接指定一套数据的目录。

~~~bash
python tools/transcribe_tsc_byte.py \
  --audio-dir /实际路径/TSC音频目录 \
  --jsonl-dir /实际路径/TSC原始JSONL目录 \
  --prefix OmniCommit_Fourth
~~~

默认按文件名匹配，`vid` 可以带音频扩展名。音频分布在多级目录时加 `--recursive`。若 `vid` 含相对目录，同时加 `--vid-mode relative`。JSONL 目录取第一层的 `.jsonl` 文件。WAV 等格式直接读取，读取其他容器时按需调用系统 FFmpeg。

默认重新转录所有匹配音频，包括同前缀 ASR 为空串、已有正文或由 FLEX 填过占位值的记录。成功后两字段一起写回，`_asr` 取本次结果，`_trans` 取本行 `translation`。旧命令中的 `--overwrite` 仍然有效。显式加 `--resume` 时才保留已有字符串 ASR（含空串）并同步译文。单条音频解码失败会打印 `vid` 和路径，保留该行旧值，其他音频继续处理。
