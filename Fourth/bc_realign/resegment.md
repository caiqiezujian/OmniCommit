# 整条对话重新切分 B 和 C

**已完成切分推理**可在[合并四卡答案](resegment_share.md)后，从 Fourth 运行 `bash bc_realign/run_timestamp_day.sh --multilingual-global skip`。它执行下文第 3～5 步，第 6 步换成[严格筛选](screen_sft.md)。单语核对整段，多语省去整段参考推理，逐段识别并检查换语种边界。已有 27B 切分可复用。缺少边界检查的旧版声学断点不能混用，已有 `reference` 断点应沿用原模式续跑。

顺序为 **合并 B/C → 全量切分 → 声学对齐 → 写回时间戳 → 恢复混音并合入 A**。包括原先判为 `no_split` 的行。只有第 4 步读取 WAV。前 3 步只处理文字，生成的新切点不带毫秒数。

## 在服务器运行

使用已有 Qwen3.8-27B 的 vLLM 环境。准备和恢复只依赖 Python 标准库，默认各 32 个进程。

已有旧版推理断点时先按下节操作。只跑过 `prepare` 时可以沿用原工作目录，从第 2 步开始，推理时读取当前代码。第一次从头做请从第 0 步开始。

### 已有旧断点，先用 32 个 CPU 进程恢复

旧任务还在运行时，在该终端按一次 Ctrl+C，等任务退出后更新代码。保留整个旧目录，尤其是 `manifest.json`、`inference.json`、`inputs/`、`answers/`。新目录必须尚不存在，需要留出一份输入分片和答案的磁盘空间。

```bash
cd /data/yb/Code/OmniCommit
git switch main
git pull --ff-only origin main
cd Fourth

python3 -u bc_realign/resegment.py recover \
  datasets/1224/bc_resegment_work_v2 \
  datasets/1224/bc_resegment_work_v3 \
  --workers 32 --retries 1

cat datasets/1224/bc_resegment_work_v3/recovery.json
```

`recover` 只做一次。它校验旧推理配置、分片和结果摘要，复查已成功的切点，用最后一次保存的 `raw` 尝试恢复其余行。在新目录独立保存输入和结果，保留旧目录。没有读完的临时分片不视为完成。若恢复期间中断，确认新目录还未生成再重跑这一步。损坏的已完成分片会报错。

| `recovery.json` 字段 | 后续处理 |
| --- | --- |
| `kept` | 已成功的旧结果，跳过推理 |
| `recovered` | CPU 用旧回复通过校验，跳过推理 |
| `pending` | 旧回复无法直接恢复，自动安排新推理 |
| `unstarted` | 未完成分片中有有效输入的行，正常推理 |
| `source_errors` | 原始标注异常，保留行号，不送模 |
| `to_infer` | 等于 `pending + unstarted`，不含额外重试 |

**接着直接运行第 2 步，再运行第 3 步。** 不用重新合并、准备或加 `--retry-failed`。恢复时的 `--retries 1` 表示后续每行先推一次，校验失败最多额外重试一次。可以在第一次恢复时选 `--retries 2` 沿用原预算。已经切好的行不受该参数影响。

八卡已经在跑，需要再用一台四卡服务器分担时，见[跨机器分片与合并](resegment_share.md)。导出期间八卡继续运行。

### 0. 合并 B/C（已有 `merged.jsonl` 时跳过）

```bash
cd /data/yb/Code/OmniCommit
git switch main
git pull --ff-only origin main
cd Fourth
python3 -u bc_realign/partition.py \
  datasets/1224/timestamp_bc_clean datasets/1224/bc_partition_text_v2 --workers 32
```

输入目录应是 [恢复混音前路径](../Data-Scripts/restore_bc_audio.md) 的结果。使用完整 `merged.jsonl`。已经合并过且来源正确时只需要更新代码，跳过 `partition.py`。以下命令在 `Fourth` 下运行。

### 1. 准备原文（已恢复断点时跳过）

```bash
python3 -u bc_realign/resegment.py prepare \
  datasets/1224/bc_partition_text_v2/merged.jsonl \
  datasets/1224/bc_resegment_work_v3 \
  --workers 32
cat datasets/1224/bc_resegment_work_v3/prompt_preview.json
```

`prepare` 生成 `manifest.json`、`inputs/` 和一份实际请求预览。每片最多 1,024 条录音。保留同目录的 `index.jsonl`，可自动带上 B/C 分组行号及原始行号。单独的 `merged.jsonl` 也能用，此时用合并文件行号和 SHA-256 关联。旧分流结果不参与取舍。

如要先试跑，在准备命令末尾追加 `--limit 200`。试跑的工作目录和最终输出目录都要与全量分开，三步使用对应路径，试跑报告含 `partial: true`。

### 2. 离线推理

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u bc_realign/resegment.py infer \
  datasets/1224/bc_resegment_work_v3 \
  --gpus 0,1,2,3,4,5,6,7 --tp 2 \
  --batch-size 256 --queue-size 1024
```

八卡分四组，每组两卡，组间动态领取分片。四卡改成 `--gpus 0,1,2,3 --tp 2`。从断点读取原模型路径、上下文长度和重试预算。新任务默认模型为 `/data/yb/models/Qwen3.8-27B`，可传 `--model` 指定本地目录。小样本只启动有任务的组。

`--queue-size 1024` 每组一次最多排入 1,024 行，优先处理预计较长的文本。`--batch-size 256` 限制每组同时运行的序列数，显存紧张可降到 128。每次恢复输出顺序后再写断点。沿用 BF16、关闭思考、前缀缓存和分块预填充，默认显存比例 0.90、上下文 8192 token。生成长度按原文估算。脚本使用当前模型的 tokenizer 计算容量，空间不足时先减少示例，依次尝试精简版、每语种一例、仅规则。所有版本保留完整原文和术语。仍装不下的录音登记失败，禁止截断后当成成功。

- 首次贪心生成，先用 CPU 检查分组，再决定是否需要调用模型重试。每轮结束按分片原子写入，成功行立即保存，未通过的行携带错误原因和待重试轮次。每组卡集中处理最多 32 个分片的零散请求，结束前处理剩余重试。全新任务默认最多额外重试两次，恢复任务沿用恢复时设定的次数。
- 日志中“待重试”表示已经保存的排队行，“最终复核”表示耗尽预算或无法送模的行。看“本次启动全卡累计通过”和“行/s”判断有效吞吐，已复用的行另见 `recovery.json`。任务编号反映领取顺序，部分任务包含多个分片。
- 中断后只重跑相同的 `infer` 命令。已完成的成功行不会再送模，上次中断时尚未写入的那一批会重新执行。只有主动重试已经耗尽预算的行时才加 `--retry-failed`。模型加载或引擎故障会停止任务。
- 可以跨机器。准备后把整个工作目录复制到推理机，在同一版代码下跑第二步，结束后把 `inference.json` 和 `answers/` 复制回原工作目录。推理机不需要原始音频、原始 JSONL 或索引。用恢复流程时复制整个新工作目录，保留其中更新后的 `manifest.json`。断点绑定输入、模型文件信息、TP 和生成设置等，换模型或改 Prompt 请用新工作目录。

### 3. 按原序恢复

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u bc_realign/resegment.py finish \
  datasets/1224/bc_partition_text_v2/merged.jsonl \
  datasets/1224/bc_resegment_work_v3 \
  datasets/1224/bc_resegmented_v3 \
  --workers 32
cat datasets/1224/bc_resegmented_v3/summary.json
head -n 3 datasets/1224/bc_resegmented_v3/failed.jsonl
```

每行核对准备时的原始字节摘要，文件不能换序、重新序列化或修改换行。缺片或校验失败会停止发布。重新汇总时指定新的输出目录，保留上次结果。

| 文件 | 用途 |
| --- | --- |
| `segmented.jsonl` | 与输入逐行对应。成功行含 `ok=true` 和完整映射。失败行留在原位置，带 `ok=false`、阶段、原因、行号和摘要。后续打时间戳只取成功行。 |
| `failed.jsonl` | 同步汇集失败行。按 `stage=source` 查原始标注冲突或归属不明，按 `stage=model` 查模型异常、改字、切分问题或上下文不足。 |
| `summary.json` | 检查 `rows = ok + failed`，看各语种块数、切换次数、尝试次数。软提示如 `inner_pause` 和 `long_text` 按片段统计，可在成功片段 `flags` 中抽查。 |

### 4. 直接给新短语打时间戳

使用已装好 `bc_realign/requirements-align.txt` 的声学环境。这里仅示例本地模型路径。安装和额外语种说明见 [环境准备](README.md#1-准备)。

```bash
cd /data/yb/Code/OmniCommit/Fourth
/data/yb/vens/bc_align/bin/python -u bc_realign/run.py align \
  datasets/1224/timestamp_bc_clean \
  datasets/1224/bc_align_work_v4 \
  --segmented datasets/1224/bc_resegmented_v3/segmented.jsonl \
  --asr-model /data/yb/models/Qwen3-ASR-1.7B \
  --align-model /data/yb/models/Qwen3-ForcedAligner-0.6B \
  --gpus 0,1,2,3,4,5,6,7 --shards 256 --workers 32 \
  --asr-batch-size 64 --align-batch-size 128 --audio-budget-seconds 1920 \
  --batch-buffer 2 --prefetch-workers 4 --multilingual-global skip
```

- **必须传 `--segmented` 才会用新切点。** 保留与它同目录的 `summary.json`。目录里的旧 `run.py segment` 不再执行。不要把上一步导出的 `failed.jsonl` 另行拼回。
- 首次执行用 32 个 CPU 进程逐行核对干净 B/C、路径映射、行号、原文摘要、切点和说话人归属，生成工作目录里的 `phrases/`。路径、摘要或内容错位时在模型启动前停止。切分阶段已经标记失败的记录保持原位，写入复核，不送给声学模型。
- 每张卡独立跑 Qwen3-ASR 和 ForcedAligner。上一轮的时间只给出搜索范围，不会作为新时间写回。相邻同语种、同人短语可以一起对齐，按 27B 的切点收回对应字词的起止时间。换人、换语种分开检查。4 卡时两次 GPU 命令都用 `--gpus 0,1,2,3`。
- 已有阿语、泰语等本地 CTC 模型时，在该命令末尾加 `--ctc-model /data/yb/models/ctc`，并换成真实目录。没有相应权重的录音进入复核。更换声学模型或切分结果要换工作目录。中断后原命令续跑。
- 上一步若使用 `prepare --limit 200`，这一步会自动沿用该试跑范围。也可以在完整切分后用 `align --limit 100` 各取 B/C 前 100 条。两类试跑均可执行下一步汇总，不能发布。

#### 已有 mms-300m-1130-forced-aligner

用下面这条对齐命令替代上面的第 4 步，前 3 步可以直接复用。示例中的 `bc_align_work_v4` 需要是新目录或同配置断点。批量和预读可按[八卡吞吐与显存](screen_sft.md#八卡吞吐与显存)单独调整。原来只安装过 Qwen 的环境先补装一次 uroman。

```bash
/data/yb/vens/bc_align/bin/python -m pip install uroman==1.3.1.1

/data/yb/vens/bc_align/bin/python -u bc_realign/run.py align \
  datasets/1224/timestamp_bc_clean \
  datasets/1224/bc_align_work_v4 \
  --segmented datasets/1224/bc_resegmented_v3/segmented.jsonl \
  --asr-model /data/yb/models/Qwen3-ASR-1.7B \
  --align-model /data/yb/models/Qwen3-ForcedAligner-0.6B \
  --ctc-model /data/yb/models/mms-300m-1130-forced-aligner \
  --gpus 0,1,2,3,4,5,6,7 --shards 256 --workers 32 \
  --asr-batch-size 64 --align-batch-size 128 --audio-budget-seconds 1920 \
  --batch-buffer 2 --prefetch-workers 4 --multilingual-global skip
```

使用 [Hugging Face 版模型](https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner/tree/main) 的目录，需包含 `config.json`、`preprocessor_config.json`、`vocab.json` 和 `model.safetensors`。模型卡标注 CC BY-NC 4.0，请先核对使用授权。启动时出现 `[CTC] 使用 MMS-300M` 表示通过配置检查。每个声学进程首次遇到相应语种时才加载权重。

例如中文接泰语，中文段仍走 Qwen。泰语段用 uroman 临时转写为拉丁字母，按[共享词表](https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner/blob/main/vocab.json)对齐，按原文位置还原 27B 短语。输出保留泰文和声调符号。阿语同理。遇到没有读法的数字、无法转写的词或声学证据不足时，整条录音进入复核。检查 `review/alignment_failed.jsonl` 和 `pending.jsonl`，不要直接回填旧时间。

### 5. 写回新时间戳，检查失败原因

```bash
python3 -u bc_realign/run.py finish \
  datasets/1224/bc_align_work_v4 \
  datasets/1224/bc_realigned_v4 --workers 32
cat datasets/1224/bc_realigned_v4/report.md
```

`summary.json` 的 `segment.mode` 应为 `precut`。成功行按照新短语重建 `timestamps`、`spans` 和对应标注，每片的起点取首字词起点，终点取末字词终点。`word_timestamps.jsonl` 中的 `merged_line` 可直接查回合并清单。对齐后依然超过 3000 ms 的片段、错字、切分失败或对齐不可靠等问题列在 `review/`。B/C 分组文件仍含待复核行，不直接训练。

### 6. 换回训练音频路径，按原序合入 A

```bash
python3 -u bc_realign/run.py publish \
  datasets/1224/timestamp_abc datasets/1224/timestamp_bc_clean \
  datasets/1224/bc_realigned_v4 datasets/1224/bc_final_v4 --workers 32
cat datasets/1224/bc_final_v4/summary.json
```

手动执行普通发布时，用 **`datasets/1224/bc_final_v4/timestamped.jsonl`** 继续 1 秒重铸。A 类保持原样，B/C 只取通过的行，原先加过背景音的录音恢复混音路径。未通过的原始 B/C 单独写入同目录的 `pending.jsonl`。核对 `timestamped_rows + pending_rows` 等于原 A+B+C 总行数。一键脚本改用严格筛选，主集位于 `datasets/1224/bc_screened_v4/timestamped.jsonl`。

### 怎样判断切得是否合适

`summary.json` 中的 `counts.prompt_full`、`prompt_short`、`prompt_minimal`、`prompt_bare` 分别统计成功录音最后一次推理采用的提示版本，未出现的计数为零。按语言看 `phrase_lengths` 的片段总数、`p50`、`p90` 和 `histogram`。分位数按片段计算，包含短应答和强制换人的短片。中文统计汉字，日语统计汉字和假名，泰语统计基础字符，其余统计含字母或数字的空格分隔单位。纯数字片段在中文中可能记作 0。统计只反映文字长度，不代表时长。

## 27B 如何选择切点

找到能尽早提交的自然短语，给后续对齐留下可用的切点。模型只输出切分，后续重铸决定每秒发什么。比如同一人说「然后它有分｜一个大份｜跟小份，」，三个片段结束于 6.08、6.56、7.20 秒。第 7 秒会合并前两片，第 8 秒发最后一片。如果把整句只标到 7.20 秒，第 7 秒就会多等一轮。这里的竖线仅用来演示。

| 语种 | 参考粒度 | 允许偏离的情况 |
| --- | --- | --- |
| 中文 | 通常 3～6 字 | 紧密搭配可以 7～8 字，短应答可以更短 |
| 英、法、西 | 通常 2～4 词 | 短词连读、代词和动词组合可稍长 |
| 俄、德、意、葡、阿 | 通常 2～3 词 | 长词可以单独成片，介词短语或完整数量可稍长 |
| 韩语、日语 | 韩语常用 1～2 个空格单位，日语常用 1～2 个文节 | 词尾、助词和补助动词保持依附 |
| 泰语 | 自然短语 | 按语法和音节切分，不用空格或固定字数判断 |

这些是初始偏好。姓名、术语、日期、数值和单位优先保持完整。重标后要检查实际时长、长时间连续等待和孤立虚词。不可据此把文字均摊到每秒。

[示例库](resegment_examples.py) 含 12 种语言，每种 10 条专属示例，另有 25 组混合对话。只带本条录音涉及的规则。完整提示中单语和双语每种各 10 条，三语每种各 8 条，更多语言均分约 24 条。原文只有一个块时，最后用同一人连说多句演示单个内层数组。多个块时再选一组匹配的对话，没覆盖的组合用相应语言的三个问答话轮演示。长输入优先保证原文和回答空间。

## 一个录音怎样重切

原来四个片段为 `<zh><spk1>你明天`、`<zh><spk1>几点到？`、`<zh><spk2>等我查一下。`、`<ko><spk2>아홉 시요.`。程序将前两段接回，同语种换人、同人换语种各强制断开一次。Qwen 收到整条对话，实际正文类似下面的 JSON。

```json
{"blocks":["你明天几点到？","等我查一下。","아홉 시요."],"terms":[]}
```

推荐的回答格式如下。每项对应一个原文块。

```json
[["你明天","几点到？"],["等我查一下。"],["아홉 시요."]]
```

例如单个韩语块 `내일이요? 네, 맞아요.` 被模型按句分成 `[["내일이요?"],["네, 맞아요."]]`，可以把两个短语放回原来的一个块。仅接受完整短语按原顺序准确覆盖原文的结果。换人和换语种的边界必须恰好落在短语之间。跨界、改字、漏字、无效标点或过长短语仍需重试。

每个块的非空白文字逐字核对，片内空格也必须一致。即使模型漏掉短语交界处的空白，输出也始终从原文切片。强制边界来自原标注，不靠文字相似度或语言猜测。原标注有冲突时留待复核。完整例子和语种策略见 [示例库](resegment_examples.py) 与 [Prompt](resegment_prompt.py)。

## 后续对齐如何取回标签

- `merged_line` 从 1 开始，`source_sha256` 对原始整行字节计算。保留 `merged.jsonl`。带索引时还有 `grade`、`grade_line`、`line`、`original_line`。相同音频路径的多次出现独立处理。
- `audio` 指向本次重标的音频。原有 `_bc_audio` 整体保留，包括之后换回混音用的 `background_audio`。
- `text` 是去掉归属标签后的整段原文。所有 `start` 和 `end` 均为其 Python 字符下标，从 0 开始，左闭右开。每片恒有 `text[start:end] == segment["text"]`。
- `blocks` 存原语种和说话人及范围，`change` 列出触发边界的字段。每个 `segments` 元素都给出 `block` 的零基下标、`language`、`speaker`、`start`、`end` 和原文 `text`。
- `source_units` 保留旧父段数组位置 `position`、已有的 `index`、子段 `spans` 和整段读音 `alignment_text`。用字符区间交集查询跨旧段的新片。旧时间可回源参考，不能按字数分配。读音串不能按显示文字下标硬切。
- `run.py align --segmented` 使用以上映射。新短语与原读音区间完全一致时才沿用该读音。
