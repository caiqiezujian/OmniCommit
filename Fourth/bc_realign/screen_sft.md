# 在 1 秒重铸前筛选本轮时间戳

## 八卡全流程

在八卡主机[汇总两机答案](resegment_share.md)后运行。只用到已有切分和声学环境，不再加载 27B。若需创建独立声学环境，按 [README](README.md) 的第 1 节安装。模型目录见下方，使用本地权重。

```bash
cd /data/yb/Code/OmniCommit/Fourth
bash bc_realign/run_timestamp_day.sh \
  --asr-model /data/yb/models/Qwen3-ASR-1.7B \
  --align-model /data/yb/models/Qwen3-ForcedAligner-0.6B \
  --ctc-model /data/yb/models/mms-300m-1130-forced-aligner \
  --gpus 0,1,2,3,4,5,6,7 --workers 32 --shards 256 \
  --asr-batch-size 64 --align-batch-size 128 --audio-budget-seconds 1920 \
  --batch-buffer 2 --prefetch-workers 4 --multilingual-global skip
cat datasets/1224/bc_realigned_v4/report.md
cat datasets/1224/bc_screened_v4/summary.json
```

新任务若沿用上述路径，直接运行 `bash bc_realign/run_timestamp_day.sh --multilingual-global skip` 即可。该选项省去多语录音的整段参考识别，仍核验每个语种区间及切换边界。省略该选项时保留原来的 `reference` 模式。**已有断点必须沿用开始时的模式**，跨模式请另指定 `--align-work`、`--realigned` 和 `--screened` 新目录，可复用已恢复的切点。

脚本优先用 `/data/yb/vens/bc_align/bin/python`，找不到时用当前环境的 python3。可将 `--python /path/to/python` 放在首位。默认从 `datasets/1224` 读写，实际执行的每步都会打印完整命令。

| 步骤 | 输入 | 结果 |
|---|---|---|
| 1. 切分汇总 | `bc_partition_text_v2/merged.jsonl` 和 `bc_resegment_work_v3`，缺少 v3 清单时选 v2 | `bc_resegmented_v3/segmented.jsonl`，保留失败位置 |
| 2. 声学重标 | 新切点和 `timestamp_bc_clean`，读混音前的 WAV | `bc_align_work_v4/align` 中的断点 |
| 3. 逐行核验 | 声学断点、原文、切点和路径映射 | `bc_realigned_v4` 中的重标、字词证据及复核原因 |
| 4. 严格筛选 | `timestamp_abc`、干净音频映射和重标结果 | `bc_screened_v4` 中恢复混音路径后的分流清单 |

若 v2 和 v3 都存在，明确传 `--resegment-work datasets/1224/bc_resegment_work_v2` 或实际使用的 v3 目录。旧版 27B 切分可以复用，缺少切换核验的旧版声学对齐请使用新的声学工作目录。中断后原命令重跑，完整分片跳过，未完成分片从最后一个完整行后续跑。同一断点可调整卡数、批量、音频预算和预读，不可混用其他输入、分片规划或识别策略。

## 八卡吞吐与显存

每卡一个进程，B、C 最多各 256 片，空闲进程动态领取下一片。按长度组批时同时限制条数与音频时长。

| 参数 | 每卡默认值 | 作用 |
|---|---:|---|
| `--asr-batch-size` | 64 | 一次 ASR 推理最多 64 条音频 |
| `--align-batch-size` | 128 | 一次 Qwen 强制对齐最多 128 段 |
| `--audio-budget-seconds` | 1920 | 两种推理分别用同一限额，按批内最长音频秒数乘以批内条数计算 |
| `--batch-buffer` | 2 | 每轮准备 `max(ASR 上限 × 缓冲倍数, 对齐上限)` 条源录音，默认 128 条 |
| `--prefetch-workers` | 4 | 每卡 4 个读音频线程，提前准备下一轮，设 0 关闭预读 |

例如最长录音为 60 秒时，1920 秒预算最多容纳 32 条。若对齐窗口都在 10 秒以内，128 段最多占用 1280 秒。单条超过预算时单独处理，不截断音频。预算用于控制补齐后的输入规模，无法保证给定显存一定够用。旧命令 `--batch-size 16` 将两项上限都设为 16，追加 `--align-batch-size 32` 可单独把对齐上限调到 32。

一键脚本也接受 `ASR_BATCH_SIZE`、`ALIGN_BATCH_SIZE`、`AUDIO_BUDGET_SECONDS`、`BATCH_BUFFER`、`PREFETCH_WORKERS` 和旧的 `BATCH_SIZE` 环境变量。同名命令行选项优先。只要单独指定某项上限，该项就优先于共用上限。

模型推理遇到 CUDA 显存不足时，仅将失败批次对半拆开重试。进程按最长音频向上分到 1、2、4、8、16、32、64 秒等时长档。比如 GPU 3 的 ASR 在最长 25 秒的批次上显存不足，之后只降低该卡 ASR 在 32 秒档的批量上限。单条显存不足时，清理显存缓存后再试一次，仍失败的必要核验保留原行并记入 `review/oom.jsonl`，其他条目继续。多语整段参考识别失败只记入 `global_asr_issue`，不单独拦截该行。若频繁触发，可从原断点降低条数或秒数预算。模型加载失败或其他系统异常会报错停止，请修复后续跑。

日志中的 `[性能 GPU ...]` 分开统计 ASR、Aligner 和 CTC 的批量均值、最大批量、处理音频秒数和耗时。各项统计覆盖上次打印以来的调用，耗时含失败尝试。显存为该进程启动以来的 PyTorch 分配峰值。全卡源音频秒/秒按本次完成的原录音时长计算，避免把多个局部窗口和重试重复计入。行速按本次新增行计算，包含异常行，不计复用行。预计时间只覆盖声学阶段。若希望 20 小时内处理 215 万条，需持续达到约 30 行/秒，另留时间给 CPU 汇总和筛选。

## 切换核验

- 单语录音先核对整段。即使说话人不同，只要是同一语种仍要求整段通过。多区间还要逐段识别。
- 多语录音的 `global_role=reference` 仅记录整段识别、相似度和未达标原因。整段翻译、漏字、单条识别失败都不影响局部判定。若只需要局部证据，首次运行可用 `--multilingual-global skip` 节省这次推理。两种策略都保留逐段、边界和间隙检查。模型或设备运行异常仍会停止并保留断点。
- 同一语种、同一说话人的连续短语可联合对齐，沿用原来的语言和说话人归属。旧时间仅用于搜索。Qwen 对齐其支持的语种，阿语、泰语等走本地 CTC。再让 ASR 独立识别每个区间。对换语种处，额外比对前段末尾和后段开头各最多 4 个标准化字母或数字。贴窗、重叠、漏字等情况只把可疑窗口从两侧各 640 ms 扩到各 1600 ms 重试一次。
- 每段局部识别左右各带 80 ms。若两个区间之间还有未覆盖的音频，按 20 ms 帧检查持续活动，参考两侧音量、背景和旧边界收缩量。只对可疑间隙补识别。超长间隙分成最多 10 秒的重叠窗口。出现额外正文或持续强活动、识别失败，均整条转复核，不把推测的文字写进标签。弱人声可能被背景覆盖，能量不能证明是否有人说话。
- `bc_realigned_v4/word_timestamps.jsonl` 保存逐段识别、`first_attempt` 和已检查的 `switches`。局部未通过的行直接隔离。`review/switch_edge.jsonl` 查首尾，`review/switch_error.jsonl` 查重叠或贴窗，`review/switch_gap.jsonl` 查间隙，`review/switch_probe_failed.jsonl` 查补识别失败。严重漏字和语种不符也可见于 `text_mismatch`、`language_mismatch`。汇总文件 `summary.json` 的 `switch_stats` 记录声学阶段的数量。

## 单独运行最后一步

已手动完成 [B/C 切分与重标](resegment.md) 第 1～5 步时，以下命令替代第 6 步。包含路径恢复和按原行序合并。已经做过普通 `publish` 也可以跑，输入依然是本版 `finish` 的目录。只选择一种发布方式。

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u bc_realign/screen_sft.py \
  datasets/1224/timestamp_abc datasets/1224/timestamp_bc_clean \
  datasets/1224/bc_realigned_v4 datasets/1224/bc_screened_v4 \
  --workers 32
cat datasets/1224/bc_screened_v4/report.md
head -n 3 datasets/1224/bc_screened_v4/review_reasons.jsonl
```

最后一个路径必须是新目录。程序只用 CPU，读取现成的清单和识别记录，不访问 WAV，不加载模型。它不改变正在进行的切分或对齐任务，也不改写已有输出。临时空间需要容纳一份换回音频路径的 B/C 和最终各份清单。核对完成后才生成正式目录。

## 先看保留了哪些数据

| 文件 | 内容 |
|---|---|
| `timestamped.jsonl` | 默认只放原重标通过、正文核对一致、通过本轮时间检查的 B/C，已换回训练用音频路径。 |
| `structural_only.jsonl` | A 中结构检查通过的录音。没有本轮独立识别结果，默认另存。 |
| `review.jsonl` | 本轮新增复核，保持原文和标注。 |
| `pending.jsonl` | 之前在切分、对齐或重标时未通过的录音。 |
| `review_reasons.jsonl` | 与 `review.jsonl` 逐行对应。含原 ABC 行号、组内行号、路径和原因，文本差异展示标准化后的局部片段。 |
| `summary.json`、`report.md` | 各组数量、各语种保留情况及原因统计。 |

前四个清单互斥，行数之和等于 A+B+C 原始总行数。原来的 `publish` 命令照旧可用。想把结构合格的 A 和严格筛选的 B/C 按原顺序合在一起，可以在上面的筛选命令中加 `--include-a`，选择新目录。此时 `structural_only.jsonl` 为空，`summary.json` 的 `published.A` 记录这部分数量。

## 各项检查的含义

- B/C 使用 `word_timestamps.jsonl`，逐行核对录音、字词拼回的原文、时间、语种、说话人。文件错配会中止。按语种和说话人分成多段的录音还要核对每个区间保存的局部识别，整段高相似度不能抵消局部漏字。
- 比对时做 Unicode NFKC、大小写折叠和常规标点处理，保留数字间的小数点等符号。相邻独立识别区间之间允许多一个空格。词内拼写、数字读法、空格和标注有分歧时会进入复核。例如 `9点` 和 `九点` 也可能被挑出。识别结果不会覆盖原文，分歧不代表原标注必然有错。
- A、B、C 都按最细的 `spans` 检查。没有子标注时看父段。默认超过 2000 ms 的单个区间先单列，`--max-span-ms` 可调。这个值是本轮筛选参数，不代表 2 秒以上就一定有错。也会检查时间重叠、多句塞进同一标注和归属不清的区间。
- 例如第一个已对齐字词在 900 ms 结束，同一短语到 2500 ms 才结束。短语横跨第 1 和第 3 轮，记为 `held_word`。只算有字词依据的时间，不按录音开头的空白推算等待，不按字数均分时间。该标记提示可能压字，不能证明当时已经可以独立提交。
- 判断术语是否跨轮、虚词是否独占一轮时先考虑换语种延后一轮，再使用[主集短片段规则](../Data-Scripts/full_sft.md#主集的短片段等待)。例如「把」600～900 ms，后接「会议记录」960～1490 ms，预计同轮交付，不会因孤立的「把」送复核。如果下一段从 1000 ms 才开始，第一轮尚未听到接续，仍会按原规则检查孤立词。后续若裁掉音频、编辑标点或改动分块，仍以最终训练标签为准。

先看各语言保留量和 `review_reasons.jsonl`。多语录音会在每个涉及的语种里各计一次。严格筛选可能偏向易识别的录音。已有识别和原标签也可能犯同一种错，尤其是恢复到混音路径后，混音本身的可听性尚未核验。

## 继续构建

用 `bc_screened_v4/timestamped.jsonl` 作为原有主集输入。它仍是时间戳清单。旧筛选结果可以直接重铸。如果筛选汇总没有 `short_wait` 且希望重新判断被旧规则挑出的孤立词等样本，只需用现有 `bc_realigned_v4` 再跑一次上方 CPU 筛选，指定新目录并同步替换下面的输入路径。无需重跑语义切分和声学模型。

单独构建主集的 1 秒版本可以运行下面的命令。若原流程还要处理标点、单人 TTS、实体提示或静音，则在原构建流程中仅替换主集输入，不要再拼入相同录音。

```bash
python3 -u Data-Scripts/recast_1s.py \
  datasets/1224/bc_screened_v4/timestamped.jsonl \
  --output-dir datasets/1224/bc_screened_1s_v4 --focused-prompt --workers 32
cat datasets/1224/bc_screened_1s_v4/summary.json
```

这一步才访问实际音频，生成 `train.1000ms.jsonl` 和配套的 `turns.jsonl`。若有相对音频路径，用 `--audio-root` 指定原音频根目录。不要沿用旧训练集的缓存。
