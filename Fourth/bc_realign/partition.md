# B/C 合并和语义切分预筛

在 `Fourth` 目录运行。默认用 32 个 CPU 进程，只读 JSONL 和配套索引。不读 WAV，不加载模型，不改正文、时间戳或音频路径。

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u bc_realign/partition.py \
  datasets/1224/timestamp_bc_clean \
  datasets/1224/bc_partition \
  --workers 32
cat datasets/1224/bc_partition/summary.json
```

推荐用 `restore_bc_audio.py prepare` 生成的目录。脚本按 `audio_map.jsonl` 恢复 B、C 在全量清单里的相对顺序，核对映射摘要、行号、分组计数和音频地址。已经换成 shorten 的音频继续使用 shorten，保留 `_bc_audio` 方便以后换回混音路径。

也可传原始 `timestamp_abc` 目录，按 `index.tsv` 跳过 A，音频路径保持原样。若只有独立的 `B.jsonl` 和 `C.jsonl`，按 B 在前、C 在后合并。不要拆走已有的配套索引。每个输入行保留一次，同路径的不同标注也分别保留。

## 分流规则

逐条录音按时间戳展开。有非空 `spans` 时看子段，否则看父段。一个父段 4 秒，若拆成两个各 2 秒的单句子段，就不因父段长而重切。相邻两段的停顿不计入任何一段的长度。

| 单个最细片段 | 处理 |
| --- | --- |
| ≤ 2 秒，没有明显内部句界 | 保留 |
| > 2 秒且 ≤ 3 秒 | 列为候选，标记 `check_2_3s`，之后再判断是否切开 |
| > 3 秒 | 优先检查，标记 `long_unit` |
| 同一片段内有明显的多句，如「到了吗？到了。」 | 不论长短，标记 `multi_sentence` |
| 已对齐的同一片段内部有超过 2 秒的词间停顿 | 额外标记 `long_pause` |

按录音分流，按片段列目标。换人或换语种本身不触发切分。例如「那我们要吃喽。」原标注为 10.16～15.52 秒，预筛按 5.36 秒列为候选。仅凭标注无法确认是不是说了 5.36 秒，也可能包含静音。若后面发现实际词时长只有 1.5 秒，这句就可以保留。

## 输出目录

| 文件 | 内容 |
| --- | --- |
| `merged.jsonl` | B、C 原记录的合并清单 |
| `need_split.jsonl` | 至少一个候选片段的录音，以及无法安全判断的待复核记录 |
| `no_split.jsonl` | 没有命中规则的录音，仍可重标时间戳 |
| `index.jsonl` | 与 merged 逐行对应，含原分组、分组行号、目标文件及行号、`targets` 和 `review_only` |
| `review.jsonl` | 仅复核记录的索引副本，列出原因，不重复写入录音正文 |
| `summary.json` | 分组行数、候选录音和片段数、复核数、按原因和语种统计 |

所有行号和 `targets[].unit` 从 1 开始。unit 是每条录音展开最细标注后的顺序编号。一次命中多个片段时，该录音只进一个文件一次。后续需要切分时，按 `index.jsonl` 中的 `bucket_line` 关联相应文件，只处理非空的 `targets`。**跳过 `review_only=true`**，这些行可能时间戳失效、正文不同步或对齐失败，先单独核查。

核对 `rows = need_split + no_split` 和 `need_split = candidate_rows + review_only`。其中 `priority_rows` 和 `check_only_rows` 合计等于 `candidate_rows`。一个片段可以同时命中多个原因。

输出目录必须是新路径。程序在同一文件系统暂存，全部核对成功后再发布。预留约两份 B、C 清单加索引的空间。

## 可选，已有完整 align 结果时重新判断

只有已有匹配的全量 `bc_work/plan.json` 和 `bc_work/align/` 时才需要这条命令。它使用每个片段首词开始至末词结束的时间，保留原始 JSONL，不启动推理。试跑、分片缺失或源行校验不一致时停止。

```bash
python3 -u bc_realign/partition.py \
  datasets/1224/timestamp_bc_clean \
  datasets/1224/bc_partition_aligned \
  --aligned-work datasets/1224/bc_work \
  --workers 32
```

本次分流独立于旧的 `run.py segment`，旧命令不会自动读取新索引。做完分流先查看统计即可。
