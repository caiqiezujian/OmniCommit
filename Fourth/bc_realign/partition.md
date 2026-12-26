# B/C 合并和语义切分预筛

在 `Fourth` 目录运行。默认用 32 个 CPU 进程，只读 JSONL 和配套索引。不读 WAV，不加载模型，不改正文、时间戳或音频路径。

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u bc_realign/partition.py \
  datasets/1224/timestamp_bc_clean \
  datasets/1224/bc_partition_text_v2 \
  --workers 32
cat datasets/1224/bc_partition_text_v2/summary.json
```

推荐用 `restore_bc_audio.py prepare` 生成的目录。脚本按 `audio_map.jsonl` 恢复 B、C 在全量清单里的相对顺序，核对映射摘要、行号、分组计数和音频地址。已经换成 shorten 的音频继续使用 shorten，保留 `_bc_audio` 方便以后换回混音路径。

也可传原始 `timestamp_abc` 目录，按 `index.tsv` 跳过 A，音频路径保持原样。若只有独立的 `B.jsonl` 和 `C.jsonl`，按 B 在前、C 在后合并。不要拆走已有的配套索引。每个输入行保留一次，同路径的不同标注也分别保留。

## 按正文筛选

这一步只选需要重新组织的文本。**音频时长和相邻片段的时间差都不触发重切**。有非空 `spans` 就看最细的子段，否则看父段。只在连续的同一语种、同一说话人内部检查碎片和断词。如果标注时间损坏，程序会单独验证正文和归属。仍能确认正文时按正常规则分流，在索引中记录 `timing_issue`，不推算时间。

中文希望以 4～6 字的自然短语为主。7～8 字的完整搭配可以保留。筛选脚本只提供候选位置，不强制把长句按固定字数断开。

| 规则 | 进入候选的条件 |
|---|---|
| `long_text` | 中文超过 8 个汉字，日语超过 10 个汉字或假名，韩语超过 9 个音节块或汉字。英语、俄语、阿拉伯语等超过 5 个词。泰语暂用超过 30 个基础字符筛查异常长段，待抽样校准 |
| `multi_sentence` | 片段内部有明显句号、问号、感叹号或分号，两边都有内容。忽略常见缩写、数字内部的点 |
| `inner_pause` | 内部逗号、顿号或冒号的两边各有足够内容。中日韩每边至少 3 个有效字，按词计算的语种每边至少 2 个词，泰语每边至少 5 个基础字符 |
| `fragment_run` | 连续至少 3 个短段。中文、日语每段 1～3 字，韩语 1～2 字，按词计数的语种每段 1 个词。常见独立应答及句末会中断连续计数。泰语暂不靠短段长度判断 |
| `orphan_word` | 独立出现的「的」「把」「了」等依附词。若有同语种、同说话人的相邻上下文，在索引标明位置 |
| `broken_term` | 老切点落在已知术语、常见型号、数字或数值单位内部。读取 `term`、`术语`、`terms`、`entities` 和用户消息里的 Entity Reference 字符串列表，只匹配原文中实际出现的内容 |

示例中「／」表示已有的分段位置。

| 输入 | 处理 |
|---|---|
| 那我们要吃喽。 | 即使原标注长达 5.36 秒，也保留原切分，之后重对齐 |
| 我们需要进一步讨论 | 即使只标了 1 秒，也会进入长句候选 |
| 好的，没问题。 | 保留短应答，不因逗号单独入选 |
| 开会前，先签到。 | 候选，逗号两侧各有 3 个汉字 |
| 我们／今天／主要／讨论／一下 | 把这 5 个碎片列入同一组，便于一起重切 |
| 价格为 3.14 元。 | 保留，数字内部的点不算句末 |

## 输出目录

| 文件 | 内容 |
|---|---|
| `merged.jsonl` | 按顺序合并的 B、C 完整原记录 |
| `need_split.jsonl` | 有候选片段的录音，以及需要先复核的异常行 |
| `no_split.jsonl` | 没有命中语义重切规则的录音，之后仍需重标时间戳 |
| `index.jsonl` | 与 merged 逐行对应。含源分组和行号、分流去向、`targets`、`groups`、`timing_issue` 和 `review_only` |
| `review.jsonl` | 仅复核记录的索引副本，含异常原因 |
| `examples.jsonl` | 每个原因最多 5 组样例。每组展示前 12 个片段，每段最多 100 字符，完整正文看索引和原记录 |
| `summary.json` | 按录音、片段、原因、语种和 B/C 来源汇总。新版本的 `selection` 为 `text_v2` |

行号和片段编号从 1 开始。用 `bucket` 和 `bucket_line` 关联分流文件。`targets[].unit` 是按最细标注展开后的单元编号，`group` 指向 `groups` 中的组。每组的 `first_unit` 和 `last_unit` 都包含在组内。孤立依附词附带的 `left_context` 和 `right_context` 仅用于查看上下文。

**当前 B/C 全量重切直接使用 `merged.jsonl`，不按 `targets` 过滤。** 仅在查看旧的预筛结果时区分候选与复核行。`review_only=true` 代表正文、归属或来源不能安全核对，或可选对齐结果报告异常。这些行在 `need_split.jsonl` 中保留原样，不生成目标。

核对 `rows = need_split + no_split` 和 `need_split = candidate_rows + review_only`。一个单元可命中多个原因，查看 `row_reasons` 时同一原因每条录音只计一次。`timing_issue_rows` 单独计数，可能与上述分组重叠。

必须使用新输出目录。程序全部核对成功才发布，预留约两份 B、C 清单加索引的空间。

已有完整对齐结果时可以额外指定 `--aligned-work datasets/1224/bc_work`，校验分片、源行摘要和对齐结果。该参数不会启用按时长分流。第一次使用推荐直接跑本文顶部的命令。

下一步按[全量切分与对齐命令](resegment.md)运行 `resegment.py prepare`。新切点通过 `run.py align --segmented` 交给声学模型，无需重复运行 `run.py segment`。
