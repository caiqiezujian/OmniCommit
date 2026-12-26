# 从训练标签中找出连续等待后一次提交整句的样本

整条录音所有音频轮都为 `WAIT`，按静音跳过。全程只读取 JSONL，不读取 WAV，不加载模型，不修改训练数据和缓存。

在 `Fourth/` 下执行。以下假定上次带时间戳的完整审查目录是 `datasets/1224/audit_wait_v2`。

```bash
# 快速看几条，只读上次抽样的 examples.jsonl，不写文件
python3 -u Data-Scripts/find_long_wait_spans.py datasets/1224/audit_wait_v2 --preview

# 全量检查，默认 4 个 CPU 进程
python3 -u Data-Scripts/find_long_wait_spans.py datasets/1224/audit_wait_v2 --workers 4
```

全量检查使用该目录的 `summary.json` 和 `wait_windows.jsonl`。脚本会顺序扫描摘要中记录的训练文件和时间戳文件以定位行号，再按候选位置回读，训练期间要留意磁盘负载。预览只看抽样，预览为 0 也可能在全量检查时找到样本。

## 按一段连续等待计数

1. 取同一条训练记录里连续至少 5 秒的 `WAIT`，并要求紧接着的音频轮为 `DIRECT`。使用每轮实际音频时长。尾部没有出字、只在结束指令出字的情况跳过。
2. 复用原审查的细粒度时间戳和正文位置对齐。仅统计与等待相交、完整落在下一轮回复中且不晚于该轮结束的标注。重叠部分只算一次。
3. 这些标注覆盖等待时长至少 80% 时计入命中。例如前 8 轮每轮 1 秒都在等待，第 9 轮提交整句。如果前 8 秒各有一条对应短标注，它们可以合计覆盖 8 秒。如果只有一条 0～8.5 秒的标注，也能命中，但无法据此推断每秒实际说了哪些字。

## 结果

默认写入审查目录下新建的 `long_wait_spans/`。再次运行可用 `--output-dir` 指定另一个新目录。

| 文件 | 内容 |
| --- | --- |
| `examples.txt` | 先看这个小文件，列出行号、时间、标注正文和实际提交内容。每组最多 5 条，可用 `--examples` 调整 |
| `summary.json` | 命中段数、涉及训练行数、来源、连续 8 轮的数量 |
| `matches.jsonl` | 所有标注覆盖达标的片段，每段一行，同一录音可能出现多次 |
| `eight_wait.jsonl` | 命中里恰好连续 8 个 1 秒 WAIT，下一轮不超过 1 秒。单个 8 秒块不会混进来 |
| `priority.jsonl` | 命中里每轮等待均为 1 秒、下一轮不超过 1 秒、等待期间对应的标注至少有 20 个文字或数字。与上一份可能重合 |
| `labels_only.jsonl` | 额外候选，连续 8 个 1 秒 WAIT 后出字，或长等待后提交至少 20 个文字或数字，但缺少足够的时间戳证据。单独统计 |

`evidence` 中的 `long_unit` 代表有单条长标注跨过等待终点且覆盖至少 80%。`multiple_units` 表示多条标注合计覆盖达标，`already_ended` 表示单条标注在等待结束时已经结束。只有标签证据的记录标为 `labels_only`。查看所有连续 8 轮的标签样本时，将 `eight_wait.jsonl` 与 `labels_only.jsonl` 中 `group=eight` 的记录一起看，总段数为 `counts.total_eight_labels`。

`--min-chars` 可调整优先清单与补充候选的长度门槛。全量命中无需满足字数门槛。需要保留命中录音的原始训练行和时间戳行时加 `--export-rows`，生成 `matched_train.jsonl` 和 `matched_timestamps.jsonl`，同一训练行只导出一次，按 `subset_line` 对应。文件可能较大。

时间戳只提供标注范围，无法证明范围内每秒都有可辨语音。结果用于核对数据，不自动删除样本或改写标签。
