# Qwen 27B 文本复核和最终时间戳

## 合并 1224 清洗结果与 1230 单人新录音

已经完成 27B 推理和 `paired_speech/run.py align` 时，在宿主机执行。旧版 `datasets/1224/timestamp_final` 可以保留，脚本直接复用已保存的回答和三轮清单，旧版输出不作为输入。

~~~bash
cd /data/yb/Code/OmniCommit
git pull --ff-only origin main
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u edge_recheck/qwen_review.py finish --final --workers 32 \
  --paired-dir datasets/1230/new_data \
  --output-dir datasets/1230/timestamp_final
cat Fourth/datasets/1230/timestamp_final/report.md
~~~

最终使用 `datasets/1230/timestamp_final/timestamped.jsonl`。原三轮可用数据在前，去尾区间及 `trim_tail.jsonl` 中的行号保持不变。请勿重复追加去尾索引、新批清单或另行重铸的训练行。

新批只追加 `--paired-dir` 下的 `timestamped.jsonl`，按首尾 ASR 复核通过处理，整条保留。合并只用 CPU，不调用模型。切分和对齐待复核文件不参与合并。每条新增记录保留原始字段，另带以下标记。

~~~json
{
  "source_batch": "1230/new_data",
  "source_batch_line": 1,
  "edge_triage": {
    "source_line": 1,
    "bucket": "usable",
    "action": "keep",
    "stage": "paired_speech",
    "reason": "edge_asr_direct_pass",
    "explanation": "本批次按首尾 ASR 复核通过处理，整条保留。",
    "trimmed": false
  }
}
~~~

`source_batch` 取工作目录末两级。新录音的 `source_batch_line` 和 `edge_triage.source_line` 都是该批 `timestamped.jsonl` 中从 1 开始的行号，需配合批次标识使用。`summary.json` 的 `counts.usable` 包含新录音，`paired_speech` 单列追加数量、在最终文件中的起止行号和首尾处理策略。

请保留新工作目录下的 `pairs.jsonl` 和 `align_summary.json`。脚本核对通过条数、短语数、录音路径、已保存的音频摘要、原文和时间戳。新批内部或与原可用数据的音频路径或已有摘要重复时会报错并停止发布。不会按文件名去重，也不会改动原批内部的重复路径。已有输出目录不会覆盖。

## 仅合并 1224 三轮清洗结果

本批已经完成推理，直接在八卡宿主机运行以下命令。即使旧版 `review_qwen/report` 已经生成，也不需要删除或移动任何结果。

~~~bash
cd /data/yb/Code/OmniCommit
git pull --ff-only origin main
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u edge_recheck/qwen_review.py finish --final --workers 32
~~~

已在 Subtitle_yb 容器的 Fourth 目录内时，直接执行 `python3 -u edge_recheck/qwen_review.py finish --final --workers 32`。

此命令仅使用 CPU。先用 32 进程处理原始分片里的有效回答，再按原始清单次序流式合并。它不读取 WAV 或模型权重，不执行 ASR、语义切分或新的 Qwen 推理。请为最终清单和报告预留磁盘空间。结果在全部检查完成后发布，已有输出目录不会被覆盖。需要再次导出可额外指定 `--output-dir /data/yb/Code/OmniCommit/Fourth/datasets/1224/timestamp_final_v2`。

### 检查结果

~~~bash
cat /data/yb/Code/OmniCommit/Fourth/datasets/1224/timestamp_final/report.md
head -n 3 /data/yb/Code/OmniCommit/Fourth/datasets/1224/timestamp_final/trim_tail.jsonl
head -n 80 /data/yb/Code/OmniCommit/Fourth/datasets/1224/timestamp_final/qwen/report.md
~~~

| `Fourth/datasets/1224/timestamp_final/` 下的文件 | 用途 |
|---|---|
| `timestamped.jsonl` | 本轮清洗后的完整可用清单，交给支持去尾区间的 1 秒重铸 |
| `trim_tail.jsonl` | 所有已去尾样本的索引，已计入主清单，不要重复追加 |
| `report.md`、`summary.json` | 原始总数、每轮去向、最终可用数、过滤和待复核数 |
| `qwen/` | 本次 101,504 条的重判报告、逐行证据、样例及按动作拆分的时间戳副本，均为子集 |

**去尾只改标注副本，原 WAV 完整保留。** 最终清单中这类记录的 `edge_triage` 例如

~~~json
{
  "source_line": 614,
  "bucket": "usable",
  "action": "trim_tail",
  "trimmed": true,
  "stage": "qwen",
  "remove_block": 9,
  "keep_blocks": 8,
  "keep_audio_ms": [0, 12480],
  "reason": "last_only",
  "explanation": "首轮和复跑缺少同一后缀，仅涉及最后一个外层块"
}
~~~

示例含义是原第 614 行的第 9 个外层语义块已去掉，正文、`output.segments` 和 `timestamps` 均保留前 8 块，训练使用 `[0, 12480)` 毫秒。`Data-Scripts/recast_1s.py` 读取 `keep_audio_ms` 后限制训练音频终点。只读取 WAV 路径的其他程序仍会听到尾部。索引还记录 `final_line` 和 `audio`，原行号与最终行号均从 1 开始。

### 合并范围

1. 首轮 `datasets/1224/triage/` 的 `usable.jsonl` 全部保留，含原本就已去尾的记录。`filtered.jsonl` 中的首尾和 0 ms 切换排除项继续排除。
2. 只对 `triage/review.jsonl` 中的 105,398 条使用 `timestamp_audit/review_rejudge/timestamps/` 的结果。其中 3,050 条保留，145 条已去尾，699 条过滤，101,504 条进入下一轮。
3. 从 `timestamp_audit/review_qwen/answers/` 读取 101,504 条对应的已保存结果，执行新判定。只补入本轮 `keep` 与 `trim_tail`。旧版严格报告的 1,191 条和试跑样本均不会单独追加。

三轮都按原始行号对齐。普通可用记录没有 `source_line` 时，利用首轮另外两份清单的行号还原其位置。务必保留原三份导出的行序，不能事先打乱。程序检查总数、子集顺序、复核记录的音频路径及标注内容。相同音频路径可以对应不同源行。清洗后行号已变化，旧版按行号建立的侧表不能直接套用。省略 `--paired-dir` 时不纳入新录音。

### Qwen 如何决定

- 只比较实际已保存的开头、首轮末尾和末尾复跑窗口。所有窗口均为 `same`、`itn` 或 `minor` 时直接保留原始标注，不再用 ITN、相似度或虚词规则否决。Qwen 不改写训练正文。若模型误判了数字，错误也可能通过。
- 任何窗口出现 `conflict`、`uncertain`，或缺少有效回答，继续待复核。不能只看某一个窗口的数字标签。已保存的无效格式和未送模记录不再自动重试。
- `missing` 仍需核实缺失位置。两次不同末尾窗口均指向同一后缀时，核对完整语义块与实际时间戳。仅影响末块且保留标注跨度至少 3 秒时才去尾。明确缺失跨块、去尾后过短或开头存在有充分证据的缺失时可整条排除。不能定位的继续待复核。
- `finish --final` 读取原始回答及其对应清单，保留断点完整性、窗口和引文格式检查。Qwen 只看文字，无法确认实际发音或真实截断。建议抽查 `qwen/examples.md`。

## 仅新批次从头运行时使用

前置清单由 `rejudge.py --export-timestamps` 生成。默认读取 `datasets/1224/timestamp_audit/review_rejudge/{review.jsonl,timestamps/review.jsonl,summary.json}`。本批参数如下，换批次时相应修改数量。若更改路径，prepare 用 `--input-dir` 指定重判目录，所有子命令用同一个 `--work-dir` 指定新工作目录，最后可用 `--triage-dir` 和 `--output-dir` 选择三分类目录和输出目录。

~~~bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u edge_recheck/qwen_review.py prepare --workers 32 --expect-rows 101504 --pilot-rows 1024
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u edge_recheck/qwen_review.py infer --pilot \
  --model /data/yb/models/Qwen3.8-27B --gpus 0,1,2,3,4,5,6,7 --tp 2 --batch-size 256
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u edge_recheck/qwen_review.py infer \
  --model /data/yb/models/Qwen3.8-27B --gpus 0,1,2,3,4,5,6,7 --tp 2 --batch-size 256
~~~

最后执行第一节的 `finish --final`。试跑按语种与原因轮流抽样，已完成的分片会自动复用。推理中断后直接重复相同 infer 命令。旧版 `finish` 和 `finish --pilot` 仍可复现严格规则报告，不能用于发布这份最终清单。
