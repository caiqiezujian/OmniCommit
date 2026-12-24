# 检查和清理 SFT 训练正文中的犹豫音

从 `Fourth/` 执行。输入是已经 build 或更新过术语的 `train.jsonl`。只处理新转录正文，不读 WAV，不改时间戳、原始训练集或服务代码。

## 1. 检查

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u Data-Scripts/clean_sft_fillers.py scan \
  /data/yb/Code/OmniCommit/Fourth/datasets/1221/sft_full_v4/train.jsonl \
  --workers 32

cd /data/yb/Code/OmniCommit/Fourth/datasets/1221/sft_full_v4/train.fillers
cat summary.json
head -n 60 examples.txt
head -n 3 remove.jsonl
```

| 文件 | 查看内容 |
| --- | --- |
| `summary.json` | 训练总行数、建议清理的轮数、其中会变成 WAIT 的轮数、各词命中和保留次数 |
| `examples.txt` | 按词和处理结果各抽最多 3 个样例，给出前后文和理由 |
| `remove.jsonl` | 每行一轮，含训练行号、音频轮号、音频路径、原文、拟改正文及各词判断 |
| `review.jsonl` | 有命中但整轮保留的记录，第二步不读取这个文件 |

行号和轮号均从 1 开始。前后文取最近的有正文轮次，遇到换人标签止步。同一轮若有的词删、有的词留，该轮列在 `remove.jsonl`，逐词判断见 `hits`。

检查和清理默认使用输入文件旁的 `train.fillers/`。需要改位置时，两步传相同的 `--review-dir`。如有同批的 `turns.jsonl`，会校验训练行摘要并优先采用逐轮语种。独立拼接的训练集若与同目录索引无关，可在检查时加 `--no-turns`。没有索引时只凭文字线索做保守判断。

## 2. 清理并另存

先看检查结果。要保留某一整轮，找到 `remove.jsonl` 对应的 `line` 和 `turn`，将该条的 `"apply":true` 改为 `"apply":false`。保留原记录顺序、数量和正文。也可在清理命令末尾加 `--keep um uh`，跳过含这些待删词的整轮，忽略大小写。未否决的建议会自动执行。

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u Data-Scripts/clean_sft_fillers.py clean \
  /data/yb/Code/OmniCommit/Fourth/datasets/1221/sft_full_v4/train.jsonl \
  --output /data/yb/Code/OmniCommit/Fourth/datasets/1221/sft_full_v5/train.jsonl \
  --workers 32
```

如果要保持原有 WAIT 数量，在清理命令末尾加 `--keep-standalone`，整轮只有犹豫音的建议会跳过。

每条改动都会重新比对检查结果并通过训练格式校验。输入或索引变动、建议正文不一致、输出路径已占用时，会停止并保留原文件。完成后，`train.jsonl.fillers.json` 给出实际修改及转 WAIT 的数量。输出附带 token 文件，输入有配套索引时同步更新新索引的逐行摘要，转 WAIT 的轮次将 `turn_languages` 对应值设为空。训练时需要从新文件重算 cache。

## 哪些词会保留

| 原文 | 处理结果 |
| --- | --- |
| 呃，我觉得行。 | 我觉得行。 |
| 嗯，我同意。然后就去那个地方。 | 全部保留，可能是回应、接续和指代 |
| I, um, think so. | I think so. |
| Well, uh, we can try. | Well, we can try. |
| Ich will um fünf Uhr kommen. | 保留德语介词 |
| 呃逆、UM、50 um、album、uh-huh | 保留实词、缩写、单位、完整单词和复合词 |
| 本轮只有“呃，”，随后同一人说“明天见。” | 本轮改成 WAIT，“明天见。”仍在原轮 |
| 本轮只有换人标签和“呃，”，或后面没有明确正文 | 保留，避免丢失换人边界或把录音的最后一轮清空 |

自动清理只针对有足够上下文的“呃”、um、uh、uhm、erm 及部分拖长写法。嗯、啊、然后、就是、那个、like、well、you know 等只检查。包含多个说话段的单轮和带历史干预标注的整行都保留。文字规则无法判断全部语气和话语意图，尤其要留意没有语种标注的混合语音以及变为 WAIT 的样例。
