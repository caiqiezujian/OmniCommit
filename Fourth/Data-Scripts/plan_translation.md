# 旧版多轮翻译规划

当前单轮干预请直接看 [完整时间戳抽样、混元翻译和训练](../SFT-Scripts/history_intervention.md)。新流程使用 `translate_pipeline.py`，要求两轮相邻且各自完整对齐。下文只用于复现旧版 `plan_translation.py` 实验。

在 OmniCommit 仓库根目录运行。下面前两个参数分别是最终训练 JSONL 和生成这些训练行的原始标注，第三个参数是新的输出目录。也可以修改脚本开头的路径后直接运行。

```bash
python3 Fourth/Data-Scripts/plan_translation.py \
  /data/yb/Code/OmniCommit/datasets/fourth_source_1s_new/train.mixed_1s_2to5s.jsonl \
  /data/yb/Code/OmniCommit/Fourth/datasets/timestamps/All_data/timestamps_filter.jsonl \
  /data/yb/Code/OmniCommit/datasets/translation_plan
```

如果训练时用过交错合成，请使用包含合成录音的时间戳清单。如果标注里的音频路径是相对路径，默认相对于标注文件解析，可用 `--audio-root` 指定重铸时的音频根目录。脚本只使用 Python 标准库和仓库代码，不读 WAV、不调用模型。运行中会在输出目录旁临时建立磁盘索引和候选清单。

## 抽样和对齐

1. 按音频完整路径关联两份文件，文件顺序可以不同。加噪文件找不到完整路径时，去掉文件名开头的 `acoustic_`，仅接受唯一匹配的原始文件名。
2. 整条录音出现阿语或泰语即排除。其他单语、多语训练行一起参与抽样，原声与加噪副本分别计数。按正文顺序核对语种，允许换行、补空格及重铸时的句号处理。轮号从 1 开始，按最终训练集的音频轮计数，合并后的 3 秒也只算一轮。
3. 每条入选记录只规划一处。连续 1、2、3 个同语种 `DIRECT` 的权重为 50、30、20，仅在可选长度间分配。跳过夹在中间的 `WAIT`，留下紧接着的同语种 `DIRECT` 做纠错监督。轮首换人可选，轮内换人、混语、纯数字或纯标点的轮保留原文且不能跨越。
4. 从满足上述条件的训练行中等概率、不放回抽取 15%，四舍五入。可用 `--percent` 调百分比，用 `--seed` 改随机种子，默认种子为 20261214。实际入选条数以 `stats.json` 为准。

| 原语 | 45% | 45% | 剩余 10% 均匀随机并排除原语 |
| --- | --- | --- | --- |
| 中文 | 英语 | 俄语 | 法、德、日 |
| 英语 | 中文 | 俄语 | 法、德、日 |
| 其他 | 中文 | 英语 | 日、韩、俄、泰、阿、西、葡 |

## 输出

| 文件 | 用法 |
| --- | --- |
| `plan.jsonl` | 每条入选记录一个任务。只翻译 `texts`，按原顺序逐条对应 `translation_turns`。|
| `sampled_train.jsonl` | 入选的原始训练行，与任务一一对应。音频引用、原文、换人标签均保留。 |
| `stats.json` | 查看合格数、抽中数、跳过原因、语种分布、翻译方向及待翻译正文数。多语行在每种语种各计一次。 |
| `skipped.jsonl` | 无法规划的训练行及原因，例如同名文件歧义、正文不匹配或没有后续同语种纠错轮。 |

例如第 3 轮是换人后的韩语问候，第 4 轮是 WAIT，第 5 轮又说了一句韩语。任务的关键字段如下。

```json
{
  "source_lang": "ko",
  "target_lang": "zh",
  "translation_turns": [3],
  "speaker_change_turns": [3],
  "texts": ["안녕하세요."],
  "recovery_turn": 5,
  "recovery_text": "저는 민수입니다."
}
```

只需要把第 3 轮的问候翻译成中文。第 5 轮的韩语原文必须保留。后续按 `train_line` 回填原训练集时，需要核对原文并屏蔽被替换正文的损失。这个脚本只生成计划和原样抽样副本，不改上一轮的训练集。
