# 用第一轮成功译文训练 1 个 epoch

在与训练相同的 ms-swift 3.x 环境执行。原始 `train.jsonl` 必须与抽样时相同，不能先重新排序、合并或加噪。翻译阶段已经结束，只读取汇总的 `translated.jsonl`。失败、超时、未选中的行继续按原样训练。

## 1. 按原行号替换历史

```bash
cd /data/yb/Code/OmniCommit
D=Fourth/datasets/1214
python3 -u Fourth/Data-Scripts/build_history_intervention.py \
  "$D/train.jsonl" \
  "$D/translation_15pct_16x16/translated.jsonl" \
  "$D/train.intervention.jsonl" --workers 32
```

上面是脚本默认路径。若原训练文件另有名称，替换第一项并确认同名的 `.tokens.txt` 存在，也可以用 `--tokens-file` 指定。按 `train_line`、音频路径、原文、换人位置和纠错轮核对。任一不匹配都会报错，不会覆盖原文件。

新训练集顺序和样本数不变。输出目录还会生成 `train.intervention.jsonl.tokens.txt` 和 `intervention_stats.json`。后者记录实际替换的样本数、轮数和语种方向。再次构建时请选择新目录。

例如第 2 轮原话为“내일”，成功译成“明天”。下面省略用户音频和对话模板。

| 轮次 | 模型看到的回复 | 哪些内容计算损失 |
| --- | --- | --- |
| 1 | `<\|DIRECT\|>几点见？` | 整轮 |
| 2 | `<\|DIRECT\|><\|SPK_CHANGE\|>明天` | 保留两个协议标记的监督，屏蔽“明天” |
| 3 | `<\|WAIT\|>` | 整轮 |
| 4 | `<\|DIRECT\|>아홉 시에 만나요.` | 整轮，要求在中文历史后继续按韩语转录 |

译文提前固定写入输入，模板根据 `history_intervention.masked_turns` 在音频展开后将译文正文的标签设为 `-100`，若有损失权重也同时置零。原文“내일”在这条样本中没有额外的训练副本。训练期间无需请求翻译服务。

## 2. 重新计算 packing 长度缓存

把 `HF_MODEL` 设为与上一次预计算相同的 Hugging Face 基座模型目录，里面应含处理器和 tokenizer。这里用 4096 举例，与下方训练的长度设置一致。

```bash
python3 -u Fourth/SFT-Scripts/prepare_packing_cache.py \
  "$D/train.intervention.jsonl" --model "$HF_MODEL" \
  --output "$D/train.intervention.cache" --workers 32 --max-length 4096
```

前两步依次执行，均默认使用 32 个 CPU 进程，可省略 `--workers 32`。缓存脚本先抽样预检，通过后再启动并行计算。每个工作进程要加载处理器，内存不足时可单独给这一步指定 `--workers 16`。训练时每张卡的数据加载进程数保持原设置。

在 CPU 上按新文本计算长度并保存数据和干预轮号。译文长度可能变化，旧缓存也没有这次的干预信息，不能复用。这个步骤不保存模型的 KV Cache 或向量。保留上一步的统计文件，脚本会按其中的偏移抽查干预样本和普通样本，用已安装的训练模板核对回读、标签和打包结果。

检查 `train.intervention.cache/fourth_cache.json` 中的 `intervention_rows` 和 `masked_turns`。如 `over_limit` 大于 0，说明有样本超过指定长度。缓存保留这些样本，实际训练读取时可能依据 `--max_length` 过滤。

## 3. 沿用之前的训练参数

原训练命令里将第二项数据路径换为新缓存目录，并确认 `--max_epochs 1`。下面是最简示例，`MCORE_MODEL` 指向已有 MCore 基座，`OUTPUT_DIR` 指向新的训练输出目录。实际使用时保留原有的 GPU、批大小、学习率和保存间隔参数。

```bash
bash Fourth/SFT-Scripts/train_sft.sh \
  "$MCORE_MODEL" "$D/train.intervention.cache" "$OUTPUT_DIR" \
  --max_epochs 1 --max_length 4096 --packing_length 4096 --padding_free true
```

启动日志应显示“已启用历史干预缓存”。只传这一份缓存，避免把整份原训练集再次加入。
