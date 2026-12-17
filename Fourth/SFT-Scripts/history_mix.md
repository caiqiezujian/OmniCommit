# 1 秒训练数据与三类历史干预

在 OmniCommit 的 Fourth 目录运行。新建一份等行数、等顺序的训练集。每条成功的干预行替换原位置，只训练一次。原时间戳、WAV 和干净训练集都会保留。

## 运行

先核对 `run_history_mix.sh` 顶部的路径。脚本默认读取 `/data/yb/Code/OmniCommit/Fourth/datasets/timestamps/All_data/Train_data/timestamped.jsonl`。混元翻译模型用 `/data/yb/models/HY-MT1.5-1.8B`，分词和缓存用 `/data/shc/pretrained_models/Qwen3-Omni-30B-A3B-Instruct`。ASR 模型要和训练使用的基座及词表一致。

同一个环境能运行 vLLM、Transformers 和项目的 ms-swift 3.x 时，可一次跑到生成训练缓存。脚本不会自动开始训练。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
bash run_history_mix.sh all
~~~

如果 vLLM 和训练环境分开，按下列步骤逐条跑。两种跑法选一种。默认 CPU 使用 32 个进程，混元单卡使用 GPU 0，batch 256。可以修改脚本顶部的 WORKERS、MT_GPU 和 MT_BATCH。回填进程各自按需加载 ASR 分词器，内存较小时可单独调低 build 的进程数。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth

# 1. 读取 WAV 头和时间戳，生成 1 秒训练行、特殊 token 文件和逐轮索引
bash run_history_mix.sh recast
cat datasets/1217/history_mix/recast/summary.json

# 2. 选出三组，生成待译文本和 16 份分片
bash run_history_mix.sh plan
cat datasets/1217/history_mix/plan/stats.json
head -n 2 datasets/1217/history_mix/plan/input.txt

# 3. 在混元 vLLM 环境中离线翻译
bash run_history_mix.sh translate
cat datasets/1217/history_mix/plan/vllm_translations/translation_stats.json

# 4. 在 ASR 训练环境中回填译文，写到新的训练文件
bash run_history_mix.sh build
cat datasets/1217/history_mix/sft/intervention_stats.json

# 5. 在 ASR 训练环境中生成 packing 数据缓存，检查监督位置
bash run_history_mix.sh cache
cat datasets/1217/history_mix/sft/train.intervention.cache/fourth_cache.json
~~~

翻译中断可以重复运行 `bash run_history_mix.sh translate`，它会读取同一目录的 SQLite 断点。不要同时启动第二个写入进程。其他步骤拒绝覆盖已生成的数据。重做整条流程时更换 WORK_DIR。换时间戳、重排训练行或变更分词器后不要沿用旧的回填结果和缓存。

## 每秒怎么出字

- 优先按每个非空 `spans` 数组中各段真实的 `end_ms` 交付正文。同一秒内完成的内容按原顺序拼接。没提供 `spans`、值为 null 或空数组时，使用父段的时间。遇到越界、错序、文本对不齐等坏标注，原因写入 `rejected.jsonl`。没有标注覆盖的时间不能据此认定为静音。
- 换人或换语种都加 `<|SPK_CHANGE|>`。同语种换人直接交付。换语种时，如果最后一段在本轮刚开口且已可提交，就把这段和标记留到下一轮。前面已经完成的内容照发。已跨秒自然等待过的内容、没有后续音频的末轮、无独立起点的段内切换不额外推迟。
- `train.1000ms.jsonl` 保持原来的训练结构和虚拟音频路径。`turns.jsonl` 只供抽样使用，记录原时间戳行号、训练行校验值和提交语种。抽样直接读取这套文件。中间不要插入加噪、合并 chunk 或重排操作。

举例，若第 2 秒的末尾刚切换到韩语，第一段韩语在第 2 秒就有完整标注，且第 3 秒继续说话，训练记录如下。

| 音频 | 已完成的语音 | 训练目标 |
| --- | --- | --- |
| 第 1 秒 | 明天几点？ | `<\|DIRECT\|>明天几点？` |
| 第 2 秒 | 韩语回答开头 오전 | `<\|WAIT\|>` |
| 第 3 秒 | 아홉 시요. | `<\|DIRECT\|><\|SPK_CHANGE\|>오전 아홉 시요.` |
| 第 4 秒 | 같이 가요. | `<\|DIRECT\|>같이 가요.` |

第 3 秒这条新语种回复受保护。如果第 2 秒还有一句已经说完的中文，就直接交付中文，只推迟新语种部分。

## 抽取与回填规则

默认以 `summary.json` 的 `kept + rejected` 为分母，15% 总目标四舍五入，再按各组余数分配整数名额。原始 10,000 条时目标依次为 300、500、700。每个时间戳行最多用一次，每条训练行最多属于一组。固定种子，在满足多种条件的样本之间分配名额。候选不足就记录该组缺额，其他组不超额补齐。

| 类型 | 目标占原始总数 | 写入历史 | 继续监督 |
| --- | --- | --- | --- |
| Token | 3% | 选一轮，使用训练分词器，从该轮译文取一个完整词元，优先替换靠前的安全位置。重编码后长度相同且只允许 1 个 ID 改变 | 只屏蔽这 1 个位置，后续原文仍参与训练 |
| 句子 | 5% | 一句完整正文，可以横跨多轮 DIRECT | 屏蔽这些轮次的译文正文 |
| 段落 | 7% | 优先选择同一说话人、同一语种连续的较长片段，至少两句，至少两轮 DIRECT | 屏蔽这一段各轮的译文正文 |

- 句界按句末标点和完整回复边界判断，不切开一轮回复。逗号和小数点不单独当句界。没有可靠边界、同轮多句或跨换人位置的候选会被保守跳过。一次干预最多覆盖 32 轮 DIRECT。
- 带换人标记的轮次、混合语种轮次、纯数字或标点轮次不能作为干预或恢复目标。候选后必须紧跟一个同语种、无换人的有效 DIRECT 作为恢复轮。中间的 WAIT 保留并正常监督。音频、动作、标记、恢复轮原文和后续内容都不改。
- 含阿语或泰语的源录音不参与干预。中文来源约 45% 译成英语、45% 俄语，其他分给法德日。英语来源约 45% 中文、45% 俄语，其他分给法德日。其他支持语种约 45% 中文、45% 英语，剩余约 10% 随机选日韩俄泰阿西葡，排除自身。
- 同一条任务的目标语种一致。混元逐条翻译选中 DIRECT 的正文，按原轮号回填，句子和段落表示连续干预范围。没有把整个录音的转录或 `recovery_text` 发给模型。只要其中一轮翻译失败，整条训练行保留原文。Token 无法只换 1 个 ID 并保留后续可学习的词元时也保留原文。
- 训练时替换位置的标签为 -100，存在 loss_scale 时对应值为 0。缓存保存训练数据和长度。旧版单轮干预见 [旧版流程](history_intervention.md)。

## 怎么核对

1. `recast/summary.json` 的 `kept` 应等于 `sft/intervention_stats.json` 的 `train_rows`。抽样前的拒绝只影响训练行数，不会把时间戳行号当成训练行号。
2. `plan/stats.json` 中 `target` 是三组目标，`eligible` 是各自可选数量，可能重叠。`by_mode` 是已分组数量，`shortfall` 是候选不足造成的缺额。
3. `sft/intervention_stats.json` 的 `by_mode` 是真实回填数量。`missing_translations` 表示未成功翻译的行数，`token_skipped_no_candidate` 表示没有安全单词元可换的行数。两者加上 `intervention_rows` 必须等于抽样的 `selected`。
4. 三类干预有成功回填时，`fourth_cache.json` 的 `format` 为 4，`by_mode` 和回填统计相同。`verified_intervention_rows` 等于 `intervention_rows`，`masked_turns` 统计受影响的轮次，可能大于干预行数。查看 `over_limit`，过长样本可能在训练时被过滤。需要对全部干预样本做真实音频编码校验时，在 cache 命令里追加 `--verify-intervention-audio`。

## 训练入口

核对缓存后，仅把新缓存传给原训练脚本。下面是使用八卡的入口示例，batch、学习率和保存间隔可沿用自己的训练配置。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
bash SFT-Scripts/train_sft.sh \
  /data/yb/models/qwen3_omni_mcore_3.12.1 \
  /data/yb/Code/OmniCommit/Fourth/datasets/1217/history_mix/sft/train.intervention.cache \
  /data/yb/Code/OmniCommit/output/sft-history-mix-1217 \
  --gpu-ids 0,1,2,3,4,5,6,7 --max_epochs 1 \
  --max_length 4096 --packing_length 4096 --padding_free true
~~~
