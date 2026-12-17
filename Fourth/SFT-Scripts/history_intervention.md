# 用完整时间戳做单轮历史干预

本文用于复现旧版单轮干预。按 span 重铸 1 秒数据、抽取 Token 3%、句子 5%、段落 7% 时请用[三类干预训练流程](history_mix.md)。

直接用换人强制等待之前的训练集，配上原始时间戳。原始音频、训练集和时间戳都保留。新训练集保持原来的行数和顺序，成功翻译的行只改一轮历史。只训练一遍。

## 训练时模型看到什么

例如说中文的人问「明天呢？」，接着另一位用韩语回答。第 2、3 轮的录音各自包含一段完整的韩语标注。

| 音频轮 | 原始回复 | 训练时的内容 | 计算损失的部分 |
| --- | --- | --- | --- |
| 1 | 明天呢？ | 明天呢？ | 全部 |
| 2 | 换人 + 오전에 | 换人 + 上午 | 继续监督 DIRECT 和 SPK_CHANGE，屏蔽「上午」 |
| 3 | 만나요. | 만나요. | 全部，学习在中文历史之后继续转录韩语 |
| 4 | WAIT | WAIT | 全部，保留原数据的自然等待 |

译文写入输入，模型能看见它。训练模板把译文正文的标签设为 `-100`，有损失权重时同步置零。下一轮仍然学习原语言。没有新增 WAIT，没有把原始样本和改写样本一起重复训练。训练、部署和合并权重时均不需要翻译模型。

## 1. 先抽样

下面是服务器示例。把两处 `datasets/no_switch_delay/train.1000ms.jsonl` 都换成你的同一份旧训练集。按实际情况修改时间戳、模型和输出路径。每次换数据都使用新目录。

~~~bash
cd /data/yb/Code/OmniCommit
git pull --ff-only origin main
cd /data/yb/Code/OmniCommit/Fourth

python3 -u Data-Scripts/translate_pipeline.py \
  datasets/no_switch_delay/train.1000ms.jsonl \
  datasets/timestamps/All_data/timestamps_filter.jsonl \
  datasets/1215/aligned_history_15pct \
  --workers 32 --percent 15

cat datasets/1215/aligned_history_15pct/stats.json
head -n 2 datasets/1215/aligned_history_15pct/input.txt
~~~

指定三个路径只生成计划和 16 份分片，不调用任何翻译服务。抽样只需 Python 3.9+ 标准库。相对音频路径默认以时间戳文件目录为根，也可以带上 `--audio-root`。如果需要加噪或合并短块，请先完成，抽样后不要再改训练文件。

* 目标数按时间戳非空行总数乘 15% 四舍五入。只从有合格片段的训练行中选，原声和加噪副本共用一个时间戳名额。可用数量不足时取全部，不放宽条件。含阿语或泰语的录音不参与干预。
* 两个相邻的音频轮都必须是 DIRECT，分别对应连续的两个完整时间戳，同一人、同一语种。第一轮可以在开头换人。轮内换人、跨 WAIT、下一轮换人、分段错位都跳过。识别到 `switch_deferred` 说明用错了数据，程序会中止并提示。
* 核对正文顺序、内部空格、标点和真实音频起止时间。只忽略首尾空白及 Unicode NFC 等价差异。目标时间戳须落在该轮实际音频内，前后标注不能越界进入这一轮。用实际裁剪时间计算，不计补零。即便全文拼接一致，标注为 `aab / bb / ccc`、训练为 `aa / bbb / ccc` 时，前两轮也不选。
* 每条入选录音只选一对。优先在切入新语种时将第一段翻成前文语种，第二段保留原文作为恢复目标。没有这种候选时沿用原来的语言权重。单语和多语录音均可入选。
* 看 `stats.json` 的 `requested`、`eligible_timestamps`、`selected`、`shortfall` 和 `previous_language_rows`。筛选严格时实际数量可能明显少于 15%。`skipped.jsonl` 记录排除原因。若 `selected` 为 0，先检查标注格式和音频边界。

计划中 `translation_turns` 只有一个轮号，`texts` 只有一段原文。`recovery_turn` 和 `recovery_text` 用来核对下一轮，不发给混元。`alignment` 给出两段的时间戳序号、标注区间和真实输入音频区间，单位为毫秒。轮号和文件行号从 1 开始。

## 2. 离线调用混元

进入装有 vLLM 的环境，在 Fourth 目录运行。已有上一轮译文时，可以在第一次建库时加入最后一行，按源语言、目标语言、去首尾空白的原文三项匹配。旧编号和旧轮号一律不用。没有旧译文时删除最后一行，并去掉上一行末尾的反斜杠。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
CUDA_VISIBLE_DEVICES=0 python3 -u Data-Scripts/translate_vllm.py \
  datasets/1215/aligned_history_15pct/shards \
  --model /data/yb/models/HY-MT1.5-1.8B --batch-size 256 \
  --reuse-translations datasets/1212/translation_15pct_16x16/vllm_translations/translated.jsonl
~~~

重跑原命令可以续传。只校验和建库时附加 `--check-only`，也要在这一步指定打算复用的旧译文。只有同一份完全相同的计划才能用 `--success-jsonl`。新结果保存在 `vllm_translations/` 下的 `translated.jsonl`、`translation_stats.json` 和 `failures.jsonl`。脚本检查格式和目标文字系统，无法保证语义正确，也无法单凭文字系统区分所有拉丁字母语种。

## 3. 原位替换，写出新训练文件

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u Data-Scripts/build_history_intervention.py \
  datasets/no_switch_delay/train.1000ms.jsonl \
  datasets/1215/aligned_history_15pct/vllm_translations/translated.jsonl \
  datasets/1215/aligned_history_15pct/sft/train.intervention.jsonl \
  --workers 32

cat datasets/1215/aligned_history_15pct/sft/intervention_stats.json
~~~

第一项要传完整训练集，并保留同名的 `.tokens.txt`。如果词表放在别处，传 `--tokens-file`。不要传 `sampled_train.jsonl`。程序从译文上级目录自动查找新计划，移动过文件时可用 `--plan datasets/1215/aligned_history_15pct/input.txt`，并保留同目录的 `manifest.json`。

程序核对计划摘要、每条成功译文的原计划字段、训练行摘要、音频路径、换人位置和下一轮原文。有冲突会在发布训练文件之前报错。翻译失败和未抽中的行保持原样。新文件旁会生成词表和统计文件。新版 `masked_turns` 数量应等于 `intervention_rows`，后者应等于翻译成功行数。仅复现实验时使用 `--legacy-plan` 读取旧的多轮计划。

## 4. 在训练环境重新构建缓存

使用训练时的 ms-swift 3.x 环境和与 MCore 基座对应的 Hugging Face 模型目录。首次建议启用最下方的全量音频核对，需要真实 WAV，耗时更长。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u SFT-Scripts/prepare_packing_cache.py \
  datasets/1215/aligned_history_15pct/sft/train.intervention.jsonl \
  --model /data/shc/pretrained_models/Qwen3-Omni-30B-A3B-Instruct \
  --output datasets/1215/aligned_history_15pct/sft/train.intervention.cache \
  --workers 32 --max-length 4096 --verify-intervention-audio

cat datasets/1215/aligned_history_15pct/sft/train.intervention.cache/fourth_cache.json
~~~

默认对每条干预数据检查译文和恢复轮的实际 Token ID 与监督位置，额外抽取普通和干预样本核对真实音频、缓存回读和打包。加上 `--verify-intervention-audio` 会让所有干预行再走一遍真实音频模板。内存不足时可减少 `--workers`。错误会带上 `train_line`、`timestamp_line` 和轮号。旧缓存没有这些新译文和长度，需要重建。缓存保存训练数据和长度，没有保存 KV Cache 或向量。

检查 `format` 为 3，`verified_intervention_rows`、`intervention_rows`、`masked_turns` 三者相等。`over_limit` 表示超过指定长度的行数，缓存会保留它们，训练时可能按长度过滤。

## 5. 训练一个 epoch

沿用已有 MCore 基座和之前的训练参数，数据路径改成新缓存，另选输出目录。以下示例沿用项目的八卡入口。请按原实验补上自己的 batch、学习率和保存间隔。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
bash SFT-Scripts/train_sft.sh \
  /data/yb/models/qwen3_omni_mcore_3.12.1 \
  datasets/1215/aligned_history_15pct/sft/train.intervention.cache \
  /data/yb/Code/OmniCommit/output/sft-aligned-history-1215 \
  --gpu-ids 0,1,2,3,4,5,6,7 --max_epochs 1 \
  --max_length 4096 --packing_length 4096 --padding_free true
~~~

确认启动日志显示「已启用历史干预缓存」，并核对全量预检行数。启动阶段会比对词表顺序和 ms-swift、transformers、tokenizers 版本。只传新缓存这一份数据。
