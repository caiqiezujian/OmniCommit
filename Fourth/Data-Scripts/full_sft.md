# 全量构建 1 秒 SFT

三份数据依次写入同一个训练集。每条录音独立构建一行，不抽样、不去重，不划分 GSPO。原声和对应的残差可以同时出现。

| 输入 | 每秒的训练目标 |
| --- | --- |
| 全量主集时间戳 | 优先采用细粒度 spans。先处理换语种等待，再判断本轮短片段是否应晚一轮提交。 |
| 单人术语时间戳 | 用 audio 找录音，以“句子”保留原文和空格，按 timestamps 出字。英文型号不会触发换人。跨标注段的型号等最后一段结束后完整输出。 |
| 以前生成的残差 WAV | 用实际音频长度生成全 WAIT 样本，含尾块和结束轮。旧的原声地址、行号和 needs_review 均不参与筛选。 |

主集和术语集默认启用两条标点规则。残差 WAV 仍然保留全长。

- `--tail-policy short-open` 按实际 WAV 长度计算最后标注之后的时长。小于 1 秒时，训练引用到最后标注为止，去掉普通句末句号，不再追加 `<end_of_audio>` 和对应的 WAIT。问号、感叹号、省略号和可识别的英文缩写保留。正好 1 秒或更长时保留完整结尾。
- `--continuation-gap-ms 300` 检查同一人、同一语种的中英文相邻片段。标注间隔在 0～300 ms 且符合接续句式时才去掉中间句号或改成逗号。例如“如果明天下雨。我们就改线上。”的中间句号改成逗号，“我知道。这件事我来处理。”的中间句号保留。

旧版训练文件需要从两个时间戳 JSONL 和原有残差 WAV 重新构建，选择新目录并重新计算缓存。改 Prompt 不会改变标注时间、标点和结束轮。为复现实验，可在 Python 构建命令中指定 `--tail-policy keep --no-continuation-punctuation`。

## 主集的短片段等待

`recast_1s.py`、`build_full_sft.py` 和标点流程的 `build` 默认启用。只调整训练回复的提交轮次，保留原始时间戳和 1 秒音频引用。无需再次调用模型。单人术语专用调度、残差、实验调度和 `--legacy` 不使用这条规则。用 `--no-short-wait` 可单独关闭主集的短等待并保留换语种等待。

- 本轮全部可提交片段的标注时长之和不超过 400 ms，按各段起止时间计算，不计中间空隙。下一片必须在本轮截止前已开始且尚未结束。恰好在 1000 ms 起声属于第 2 秒。
- 片段必须是同一说话人和同一语种，标注不重叠，相邻间隔均在 0～300 ms 内，不跨已声明的合成音频来源。自然停顿标点和独立短答优先保留。中、英、韩、日、俄、法、德、意、西、葡、阿、泰各用自己的短答表。其他语种沿用通用时间和标点判断。短答匹配不修改正文。这些规则只能估计是否适合等待。
- 发生切换的轮次不加短等待。上一轮延迟的正文下一轮一定先交付，即使接续片段尚未结束也只发已完成部分。新语种有自己的切换规则，不重复推迟同一段。最后一个音频块不延迟，结束消息不接收补发。
- 例如「我」0～300 ms、「明天上午」320～1200 ms、「去北京，」1210～1800 ms、「你呢？」1900～2500 ms，训练回复依次为 `<|WAIT|>`、`<|DIRECT|>我明天上午去北京，`、`<|DIRECT|>你呢？`。

重铸默认使用 32 个 CPU 进程。查看单独主集的 `summary.json → by_chunk_ms → 1000`，或全量构建的 `summary.json → sources → main → stats`。`short_deferred_rows` 是发生过短等待的录音数，`short_deferred_turns` 是短等待轮数，`switch_deferred_turns` 是切换等待轮数。可以按 `recast.events` 的 `short_deferred` 查看原等待轮及下一轮。后续混合长块时会保护这两轮。

## 1. 构建

第二个参数是术语 JSONL 的示例路径，请按实际位置替换。相对音频路径按各自 JSONL 的父目录解析。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
bash run_sft_1s.sh \
  /data/yb/Code/OmniCommit/Fourth/datasets/1221/timestamped.background.jsonl \
  /data/data_process/yb/multilingual_asr/data/TTS-terms-2/timestamped.jsonl \
  /data/yb/Code/OmniCommit/Fourth/datasets/sft90_gspo10_1128/residual_20000
~~~

默认 32 进程，每 1,000 行显示进度。脚本开头的三个路径与实际一致时，可直接执行 `bash run_sft_1s.sh`。需要新输出目录时可用 `WORK_DIR=/data/yb/Code/OmniCommit/Fourth/datasets/1221/sft_full_v2 bash run_sft_1s.sh`。

第三个参数支持三种用法。

- 旧任务目录或它的 `manifest.jsonl`。按清单逐条从同目录下的 `audio/` 找 WAV，找不到再用 `residual_audio`。
- 只含去人声音频的目录，例如 `residual_20000/audio`。递归读取全部 WAV。
- 旧任务目录缺少清单时，直接读取其 `audio/` 子目录里的全部 WAV。

旧的 `train/train.1000ms.jsonl` 含上一轮主集，不能作为第三个输入。构建前会检查残差 WAV 文件头。前两份数据里的无效时间戳、缺失音频和正文不一致等错误按来源和原始行号记录在 `rejected.jsonl`。

## 2. 检查数量和音频

~~~bash
cat datasets/1221/sft_full/summary.json
head -n 5 datasets/1221/sft_full/rejected.jsonl
python3 SFT-Scripts/check_sft.py datasets/1221/sft_full/train.jsonl --rows 100 --decode
~~~

核对 `sources` 下三类的 `kept` 之和等于总 `kept`。主集和术语集各自的 `stats` 中，`open_ended_rows` 统计按标注截尾的行数，`terminal_periods_removed` 统计实际去掉的末尾句号，`internal_periods_removed` 和 `internal_periods_to_comma` 分别统计去掉和改成逗号的句中句号。`turns.jsonl` 同步记录每条的来源和校验值。`train.jsonl` 引用现有音频，训练结束前请保留全部 WAV 的位置。

## 3. 重建缓存并打乱录音顺序

模型路径使用已有配方的示例值，请与训练基座对应。`--shuffle-seed` 会打散三类录音，保留每条录音内部的轮次顺序。

~~~bash
python3 -u SFT-Scripts/prepare_packing_cache.py datasets/1221/sft_full/train.jsonl \
  --model /data/shc/pretrained_models/Qwen3-Omni-30B-A3B-Instruct \
  --output datasets/1221/sft_full/cache \
  --workers 32 --max-length 4096 --shuffle-seed 20261221
cat datasets/1221/sft_full/cache/fourth_cache.json
~~~

检查 `over_limit`。如果有超长样本，先确认训练长度能容纳这些样本。缓存步骤只统计超长数量。

## 4. 使用新缓存训练

以下为 8 卡、1 个 epoch 示例。批量大小、保存间隔及模型路径请沿用本次实验配置。传入缓存目录时，训练脚本会将验证集划分比例设为 0。

~~~bash
bash SFT-Scripts/train_sft.sh \
  /data/yb/models/qwen3_omni_mcore_3.12.1 \
  datasets/1221/sft_full/cache \
  /data/yb/Code/OmniCommit/output/sft-full-1221 \
  --gpu-ids 0,1,2,3,4,5,6,7 --attention_backend flash \
  --packing true --padding_free true --max_length 4096 --packing_length 4096 \
  --micro_batch_size 2 --global_batch_size 2560 --max_epochs 1 --save_interval 50
~~~
