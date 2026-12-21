# 全量构建 1 秒 SFT

三份数据依次写入同一个训练集。每条录音独立构建一行，不抽样、不去重，不划分 GSPO。原声和对应的残差可以同时出现。

| 输入 | 每秒的训练目标 |
| --- | --- |
| 全量主集时间戳 | 优先采用细粒度 spans。只换说话人不额外等待，新语种沿用原有延后一轮的规则。 |
| 单人术语时间戳 | 用 audio 找录音，以“句子”保留原文和空格，按 timestamps 出字。英文型号不会触发换人。跨标注段的型号等最后一段结束后完整输出。 |
| 以前生成的残差 WAV | 用实际音频长度生成全 WAIT 样本，含尾块和结束轮。旧的原声地址、行号和 needs_review 均不参与筛选。 |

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

核对 `sources` 下三类的 `kept` 之和等于总 `kept`。`turns.jsonl` 同步记录每条的来源和校验值。`train.jsonl` 引用现有音频，训练结束前请保留全部 WAV 的位置。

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
