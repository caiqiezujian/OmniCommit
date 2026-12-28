# 重标 B/C，再按 ABC 原序合回训练主清单

**八卡旧版 `first` 已暂停、四卡正在补跑**时，直接按[第 9 节的 `Subtitle_yb` 容器命令](parallel.md#upgrade)试跑、续跑和补标。保留旧断点，跳过下方的独立环境安装和旧版标注流程。

**两台机器还有切分任务没跑完**时，按[八卡先打时间戳，四卡补完剩余切分](parallel.md)操作。按行合并双方已写盘结果，另打包未开始和待重试行。八卡分批重标，每 1 万行生成质量报告，最后按原序核验并恢复混音。

**已完成 27B 切分**时，先[合并两台机器的分片](resegment_share.md)。新任务从 Fourth 运行 `bash bc_realign/run_timestamp_day.sh --multilingual-global skip`，完成切分汇总、声学对齐、重标核验和严格筛选。已有断点沿用原识别模式。参见[八卡批量和显存设置](screen_sft.md#八卡吞吐与显存)。从头准备可看 [B/C 全量重切](resegment.md)。下面第 2 节是旧的先对齐、再切分流程，两者不要混用。

**只做第一步的合并和分流**请先看 [partition.py 的说明和命令](partition.md)。这一阶段只读清单，用 CPU 按正文长度、内部标点、连续碎片和断词筛选候选，时间长度不参与判断。暂时不用启动下面的模型流程。

只读 `restore_bc_audio.py prepare` 生成的清单和 WAV，写到新的工作目录。A 不用跑模型。目标是验证哪些原文有声学支持、找出真实字词边界、拆开过长的 `spans`。原文、标点、语种和说话人归属均以输入为准。没有自动换人识别，没有把 ASR 猜测写成新正文。

## 1. 准备

在服务器上从 `Fourth` 运行。如果已有 `timestamp_bc_clean` 并且里面有 B、C、audio_map 和 summary 四个文件，跳过 prepare。若缺少，先按 [路径恢复说明](../Data-Scripts/restore_bc_audio.md) 操作。需要保留分级目录、路径映射、原 WAV、shorten WAV 和混音 WAV。重标真正读取的是混音前、已经完成必要 shorten 的音频。

```bash
cd /data/yb/Code/OmniCommit
git switch main
git pull --ff-only origin main
cd Fourth

python3 -u Data-Scripts/restore_bc_audio.py prepare \
  datasets/1224/timestamp_abc datasets/1221/timestamped.jsonl \
  datasets/1221 datasets/1224/timestamp_bc_clean --workers 32
```

以下命令假设当前 `python3` 是之前能运行 27B 的 vLLM 环境。ASR 另用 Python 3.11 环境，以免改变 27B、训练或在线服务的依赖。已有安装好 Qwen3-ASR 的环境可以直接用对应的 Python 路径。按服务器实际目录修改模型路径。每个模型目录都应有 config.json 和本地权重。

```bash
python3.11 -m venv /data/yb/vens/bc_align
/data/yb/vens/bc_align/bin/python -m pip install -r bc_realign/requirements-align.txt
/data/yb/vens/bc_align/bin/python -c "import torch, qwen_asr, soundfile, scipy; print(torch.__version__, torch.cuda.device_count())"
```

请确认上面能看到要用的卡。Torch 的 CUDA 版本以服务器驱动和已验证环境为准。声学模型按 [qwen-asr 0.0.6](https://pypi.org/project/qwen-asr/0.0.6/) 接口调用，强制对齐取未插值的时间。27B 使用已有的 vLLM 环境，沿用项目的非思考模式与 BF16 配置。

### 额外语种

[Qwen3-ForcedAligner 官方列表](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) 覆盖中、英、粤、法、德、意、日、韩、葡、俄、西。其余 19 种语言使用本地 CTC 模型。可以选以下任意一种配置。

- 给 `--ctc-model` 指定一个根目录。在其下提供 `ar/`、`th/` 等以语言代码命名的独立子目录，每个是可由 Transformers 读取的完整 16 kHz Wav2Vec2ForCTC 字符模型和 Processor，使用 safetensors。优先采用这些模型。
- 已有 [MMS-300M-1130 Forced Aligner](https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner) 时，直接指定该模型目录。它使用共享的拉丁字母词表，不需要分语种 adapter。旧环境补装 `uroman==1.3.1.1`，详见[第 4 步](resegment.md#4-直接给新短语打时间戳)。模型卡标注 CC BY-NC 4.0，请核对实际用途的授权。
- 也可以使用 [facebook/mms-1b-all](https://huggingface.co/facebook/mms-1b-all)。模型卡列出的许可为 **CC BY-NC 4.0**。下方下载步骤只适用于许可允许的用途。商业数据流程请使用已有相应授权的模型。下载脚本固定版本，只取模型、处理器文件和指定语言的适配器，不上传数据。默认取 19 个适配器。仅需阿语和泰语时在末尾添加 `--languages ar th`。

```bash
/data/yb/vens/bc_align/bin/python -u bc_realign/download_mms.py /data/yb/models/mms-1b-all
```

语种代码包括 ar th vi id tr hi ms nl sv da fi pl cs fil fa el hu mk ro。离线机器可先在联网机器准备好目录并整体复制。只用现有 Qwen 模型也可以跑，去掉 `--ctc-model` 即可。缺少对应权重的录音进入复核，不能把其他语种强行指定为中文或英文。CTC 使用真实声学帧做 Viterbi 对齐，允许空白和重复字符，校验词表与声学支持。泰语无空格的字形边界由后续语义切分组合，规则模式不能保证词义切分准确。

## 2. 全量执行

以下示例使用 4 张卡。8 卡可把两处 `--gpus` 改成 `0,1,2,3,4,5,6,7`。ASR 每卡一个独立进程，切分阶段按 `--tp 2` 每两卡一份模型。显存不足时先降低 `--batch-size`，27B 单份模型放不下时使用 `--tp 4`。同一阶段退出后重复原命令即可续跑，可以更换批量和卡数。

### 对齐

```bash
/data/yb/vens/bc_align/bin/python -u bc_realign/run.py align \
  datasets/1224/timestamp_bc_clean datasets/1224/bc_work \
  --asr-model /data/yb/models/Qwen3-ASR-1.7B \
  --align-model /data/yb/models/Qwen3-ForcedAligner-0.6B \
  --ctc-model /data/yb/models/mms-1b-all \
  --gpus 0,1,2,3 --shards 32 --multilingual-global skip \
  --asr-batch-size 64 --align-batch-size 128 --audio-budget-seconds 1920
```

`--shards 32` 是 B 和 C 各自的分片数，独立于 GPU 数量。相对音频路径默认相对于原始全量清单的父目录，另有根目录时设置 `--audio-root`。可选 `--limit 100` 对每组前 100 条试跑，试跑请将工作目录和重标输出分别改成 `bc_work_trial`、`bc_realigned_trial`。试跑不会允许 publish，前 100 条也未必包含所有语种。

### 语义切分

```bash
python3 -u bc_realign/run.py segment datasets/1224/bc_work \
  --model /data/yb/models/Qwen3.8-27B \
  --gpus 0,1,2,3 --tp 2 --batch-size 32
```

只在确有可选切点时加载模型。27B 只返回原文词尾编号。模型不改写任何字，只能选允许的边界。检验编号、顺序、必选停顿和时长。无 27B 时可明确改用 `python3 -u bc_realign/run.py segment datasets/1224/bc_work --rules-only --gpus cpu`。两个方案选一个使用，不会因模型错误而自动降级。要比较两种切分，可以在另一工作目录复用未修改的 plan.json 和 align/，保留原始 prepared 路径，重新运行 segment 和 finish。

### 重建与检查

```bash
python3 -u bc_realign/run.py finish datasets/1224/bc_work datasets/1224/bc_realigned --workers 32
cat datasets/1224/bc_realigned/report.md
cat datasets/1224/bc_realigned/summary.json
```

- B.jsonl 与 C.jsonl 保持原顺序、原行数和干净音频路径。通过行重建 `timestamps[].spans` 和父段边界。不通过行保留原始记录用于追溯，因此这两个文件不能直接拿去训练。
- word_timestamps.jsonl 记录逐行的整段 ASR、分语种窗口、局部识别、复核原因和通过声学校验的字词坐标。words 的每组对应一个原始最细单元，单位为整条录音上的毫秒。status.jsonl 的顺序是先 B 再 C，行号从 1 开始。
- review/ 按原因额外导出 JSONL，包括 text_mismatch、language_mismatch、switch_error、alignment_failed、abnormal_duration、long_segments、semantic_failed、invalid_source、invalid_output、audio_error、asr_failed、unsupported_language。一条录音可能命中多种原因。
- 每个分片保留完成断点和行级校验。finish 还会核对源行、字词结果和切分文件是否配套。工作目录和最终目录需要为分片、字词记录、复核文件、回写清单留出磁盘空间。模型或数据换版本应使用新工作目录。不要在运行中修改 WAV、模型权重或输入清单。

### 恢复混音并发布

```bash
python3 -u bc_realign/run.py publish \
  datasets/1224/timestamp_abc datasets/1224/timestamp_bc_clean \
  datasets/1224/bc_realigned datasets/1224/bc_final --workers 32
cat datasets/1224/bc_final/summary.json
```

`bc_final/timestamped.jsonl` 是按原顺序合回的 A 和通过复核的 B/C。后续用它作为全量主时间戳输入。尚未通过的 B/C 写入 `bc_final/pending.jsonl`。两者都换回原训练音频路径。加起来应等于原 ABC 总行数。不要再运行一次 restore，也不要把旧 B、C 或 pending 直接拼回。publish 校验路径映射、状态、行号和文件版本，保留既有 A 数据。请保持原 ABC 目录不动，早期分级结果没有 A 文件的历史内容哈希。

## 3. 复核策略与边界

1. 单语录音核对整段，换人或分成多个区间时还核对局部。多语录音只用局部与换语种边界决定是否通过，整段 ASR 默认记录作参考，`--multilingual-global skip` 可省去多语整段推理。识别不提供参考文本或指定语种。初筛相似度默认 0.80，忽略标点、空格和大小写。局部不足 5 个字母或数字要求完全相符。只有可识别的数字读法变体才额外参与核对，保留原始显示形式。
2. 以最细 span 为准，连续同语种同说话人的单元共同对齐，遇到切换或超过 30 秒的组合时分开。原时间仅提供粗略定位，单个窗口前后各扩展 640 毫秒。对齐后再取该段并前后各扩展 80 毫秒做独立 ASR 检查。边界贴窗、相邻预测重叠、局部识别不符时，只对可疑窗口扩至 1600 毫秒重试一次。重叠未消解、正文仍不符、语种不符或多个归属无可用边界都进入复核。保留已有说话人标签，不做声纹身份判断。
3. 每处换语种都检查前段末尾和后段开头。两段局部识别没有覆盖的间隙再检查声音活动，可疑时单独识别，见[切换核验](screen_sft.md)。只坏了旧时间边界、整条能确认同一个人同一语种且不超过 90 秒时，允许用整段音频搜索。真实语音位置必须由模型给出。缺正文、缺整套标注、混合归属无边界、音频超过 300 秒或单个对齐任务超出保护范围等情况会单独记录。
4. 按声学词边界重建，优先保留不超过 2 秒的单元，明显句末和超过 2 秒的停顿设为必切点。超过 3 秒必须能安全拆开，否则待复核。过长的父段可以保留，1 秒重铸时读取新 spans。重新分级仍为 C 的不放行，满足硬性校验但 2 秒内单元比例未达 90% 的 B 可保留。语义切分、相似度和声学对齐都不能替代真实抽听。

建议按语种抽查 3 类样本，包括连续中韩中、中文接俄语等语种边界，阿语和泰语 CTC 的二次复核，以及原来长 WAIT 后集中出字的案例。发布前重点比较跨语种边界两侧是否漏字、错位，和重铸后长 WAIT 的分布。
