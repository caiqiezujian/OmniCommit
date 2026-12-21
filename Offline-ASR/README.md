# 离线 ASR 单轮 SFT

用完整录音和原始转录做一次监督微调。这个目录独立于 Fourth 的流式训练及在线服务。沿用原来装有 ms-swift 3.12.1、Megatron、Qwen3-Omni 处理器和 Flash Attention 的训练镜像。

## 运行

在服务器进入 `/data/yb/Code/OmniCommit/Offline-ASR`，先核对 [run.sh](run.sh) 顶部路径。默认输入是本目录的 `datasets/train.jsonl`。也可以在命令前指定已有文件，无需复制。

```bash
cd /data/yb/Code/OmniCommit/Offline-ASR
TRAIN_FILE=/data/yb/Code/OmniCommit/Offline-ASR/datasets/train.jsonl bash run.sh all
```

`all` 先用 32 个 CPU 进程建缓存，校验通过后计算训练计划并启动训练。若要先看计划，按以下两步运行。

```bash
cd /data/yb/Code/OmniCommit/Offline-ASR
mkdir -p logs
set -o pipefail
bash run.sh cache 2>&1 | tee logs/prepare_cache.log
bash run.sh train
```

- `cache` 只建缓存并打印计划。默认缓存位于 `datasets/train.cache/`。
- `plan` 使用现有缓存重新计算 Batch 和步数，不启动训练。
- `train` 只读取 `CACHE_DIR` 和它所引用的音频。即使改了 `TRAIN_FILE`，这一步仍使用原缓存。
- `all` 和 `cache` 会核对已有缓存的源文件路径、大小、修改时间和处理器配置。若换了数据或原地替换过音频，请指定新的 `CACHE_DIR`。缓存不保存波形，训练时原音频路径必须仍可访问。

训练输出默认写入 `outputs/offline-sft/` 下由框架创建的版本目录，每 20 步保存一次 LoRA 权重。HF 处理器和 MCore 权重必须来自同一个基座。

## 数据约定

支持 UTF-8 JSONL（每行一个对象）或 JSON 对象数组。每条只有一段录音和一对 user、assistant。相对音频路径按输入文件所在目录解析。以下是缩短的示例。

```json
{"audios":["/data/example.wav"],"messages":[{"role":"user","content":"<audio>Transcribe the audio into text. Split sentences with newlines."},{"role":"assistant","content":"36度，现在，\n然后下午2点半。"}],"rejected_response":"三十六度，现在然后下午两点半。"}
```

只保留音频路径、原指令和正例正文。保留数字、标点、空格和实际换行。只监督 assistant 正文及模板的结束标记。`rejected_response` 和其他附加字段不进入缓存。没有额外的 system 提示、流式动作标签、音频切分或跨样本音频拼接。

静音或无人声录音使用 `{"role":"assistant","content":""}`。保留完整音频，只监督紧随 assistant 头部的 `<|im_end|>`，教模型直接结束。不会训练输出空格、换行或 `<|WAIT|>`。缺少 `content`、`null`、纯空白字符串仍会报错，以免把缺失标注当作静音。缓存清单 `offline_asr.json` 的 `rows` 包含全部录音，`silence_rows` 记录其中明确标注为静音的条数。

缓存和训练共用 [整段音频模板](offline_omni_template.py)。沿用原生 Qwen3-Omni 的对话格式，针对处理器默认可能截到 30 秒的问题，按实际采样点数扩展上限，并核对特征帧数。不会把短录音补到最长录音的长度再计算缓存。

缓存阶段优先各选一条非空转录和一条静音样本验证打包边界，再逐条读音频、提取特征、计算长度并核对监督范围。写入的 Hugging Face Dataset 只有 `audios`、`messages`、`length` 三列。发布前再回读验证。音频缺失、编码错误或监督位置错误会报出样本序号并停止。

## 训练计划

默认单机 8 卡，专家并行度 2，微批每卡 2 包。LoRA rank 8、alpha 32，冻结音频编码器和对齐层，不额外解冻词表。学习率 1e-4，预热比例 5%。使用 Flash Attention 和长度 4096 的 Packing，不单独拆验证集。

使用和训练相同的 SWIFT 打包器计算包数。按 1 个 epoch 选择接近 200 次更新的合法全局 Batch。例如打成 96,000 包时，每步 480 包，8 卡各 2 包，累积 30 次梯度，正好 200 步。实际步数和不足一次更新的包数见启动日志。用 `GLOBAL_BATCH` 可手工指定每步包数，默认 0 表示自动。

如果单条长度超过上限，脚本会保留缓存并停止训练，避免框架自动过滤。确认显存允许后，可加大长度重算计划。显存不足时可降低微批，脚本会重新选择全局 Batch。

```bash
PACK_LENGTH=8192 MICRO_BATCH=1 bash run.sh plan
PACK_LENGTH=8192 MICRO_BATCH=1 bash run.sh train
```

只运行本目录的基础测试可用 `python3 -m unittest discover -s tests -v`。
