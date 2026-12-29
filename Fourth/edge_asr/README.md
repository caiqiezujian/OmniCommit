# 用 Qwen3-ASR 复核全量录音首尾

默认读取 `datasets/1224/bc_parallel_switch/final/timestamped.jsonl`，覆盖单语和多语录音，不依赖零间隔切换清单。每条录音分别对照首字词和尾字词，保留原音频、文本、时间戳与训练标签。数据量按录音统计，同一条可以有多个复核原因。

## 1. 在宿主机更新后进入容器

```bash
cd /data/yb/Code/OmniCommit
git switch main
git pull --ff-only origin main
docker exec -it Subtitle_yb bash
```

## 2. 在容器内分散试跑

```bash
cd /data/yb/Code/OmniCommit/Fourth
E=$PWD/datasets/1224/timestamp_audit/edge_asr
python3 -u edge_asr/run.py --pilot
cat "$E/pilot/report.md"
```

使用容器里现有的 Qwen3-ASR、PyTorch 和网站依赖。若缺少网站依赖，运行 `python3 -m pip install -r data_studio/requirements.txt`。本地模型默认为 `/data/yb/models/Qwen3-ASR-1.7B`。默认使用 GPU 0～7、每卡批量上限 512 个片段，补齐后每批最多 3072 秒。显存不足时缩小对应批量重试。音频预读共 64 线程，默认每 1024 条录音保存一次断点。

试跑分散取最多 8 个分片，共至多 8192 条录音。先看干声使用量、失败数、识别差异与实际速度。试跑按文件位置选片，语种比例可能与全量不同。若网站已有完成的同源索引，直接读取文件偏移。否则首次会顺序扫描时间戳和同级来源映射一次，建完分片计划才启动 GPU。

## 3. 全量和断点续跑

```bash
python3 -u edge_asr/run.py
cat "$E/full/report.md"
```

全量运行复用试跑分片。中断后重跑同一命令，可调整 `--gpus`、`--workers`、`--batch-size` 与 `--audio-budget-seconds`。已完成分片含当时的读取失败记录。更换输入、模型、取窗参数、分片大小或修复缺失音频挂载后，请另设 `--output-dir`，避免复用旧结果。程序校验清单和模型文件信息，不逐个核验音频文件是否被替换。

仅建分片索引用 `--prepare-only`。若所选范围已全部完成，`--report-only` 可不加载模型重建报告。给独立清单运行时，用 `--jsonl /路径/timestamped.jsonl`，可选 `--provenance /路径/provenance.jsonl` 与 `--audio-root /音频根目录`。网站也使用相同参数，省略 `--source final`。

## 4. 网站对照试听

若端口已占用，先在原网站终端按 Ctrl+C 停止旧服务。下面命令也可以在另一个容器终端执行。全量还在跑时，可把 `full` 改为 `pilot` 查看试跑结果。

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u data_studio/run.py --source final \
  --edges datasets/1224/timestamp_audit/edge_asr/full/edges.sqlite3 \
  --host 0.0.0.0 --port 8877
```

在可信内网打开终端打印的完整链接，换成服务器 IP 并保留 `#key=...`。点击「首尾复核」，可筛选开头、末尾、首段前或末段后未标注超过 3 秒的录音。点击间隙时长播放标注外紧邻的最多 5 秒，点击片段播放按钮听实际送模区间。可切换干声与混音、保存人工标记、按 `3` 对照 1s Recast。原有专项筛选可叠加使用。首次建立网站索引时，列表只显示已索引部分。原始行若格式错误无法进入网站，在 `errors.jsonl` 中查看。

## 判断口径

- 以首个外层 `start_ms`、末个外层 `end_ms` 定位。默认向标注内取 3000 ms，向外留 200 ms。首段从 3.1 秒起时，通常听 2.9～6.1 秒。末段在 12 秒结束，通常听 9～12.2 秒。用 `--context-ms`、`--pad-ms` 可调整。
- 窗口受实际音频长度限制，遇到换人或换语种收短。参考文本优先用 `spans`，窗口内侧尽量落在完整短语边界。大段太长时保留整段参考文本并标记 `partial_ref`，开头只比左侧，末尾只比右侧。相同窗口只转录一次。
- 用 `provenance.jsonl` 的 `timestamped_line` 和音频路径核对 B/C 来源，跳过未进入全量清单的 `pending_line`。有独立干声时先核对主音轨时长，相差不超过 1 ms 才采用干声。干声不可用时回退混音并记录原因。其他行使用清单中的音频。
- Qwen3-ASR 只接收音频。比较时忽略大小写、空白和标点等格式差异。若录音外侧的原标注比识别多出少量字词，且紧邻正文连续匹配至少 3 个字符、两边各有至少 2 个匹配字词，列为疑似。替换、识别多字、重复内容等单列。语种冲突、窗口过短、数字读法差异、连续匹配不足等列为证据不足。
- 未标注区间按时间戳和音频总长计算。另在紧邻标注的最多 5 秒内统计 20 ms 窗口最高 RMS，单位 dBFS。背景音、噪声也会有能量，未标注不等同于静音。结果只用于听审，不能据此直接裁剪。

## 输出

`pilot/` 和 `full/` 分别保存以下文件。可疑清单按输入行号去重，多个文件之间可能有交集。

| 文件 | 内容 |
|---|---|
| `report.md`、`summary.json` | 两端各自的判断、间隙分布、覆盖量、音轨、分语种统计与音量分档 |
| `suspects.jsonl` | 任一端疑似标注多字的录音，保留两端结果 |
| `review.jsonl` | 任一端待判断或证据不足 |
| `errors.jsonl` | 任一端读取、取窗或推理出错 |
| `examples.jsonl` | 少量分类示例 |
| `edges.sqlite3` | 同一清单的网站只读结果库，包含全部检查记录和筛选索引 |

工作目录的 `blocks/*.jsonl` 记录所有断点。每条含原清单行号 `line`、原路径 `audio`、两端 `edges` 及送模片段数 `clips`。每端保留标注锚点、实际送模区间、标注 `ref`、转录 `text`、疑似少识别的 `missing`、多识别的 `extra` 和原因。
