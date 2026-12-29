# 用 Qwen3-ASR 复核零间隔语种切换

只检查 [Data Studio](../data_studio/README.md) 导出的 `zero_switches.jsonl`。一行对应一个换语种点。左右转录相互独立，模型只接收音频，不提供原文、邻句或指定语种。不会写回 WAV、时间戳、训练集或网站数据库。只加载本地 Qwen3-ASR。

## 八卡服务器

在宿主机更新代码，进入已有容器。

```bash
cd /data/yb/Code/OmniCommit
git switch main
git pull --ff-only origin main
docker exec -it Subtitle_yb bash
```

以下都在容器中执行。请使用上一次审听的同一份全量时间戳。只需沿用已有的 Qwen 环境，缺少 orjson 时可执行 `python3 -m pip install orjson`。

```bash
cd /data/yb/Code/OmniCommit/Fourth
D=$PWD/datasets/1224
Z=$D/timestamp_audit/zero_asr
ls -lh "$D/timestamp_audit/zero_switches.jsonl" "$D/bc_parallel_switch/final/timestamped.jsonl" /data/yb/models/Qwen3-ASR-1.7B/config.json
python3 -c 'import orjson, soundfile, scipy, torch; from qwen_asr import Qwen3ASRModel; print("可见 GPU 数", torch.cuda.device_count())'
```

### 1. 分散试跑至多 1,024 个位置

```bash
python3 -u zero_asr/run.py --pilot
cat "$Z/pilot/report.md"
```

默认路径和参数见下方。第一次会顺序读取全量时间戳来找对应行，只解析命中行。准备阶段不占 GPU，完整关联后缓存任务。试跑按文件位置分散抽取最多八组，每组至多 128 处。同一录音的两个切换点分别计数。先检查实际读取的干声、混音回退数量及未完成原因。

```bash
python3 - "$Z/pilot/examples.jsonl" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    seen = set()
    for line in f:
        x = json.loads(line)
        k = x["category"]
        if k in seen:
            continue
        seen.add(k)
        print(k, "原行", x["line"], "切点", x["cut_ms"], "ms", x["track"], x.get("reasons", []))
        for name in ("left", "right"):
            a = x[name]
            print(name, a["lang"], "标注", a["ref"], "识别", a.get("text", "未取得转录"))
        print(x.get("detail", ""), x.get("warning", ""), "支持方向的偏移", x.get("supporting_offsets_ms", []))
PY
```

### 2. 跑剩余位置

```bash
python3 -u zero_asr/run.py
cat "$Z/full/report.md"
```

可以直接全量运行。也可以显式指定同一套默认参数。更换路径时请对试跑和全量用同一套参数。

```bash
python3 -u zero_asr/run.py \
  --events "$D/timestamp_audit/zero_switches.jsonl" \
  --timestamps "$D/bc_parallel_switch/final/timestamped.jsonl" \
  --output-dir "$Z" \
  --asr-model /data/yb/models/Qwen3-ASR-1.7B \
  --gpus 0,1,2,3,4,5,6,7 \
  --workers 32 --batch-size 128 --audio-budget-seconds 768 \
  --max-new-tokens 256 --shift-ms 320
```

- `--events` 默认读 `datasets/1224/timestamp_audit/zero_switches.jsonl`。`--timestamps` 优先取同目录审听 `summary.json` 的 `input`，否则用上述全量路径。网站的 `left_text/right_text` 可能只有 120 字符，播放区间只用于试听，均不能代替原始标注。没有完整时间戳时无法恢复完整对照文本。
- 如音频使用相对路径，`--audio-root` 默认沿用对应 `first/plan.json` 中的根目录，缺失时取时间戳所在目录。默认 `--output-dir` 是清单旁的 `zero_asr`。首次使用空目录。
- 每个 GPU 进程独立加载模型，默认每卡四个音频读取线程，动态领取分片。`--batch-size` 计算转录片段数。一处原位检查需要两段音频，每个移位方向再用两段。按音频时长组批，CUDA OOM 时缩小对应时长档批量。速度、进度和预计剩余时间按新完成的切换位置计算。
- 每组写完原子保存。中断后原命令续跑，试跑和全量共享分片。允许调整卡号、批量和预读线程。输入文件、根目录、模型、生成上限或移位量发生变化请另指定输出目录。输入清单和权重按路径、大小和修改时间识别，不扫描每条 WAV 的变化。读取失败也会记录到完成分片，修复挂载或更换 WAV 后请使用新目录。
- `--prepare-only` 只生成任务，`--report-only` 从已完成的目标分片重新汇总，均不加载模型。`--shift-ms 0` 关闭移位。若希望单独检查原位，请用新目录。

## 筛选方法

1. 通过 `line` 和 `index` 关联原始标注，复核路径、短语编号、语种、边界及审听摘要。优先使用 `spans`，没有时使用父段。同一行允许多个切换点，严格要求相邻不同语种且左右端点相等。乱序、重复、错配会停止运行。
2. 分别向外选取同语种、同说话人的完整短语，尽量达到 3 秒，扩展不超过 6 秒。遇到下一次切换、片段交叠或间隔超过 1 秒就停。紧贴切点的单段可保留到 12 秒。过长、一侧不足 80 ms、第三段跨过切点等情况单列。用采样点切开后再各自重采样，避免切点两侧混入对方的采样。
3. 有 `clean_audio` 时优先用时长匹配的干声，容差 1 ms。若主轨未挂载，须用已记录的审听时长核对干声。干声缺失或错长时回退主轨并记录 `warning`。没有干声映射的主轨记作 `source`，不推测其是否已混音。等长不能保证两个文件内容完全相同。
4. 对照左侧最后几个字词和右侧最初几个字词，归一化大小写、标点、全半角与十进制数字。区分完整单词，中文等逐字符比较。忽略单纯的句号差异。若左侧缺失的末尾恰好成为右侧多出的开头，优先怀疑切早，反向则怀疑切晚。
5. 仅当边界有差异、两侧有可核对文字且证据没有明显歧义时，尝试在原切点前后各 320 ms 重新独立转录，两端外边界不动。位移后任意侧短于 240 ms 则跳过该方向。缺词恢复且对侧稳定支持对应方向。如果减短音频也能恢复缺词，保留为冲突待判。
6. 一侧不足 400 ms、只有一个有效字符、空转录、归一化字符相似度低于 0.55 或差异涉及数字等单列为证据不足。只出现语种判断不同也不定为切早或切晚。阈值用于挑选候选，未经过这批音频的人工校准。

## 查看结果

试跑和全量分别在 `pilot/` 和 `full/` 下写出以下文件。

| 文件 | 内容 |
|---|---|
| `report.md`、`summary.json` | 按位置和原始行分别计数，按方向、音轨、原因及已有停顿线索统计。JSON 另含 A/B/C 分组 |
| `suspects.jsonl` | 优先复核的疑似切早、切晚位置，保留原位识别和移位证据 |
| `suspect_rows.jsonl` | 对应原始时间戳完整行，按原文件行号去重，可用 Data Studio 的 `--jsonl` 打开 |
| `review.jsonl` | 模型和标注有差异但方向不明、证据冲突或不足 |
| `pause_clues.jsonl` | 未见明显文字边界差异，原审听切点有至少 80 ms 低能量或合成帧有正间隔 |
| `errors.jsonl` | 窗口无效、音频不可读或原位转录失败 |
| `all.jsonl`、`examples.jsonl` | 每个切换点一行，以及每类最多 10 个样例 |

`line` 指向全量时间戳行号，`index` 指向该行在网站上的切换点编号，均从 1 开始。打开筛选后的子集时行号会重新编号。`audio` 是当前标注的音频路径，`path` 是实际识别音轨。`left/right` 内 `ref` 为原文，`text` 为盲转录，`lang` 为标注语种，`language` 为模型返回语种。`edges` 记录边缘多字、缺字及整体匹配度。`probe_asr` 按毫秒偏移保存左右识别，正值表示后移。移位证据不能直接用来改时间戳。所有候选都保留在原数据中。

## 本地测试

```bash
python3 -m pytest -q zero_asr/tests
```

测试使用合成 WAV 和模拟的转录接口，覆盖跨语种、读音轨、回退、复核、失败隔离、多进程及断点。真实语音质量和 GPU 性能请用容器试跑评估。
