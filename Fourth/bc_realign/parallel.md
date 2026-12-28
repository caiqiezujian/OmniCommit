# B/C 双机运行命令 · 八卡先标时间戳，四卡补语义切分

**分语种重标、保留真实交叠并在失败时复用旧标注，请看[分语种对齐和完整 Docker 命令](align_switch.md)。** 使用独立目录 `bc_parallel_switch`，已有双机快照可以直接复用。

**已有 27B 切分，想先得到带原说话人、语种和混音路径的时间戳时，使用[八卡原生对齐命令](align_only.md)。** 该入口不加载 ASR，四卡继续原任务。下文保留带 ASR 复听和 SFT 筛选的完整核验流程。

**八卡已经运行过旧版 `first` 且异常率很高时，直接到[第 9 节 · 原任务升级](#upgrade)。** 四卡继续原来的补跑，无需重新切分或执行 `split`。下方第 1～8 节适用于从两台切分机首次交接的任务。

适用于八卡主任务和四卡倒序分片都已有推理断点的情况。**第 2 步交接完成后，第 3、4 步并行执行。第 6 步只补标四卡新增成功的行。**

| 步骤 | 执行机器 | 操作 | 何时进入下一步 |
|---|---|---|---|
| [1](#save) | 四卡 | 停旧任务，保存已写盘结果 | 生成 `bc_4gpu_snapshot/SHA256SUMS` |
| [2](#split) | 八卡 | 拉取旧包、校验，再停旧任务，执行 `split` | 读交接报告，确认 `remaining` |
| [3](#first) | 八卡终端 1 | `first` 启动首批声学标注 | 启动后即可同时进行第 4 步 |
| [4](#retry) | 八卡终端 2 → 四卡 | 发送 `remaining`，四卡补跑未开始和待重试行 | 四卡补跑完成 |
| [5](#return) | 四卡 → 八卡终端 2 | 打包、回传、校验补跑结果 | 回传校验通过，且第 3 步完成 |
| [6](#finish) | 八卡 | `finish` 补标、合并、核验、恢复混音、筛选 | 查看主集和分流统计 |

[查看阶段报告](#reports) · [查找最终文件和断点续跑](#resume)

**执行前核对路径。** 三条 `rsync` 命令都在八卡执行，将 `root@四卡IP` 替换为实际 SSH 用户和地址。也可以手动复制对应的整个目录，再执行接收端校验。示例使用以下目录。

| 位置 | 示例路径 |
|---|---|
| 四卡旧推理包 | `/data/yb/bc_4gpu`，包含 `run_4gpu.py`、`inference.json` 和 `answers/` |
| 八卡仓库 | `/data/yb/Code/OmniCommit`，分支 `main` |
| 八卡旧推理目录 | `/data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_resegment_work_v3` |
| 八卡新工作目录 | `/data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel` |
| 八卡声学环境 | 已有 Docker 容器 `Subtitle_yb` 内的 `python3` |

**八卡命令都从宿主机发起。** 第 3、6、9 节的声学标注统一通过 `docker exec` 使用已有的 `Subtitle_yb` 容器。无需新建虚拟环境或重装 Qwen。第 2 步的 `split`、三次传输和查看报告仍在宿主机执行。四卡继续使用原来的 27B vLLM 环境。

各代码块按所在机器分开运行。出现报错先检查本步输出。保存两台机器的旧目录，新包使用独立目录。两机同名分片可能对应不同原片，不能直接互相覆盖 `answers/`。本流程无需再执行旧版 `merge`、`recover` 或 `run_timestamp_day.sh`。

<a id="save"></a>

## 1. 四卡 · 保存已有推理结果

旧四卡任务还在运行时，在原终端按一次 **Ctrl+C**，等进程退出。此时八卡可以继续推理。已停止的任务直接打包。

### 1.1 打包四卡旧断点

若四卡旧包在其他目录，只改第一行的 `cd`。使用原有 vLLM 环境。

```bash
cd /data/yb/bc_4gpu &&
python3 -u runtime/bc_realign/resegment_share.py pack \
  . \
  /data/yb/bc_4gpu_snapshot
```

旧任务只收集已经提交的 `answers/NNNNNN.jsonl`。推理中或仍为 `.tmp` 的内容尚未提交，交接时会按最后一份完整断点分配。若已经打过最后一份包，保留它，从 1.2 继续。

### 1.2 生成旧包传输校验清单

```bash
cd /data/yb/bc_4gpu_snapshot &&
sha256sum *.json answers/*.jsonl > SHA256SUMS
```

<a id="split"></a>

## 2. 八卡 · 核对两机结果并分出剩余任务

### 2.1 拉取四卡旧包并验证

```bash
rsync -aP \
  root@四卡IP:/data/yb/bc_4gpu_snapshot/ \
  /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_4gpu_snapshot/
```

```bash
cd /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_4gpu_snapshot &&
sha256sum --quiet -c SHA256SUMS &&
echo "四卡旧包校验通过"
```

**看到校验通过后**，在八卡旧推理终端按一次 **Ctrl+C**，等进程退出。无需等待分片号到达 `001759`。

### 2.2 更新八卡代码并检查输入

```bash
cd /data/yb/Code/OmniCommit &&
git switch main &&
git pull --ff-only origin main &&
git log -1 --oneline
```

```bash
cd /data/yb/Code/OmniCommit/Fourth &&
ls -lh bc_realign/parallel.py &&
ls -lh datasets/1224/bc_resegment_work_v3/ \
       datasets/1224/bc_4gpu_snapshot/ \
       datasets/1224/timestamp_bc_clean/ \
       datasets/1224/timestamp_abc/
```

如果旧八卡任务实际在 `bc_resegment_work_v2`，将上面的检查路径和下面的 `--work` 改成 v2。两版都存在时以旧 `infer` 命令使用的目录为准。主任务应覆盖全部 B/C，四卡旧包应来自该任务。

### 2.3 用 32 个进程逐行核对

```bash
cd /data/yb/Code/OmniCommit/Fourth &&
python3 -u bc_realign/parallel.py split \
  --work /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_resegment_work_v3 \
  --snapshot /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_4gpu_snapshot \
  --root /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel \
  --workers 32
```

`split` 只需成功执行一次。它会检查任务来源、模型校验记录、分片映射和切点，将结果写入 `bc_parallel/snapshot/`。

| 同一原始行的状态 | 处理 |
|---|---|
| 至少一方成功 | 首批直接复用，跳过四卡补跑 |
| 两边成功但切点不同 | 优先采用八卡切点，另一份保存在 `decisions` 的 `alternate` |
| 两边都未成功，仍有 `pending` | 四卡继承失败原因、尝试次数和已有的重试轮次 |
| 尚未开始的有效行 | 交给四卡 |
| 已耗尽重试且没有待重试结果，或原文异常 | 保留原行和原因，单列复核，不送入声学模型 |

### 2.4 查看交接报告和数量

```bash
cat /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel/snapshot/report.md
```

```bash
python3 - <<'PY'
import json

path = "/data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel/snapshot/summary.json"
with open(path, encoding="utf-8") as f:
    data = json.load(f)

c = data["counts"]
assert data["remaining"] == c["pending"] + c["unstarted"]
assert data["rows"] == c["ready"] + c["review"] + c["invalid_source"] + data["remaining"]
print("B/C 总行数", data["rows"])
print("首批可以标注", c["ready"])
print("四卡剩余任务 remaining", data["remaining"])
print(json.dumps(c, ensure_ascii=False, indent=2))
PY
```

- **`remaining > 0`** 时，同时执行第 3 步和第 4 步。
- **`remaining = 0`** 时，无需传补跑包。执行第 3 步，完成后直接到第 6 步。此时 `finish` 不读取 `--returned` 指向的目录。

<a id="first"></a>

## 3. 八卡终端 1 · 首批时间戳标注

### 3.1 检查八卡已有容器

在八卡宿主机运行，查看容器状态、挂载路径以及是否可写。

```bash
docker inspect -f '状态 {{.State.Status}}{{range .Mounts}}{{println}}{{.Source}} -> {{.Destination}} 可写 {{.RW}}{{end}}' Subtitle_yb
```

显示 `running` 时直接进入 3.2。仅当容器已停止时执行下面的启动命令。

```bash
docker start Subtitle_yb
```

确保容器能读取同一份仓库、模型、ABC 分级文件和干声清单，且能读写宿主机的 `bc_parallel`。清单里的 WAV 绝对路径也需要在容器内可读，包括仓库外的原声和 shorten 音频。建议保持宿主机和容器内的路径一致。若容器里的 Qwen 环境使用其他解释器，把下文 `Subtitle_yb` 后的 `python3` 统一换成该解释器的绝对路径。

### 3.2 在容器内检查八卡、模型和音频挂载

以下命令在第 2 步成功后运行。它检查导入、目录和交接快照，抽查 B、C 各一条录音，不加载模型权重。

```bash
docker exec -i -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb python3 - <<'PY'
import json
import os
import sys
from pathlib import Path
import torch
import soundfile
from scipy.signal import resample_poly
from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner
from transformers import Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor
from bc_realign import handoff, mms_fa

print("Python", sys.executable, "PyTorch", torch.__version__)
print("可见 GPU 数量", torch.cuda.device_count())
if not torch.cuda.is_available() or torch.cuda.device_count() < 8:
    raise SystemExit("容器内需要能看到 GPU 0 至 7，请检查 GPU 映射")

models = Path("/data/yb/models")
for name in ("Qwen3-ASR-1.7B", "Qwen3-ForcedAligner-0.6B"):
    if not (models / name / "config.json").is_file():
        raise SystemExit(f"容器内找不到 {models / name}/config.json")
if not mms_fa.vocabulary(models / "mms-300m-1130-forced-aligner"):
    raise SystemExit("请核对 MMS-300M 强制对齐模型目录和词表")
mms_fa.check_dependency()
from uroman import Uroman

base = Path("datasets/1224")
work = base / "bc_parallel"
prep = base / "timestamp_bc_clean"
print("交接快照行数", handoff.snapshot_info(work / "snapshot")["rows"])
if not os.access(work, os.W_OK):
    raise SystemExit(f"容器不能写入 {work.resolve()}")
for path in (prep / "audio_map.jsonl", base / "timestamp_abc/index.tsv", base / "timestamp_abc/A.jsonl"):
    if not path.is_file():
        raise SystemExit(f"缺少 {path.resolve()}")
summary = json.loads((prep / "summary.json").read_bytes())
root = Path(summary.get("original", str(prep / "unused"))).parent
for grade in "BC":
    with (prep / f"{grade}.jsonl").open("rb") as f:
        line = f.readline()
    if line:
        row = json.loads(line)
        path = root / (row.get("audios") or [row.get("audio")])[0]
        print(grade, path, soundfile.info(str(path)).duration, "秒")
print("容器抽查通过")
PY
```

仅当上面提示缺少 `uroman` 时，在已有容器内补装这一个包，再重跑 3.2。

```bash
docker exec Subtitle_yb python3 -m pip install uroman==1.3.1.1
```

本流程对阿语、泰语等使用 MMS 和 `uroman`。MMS 需要完整的 Hugging Face 模型目录。模型或干声目录与示例不同时，请同步修改 3.2、3.3 和 6.2。若抽查报 WAV 路径不可读，先核对挂载，避免整批出现 `audio_error`。

### 3.3 启动 first

```bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/parallel.py first \
  --root /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel \
  --prepared /data/yb/Code/OmniCommit/Fourth/datasets/1224/timestamp_bc_clean \
  --asr-model /data/yb/models/Qwen3-ASR-1.7B \
  --align-model /data/yb/models/Qwen3-ForcedAligner-0.6B \
  --ctc-model /data/yb/models/mms-300m-1130-forced-aligner \
  --gpus 0,1,2,3,4,5,6,7 \
  --workers 32 \
  --shards 256 \
  --asr-batch-size 64 \
  --align-batch-size 128 \
  --audio-budget-seconds 1920 \
  --batch-buffer 2 \
  --prefetch-workers 4 \
  --similarity 0.80 \
  --multilingual-global skip \
  --report-every 10000
```

八卡从 `timestamp_bc_clean` 读取 B/C、`audio_map.jsonl` 和 `summary.json`。做过 shorten 的录音按已恢复路径读取缩短后的干声。旧时间仅限定搜索范围。新时间来自实际音频对齐。

- 每卡 ASR 最高 64 条、Aligner 最高 128 段。每批按补齐后 1,920 秒音频预算限制，显存不足时沿用自动缩批策略。
- `--multilingual-global skip` 跳过多语整段参考识别。逐段 ASR、换语种前后文字和可疑间隙检查仍执行。单语录音仍核验整段。
- 初次运行前若已有 `datasets/1224/overlap_bc/index.tsv`，会自动核对其中的 `original_line`、`line`、`grade`、`grade_line`。未提供时报告单列旧时间戳的交叠线索。首次启动后保持这份索引的有无和内容不变。

**另开八卡终端 2，立即进行第 4 步。** 首批运行过程中可按第 7 节查看质量报告。

<a id="retry"></a>

## 4. 八卡终端 2 和四卡 · 发送剩余任务并补跑

### 4.1 八卡终端 2 发送新包

保留八卡的 `snapshot/remaining` 原件。四卡目标目录使用本次任务的独立目录。包内含推理代码、文本、分片、校验和重试记录，模型权重和音频无需随包复制。

```bash
rsync -aP \
  /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel/snapshot/remaining/ \
  root@四卡IP:/data/yb/bc_remaining/
```

### 4.2 四卡检查新包

```bash
cd /data/yb/bc_remaining &&
ls -lh &&
python3 - <<'PY'
import json

with open("manifest.json", encoding="utf-8") as f:
    data = json.load(f)
assert data["share"]["kind"] == "remaining"
print("剩余数据量", data["rows"])
print("总分片数量", len(data["parts"]))
print("待重试数据量", data["share"]["pending"])
print("模型配置", data["share"]["policy"])
PY
```

这里的总行数应等于 2.4 的 `remaining`。发现不一致时先检查复制的目录。

### 4.3 四卡启动 27B 补跑

使用四卡原有的 vLLM 环境和同一套模型权重。在新目录运行随包携带的入口，TP 和重试预算自动继承。原任务 TP=2 时，4 张卡分为两组。

```bash
cd /data/yb/bc_remaining &&
python3 -u run_4gpu.py \
  --model /data/yb/models/Qwen3.8-27B \
  --gpus 0,1,2,3 \
  --gpu-memory 0.78 \
  --batch-size 256 \
  --queue-size 1024
```

`0.78` 是针对一张 80 GB 卡另有约 13 GB 显存被占用时的起始设置。启动前可用 `nvidia-smi` 查看实际占用，按可用显存调整。启动时先校验输入、模型及分词器，再运行推理。

### 4.4 四卡另开终端查看进度

首次启动写出 `inference.json` 后执行。

```bash
cd /data/yb/bc_remaining &&
python3 -u runtime/bc_realign/resegment_share.py status .
```

<a id="return"></a>

## 5. 四卡和八卡终端 2 · 回传补跑结果

### 5.1 四卡打包并生成校验清单

等待第 4 步推理完成。新包的 `pack` 会检查所有分片，仍有待重试行或缺片时先续跑 4.3。

```bash
cd /data/yb/bc_remaining &&
python3 -u runtime/bc_realign/resegment_share.py pack \
  . \
  /data/yb/bc_4gpu_done
```

```bash
cd /data/yb/bc_4gpu_done &&
sha256sum manifest.json inference.json verified.json packed.json answers/*.jsonl > SHA256SUMS
```

### 5.2 八卡终端 2 拉取补跑结果并校验

```bash
rsync -aP \
  root@四卡IP:/data/yb/bc_4gpu_done/ \
  /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_4gpu_done/
```

```bash
cd /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_4gpu_done &&
sha256sum --quiet -c SHA256SUMS &&
echo "四卡补跑结果校验通过"
```

回传可以在首批声学标注运行时完成。`finish` 需等 `first` 正常结束并释放工作目录锁。

<a id="finish"></a>

## 6. 八卡 · 补打时间戳并完成全量核验

### 6.1 检查首批完成标记

```bash
test -f /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel/first/complete.json &&
echo "首批时间戳已完成"
```

若没有看到完成提示，检查第 3 步的终端。中断时重新运行 3.3。

### 6.2 启动 finish

仍在八卡宿主机执行。使用与 3.3 相同的容器、模型和目录。若有补跑任务，确保回传的 `bc_4gpu_done` 在容器内可读。

```bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/parallel.py finish \
  --root /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel \
  --prepared /data/yb/Code/OmniCommit/Fourth/datasets/1224/timestamp_bc_clean \
  --returned /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_4gpu_done \
  --abc /data/yb/Code/OmniCommit/Fourth/datasets/1224/timestamp_abc \
  --asr-model /data/yb/models/Qwen3-ASR-1.7B \
  --align-model /data/yb/models/Qwen3-ForcedAligner-0.6B \
  --ctc-model /data/yb/models/mms-300m-1130-forced-aligner \
  --gpus 0,1,2,3,4,5,6,7 \
  --workers 32 \
  --shards 256 \
  --asr-batch-size 64 \
  --align-batch-size 128 \
  --audio-budget-seconds 1920 \
  --batch-buffer 2 \
  --prefetch-workers 4 \
  --similarity 0.80 \
  --multilingual-global skip \
  --max-span-ms 2000 \
  --report-every 10000
```

`finish` 复用首批完整断点，给补跑成功的录音打时间戳。随后按 B/C 组内行号合流，核对原文摘要、切点、声学记录和总行数，恢复语种、说话人、原始顺序和混音路径，最后执行 SFT 筛选。

`--max-span-ms 2000` 是最终筛选的最细标注时长上限。上面的命令将结构合格的 A 类单独保存。若决定把它们合入主集，可在首次执行 `finish` 时增加 `--include-a`。

<a id="reports"></a>

## 7. 八卡 · 运行中查看质量报告

### 7.1 首批报告、统计、样例和历史快照

每批先在 1,000 行出预览，随后每 10,000 行保留累计 MD 和 JSON，结束时更新剩余行。批次不足 1,000 行时看结束汇总。终端会打印当前声学阶段的速度和预计剩余时间。

```bash
cat /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel/reports/first/latest.md
```

```bash
python3 -m json.tool --no-ensure-ascii \
  /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel/reports/first/latest.json
```

```bash
head -n 1 /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel/reports/first/examples.jsonl \
  | python3 -m json.tool --no-ensure-ascii
```

```bash
ls -lh /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel/reports/first/
```

`examples.jsonl` 按类别保留样例。`audio` 是干声路径，`original_line` 是原始行，`search_ms` 是旧搜索区间，`new_ms` 是本轮对齐得到的起止时间。失败例保留原因和可用的局部识别结果。

### 7.2 补跑批质量

有四卡补跑任务且第 6 步已生成阶段报告时执行。

```bash
cat /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel/reports/rest/latest.md
```

### 7.3 两批合计、重标核验和最终筛选

```bash
cat /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel/reports/all/latest.md
cat /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel/realigned/report.md
cat /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel/screened/report.md
python3 -m json.tool --no-ensure-ascii \
  /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel/screened/summary.json
```

声学通过率以进入声学检查的行为分母。切分和源数据异常单列，多语录音计入涉及的每种语言。阶段结果按写盘顺序累计，适合早期检查。最终主集数量以 `screened/summary.json` 为准。

<a id="resume"></a>

## 8. 查找最终文件和断点续跑

所有路径均位于 `/data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel/`。

| 文件 | 用途 |
|---|---|
| `snapshot/report.md`、`snapshot/summary.json` | 两机交接结果、冲突和剩余数量 |
| `first/align/`、`rest/align/` | 首批及补跑批的声学断点。无剩余行时没有第二批 |
| `realigned/B.jsonl`、`realigned/C.jsonl` | 保留全部 B/C 原位置，失败行仍含旧标注，配合 `status.jsonl` 查看 |
| `realigned/word_timestamps.jsonl`、`realigned/review/` | 字词证据和分原因复核记录 |
| **`screened/timestamped.jsonl`** | **本次通过筛选、已恢复混音路径的 B/C 时间戳主集** |
| `screened/structural_only.jsonl` | 单列通过结构检查的 A |
| `screened/pending.jsonl` | 原文、切分、声学或重建失败的完整行 |
| `screened/review.jsonl` | SFT 附加筛选拦下的完整行 |
| `screened/review_reasons.jsonl` | 与 `review.jsonl` 逐行对应的原因 |

### 8.1 核对 A、B、C 每组的最终去向

```bash
python3 - <<'PY'
import json

path = "/data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel/screened/summary.json"
with open(path, encoding="utf-8") as f:
    data = json.load(f)

for grade in "ABC":
    total = data["counts"][grade]
    parts = [data[k][grade] for k in ("published", "structural_only", "pending", "review")]
    assert total == sum(parts), (grade, total, parts)
    print(grade, "原始", total, "主集", parts[0], "仅结构检查", parts[1],
          "待复核", parts[2], "筛选复核", parts[3])
print("A/B/C 分流总数核对通过")
PY
```

### 8.2 中断后从哪里继续

| 情况 | 恢复操作 |
|---|---|
| 传输中断或校验未通过 | 重跑对应的 `rsync`，再校验。旧包和新包分开存放 |
| `split` 已成功 | 保留整个 `snapshot`，从第 3、4 步继续 |
| 四卡补跑中断 | 在 `/data/yb/bc_remaining` 重跑 4.3，复用最新正式断点 |
| 八卡首批中断 | 重跑 3.3，完整分片跳过，未完成分片从最后一条完整记录继续 |
| 八卡补标或核验中断 | 重跑 6.2，已完成的首批声学结果直接复用 |
| 提示 `pack` 输出目录已存在 | 若是同一份完整包，继续校验和传输。若旧任务又有新进度，另选新目录重新打包，并同步更新传输和接收路径 |

续跑期间保留两机旧断点、八卡快照、补跑回传包、干声、ABC 原文件和模型。不要替换已绑定的文件。GPU 编号、预读线程、批量上限和 CPU 进程数可调整，输入版本、分片规划、模型和标注策略应保持一致。

本流程结束于时间戳清单。1 秒重铸、干预、混合分块、缓存和训练另行执行。

<a id="upgrade"></a>

## 9. 八卡已停、四卡仍在补跑时，升级旧任务

**以下命令在八卡宿主机执行。** 试跑、全量标注和回传补标都使用已有的 `Subtitle_yb` 容器内的 `python3`。四卡保持运行，八卡无需重跑 `split`。保留整个 `bc_parallel` 旧目录，第一批直接读取旧的 `snapshot` 和 `first/phrases`，旧的 `first/align` 只用于比较。新结果写入同级的 `bc_parallel_v2`。

### 9.1 八卡更新代码，核对容器和旧断点

```bash
cd /data/yb/Code/OmniCommit &&
git switch main &&
git pull --ff-only origin main &&
docker inspect -f '状态 {{.State.Status}}{{range .Mounts}}{{println}}{{.Source}} -> {{.Destination}} 可写 {{.RW}}{{end}}' Subtitle_yb
```

若容器已停止，先执行 `docker start Subtitle_yb`。确认容器和宿主机共享同一份仓库、模型、干声以及 `datasets/1224` 目录，容器可以在该目录下写入 `bc_parallel_v2`。旧计划记录了绝对路径，请保持路径一致。首次在容器中标注可按[第 3.2 节](#first)检查八卡、依赖和 WAV 挂载。

```bash
docker exec -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  ls -lh datasets/1224/bc_parallel/snapshot/summary.json \
         datasets/1224/bc_parallel/first/phrases/index.json \
         datasets/1224/bc_parallel/first/plan.json &&
docker exec -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 bc_realign/parallel.py first --help
```

帮助中应有 `--reuse-from` 和 `--pilot-rows`。下列命令使用与首轮相同的默认配置。干声目录是 `datasets/1224/timestamp_bc_clean`。三套模型分别在 `/data/yb/models/` 下的 `Qwen3-ASR-1.7B`、`Qwen3-ForcedAligner-0.6B` 和 `mms-300m-1130-forced-aligner`。每个等级 256 片，ASR 和 Aligner 批量上限 64 和 128，音频预算 1,920 秒，缓冲 2，预读 4，ASR 相似度 0.80，多语整段识别 `skip`，每 10,000 行报告一次。原任务若改过路径或参数，请在试跑、首批和补标时同步指定。

### 9.2 用旧断点里的同一批录音做对照

```bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/parallel.py first \
  --reuse-from /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel \
  --root /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_v2 \
  --gpus 0,1,2,3,4,5,6,7 --workers 32 --pilot-rows 1024
```

程序选择旧分片里已写完的完整行，按原文摘要和合并行号核对。八片各至少有 128 行时共对照 1,024 行。它们与之前按写盘顺序统计的首 1,000 行可能不同。旧断点不足时以报告的实际数量为准。试跑结束后自动退出，不会进入全量。中断后可重跑完全相同的命令。

```bash
cd /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_v2/reports/pilot &&
cat comparison.md latest.md
```

先比较同一批的声学通过数、`alignment_failed`、`switch_error`、`switch_edge` 和长短语分布。`comparison.json` 中的 `regressed_merged_lines` 列出原通过现失败的行号。报告的异常原因可重叠。若通过率依然很低或换语种边界出现明显问题，先保留结果，跳到 9.6 做同批对照，暂停 9.3 的全量命令。

抽查一条校正后通过的样例，用 `raw` 对照 `applied_ms`。时间均为整条音频上的毫秒，`unit` 从该说话段的 1 开始。

```bash
docker exec -i -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb python3 - <<'PY'
import json
path = "/data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_v2/reports/pilot/examples.jsonl"
with open(path, encoding="utf-8") as stream:
    for line in stream:
        row = json.loads(line)
        if row["category"] == "timing_adjusted":
            print(row["merged_line"], row["audio"])
            for run in row["runs"]:
                if run.get("timing"):
                    print(run["lang"], run["speaker"], run["first_unit"])
                    print(json.dumps(run["timing"][:3], ensure_ascii=False, indent=2))
                    break
            break
    else:
        print("本批没有校正后通过的样例，请查看 latest.md")
PY
```

### 9.3 八卡继续全量

去掉 `--pilot-rows`。试跑已核对的新结果作为分片前缀续用。旧声学异常不会直接带入新任务。

```bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/parallel.py first \
  --reuse-from /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel \
  --root /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_v2 \
  --gpus 0,1,2,3,4,5,6,7 --workers 32
```

在另一个终端查看首批进度。

```bash
cat /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_v2/reports/first/latest.md
```

### 9.4 四卡回传后补标、合并、筛选

四卡补跑结束后仍按[第 5 节](#return)打包、回传和校验。确认 9.3 完成后执行下面的命令。不要再用 6.2 的旧输出路径。

```bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/parallel.py finish \
  --reuse-from /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel \
  --root /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_v2 \
  --returned /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_4gpu_done \
  --abc /data/yb/Code/OmniCommit/Fourth/datasets/1224/timestamp_abc \
  --gpus 0,1,2,3,4,5,6,7 --workers 32
```

```bash
cd /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_v2 &&
cat reports/all/latest.md realigned/report.md screened/report.md &&
ls -lh screened/timestamped.jsonl
```

第 8 节列出的结果和复核文件都在新目录中，交接快照仍留在旧目录。核对总数时将 8.1 的路径改成 `bc_parallel_v2/screened/summary.json`。

### 9.5 新的时间校正规则

- 双机流程的 `first` 与 `finish` 默认使用相同的 `qwen_phrase_v2` 策略。先核对字词是否逐个短语覆盖原文。干净结果保持原样。MMS 和旧版独立标注入口沿用严格检查。
- 仅对有异常的 Qwen 短语调用当前安装版本的 `fix_timestamp`。单个端点移动上限 160 ms，仅采纳已有时间点。相邻短语同一说话段内重叠不超过 80 ms 时，可将后一短语的起点移到前一短语终点。每个短语的结束时间保持不变。
- 连续最多两个零时长字词可以和同一短语内距离不超过 160 ms 的有时长字词合并。不跨短语借字，不跨换人、换语种边界修补。不按字数均分时间。
- 越界、严重倒退、整段缺少有效时间、需要插值的情况仍会被拦下。多段录音沿用原有扩大窗口重试及局部 ASR、切换边界和间隔检查。重建与 SFT 筛选继续要求最终时间严格有效。

### 9.6 V2 试跑后，用同一批录音测试整条对齐

在八卡宿主机更新代码，继续使用 `Subtitle_yb`。保留 `bc_parallel` 的快照与已核验短语、`bc_parallel_v2` 的试跑结果以及四卡的补跑包。无需重新切分。`--pilot-reference` 按 V2 的试跑计划和已写完的分片确定录音及对照数据，`--reuse-from` 仍指向最初持有短语的目录。只向独立的 `bc_parallel_v3` 写入。

```bash
cd /data/yb/Code/OmniCommit &&
git switch main &&
git pull --ff-only origin main
```

```bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/parallel.py first \
  --reuse-from /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel \
  --pilot-reference /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_v2 \
  --root /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_v3 \
  --alignment-policy qwen_bounded_v3 \
  --gpus 0,1,2,3,4,5,6,7 --workers 32 \
  --asr-batch-size 64 --align-batch-size 128 --audio-budget-seconds 1920 \
  --pilot-rows 1024
```

```bash
cd /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_v3/reports/pilot &&
cat comparison.md latest.md
```

这一命令只跑试验，处理完即退出。检查 `comparison.md` 里的参照目录和旧版数字是否和 9.2 的新版结果一致。按实际进入声学检查的行数计算通过率，切分或源数据异常单列。统计分为三层。

1. **整条对齐。** 对不超过 90 秒、说话段按顺序排列且所有语言均支持 Qwen 的多段录音，逐短语按各自语言分词，只送一次整条音频。依原切点和词数回填说话人及语种。命中 overlap 索引、标有疑似交叠、旧说话段时间交叉或依赖 MMS 的录音继续分窗。未提供索引时只能依赖记录中已有的交叠线索。
2. **旧 TTS 时间检查。** 另用同一次整条预测模拟旧脚本的原生 `fix_timestamp`、字词时间和短语首尾检查。单个字词允许零时长，结尾允许最多 80 ms 越界并裁回，短语必须有正时长。报告记录移动幅度和 1 秒提交轮改变。这个数字只反映时间结构，不能代替声学复核。旧脚本面向中文单人 TTS，试验使用 B/C 原语种及原短语。
3. **最终声学检查。** 校正仍限同一归属和短语。只有孤立相邻的两个正时长词，起点有序、终点递增、重叠超过 160 ms、合计区间不超过 1 秒且不会掩盖首词滞留时，才可保留共同的观测区间。原值保存在 `timing.raw`。整条对齐结果偏离原段范围超过 1.6 秒会触发局部复核。局部 ASR、语种、句首尾和间隙继续检查。一段不合格时只重试可疑段，Qwen 重试窗口尽量止于相邻说话段的旧提示边界，绝不用提示时间填充预测。换人和换语种之间不合并字词。

`comparison.json` 的 `regressed_merged_lines` 记录原来通过、这次失败的录音。`examples.jsonl` 中可按 `native_valid_but_rejected`、`native_changed_commit`、`joint_error`、`shared_interval_passed` 和 `bounded_retry_passed` 抽查。先核对短切换、交叠、时间校正和退化样例。若整条对齐本身大量报错，先查看 `joint_check.error`。真实音质与边界准确性需要抽听。

当试验质量确认可以继续时，首批命令同时移除 `--pilot-reference` 和 `--pilot-rows`，保留 `--reuse-from`、`--root` 和 `--alignment-policy qwen_bounded_v3`。续跑可复用新试验断点。后续 `finish` 同样使用 V3 目录和策略，四卡回传路径保持不变。不可在同一工作目录内切换策略。

测吞吐时另外选独立目录和足够多的源录音，避免复用断点或只测到模型启动。建议先在同一批录音上比较 `64 / 128 / 1920` 和 `96 / 192 / 2880`，三个值依次为 ASR 上限、Aligner 上限和填充后音频秒数预算。八卡宿主机可另开终端查看利用率。

```bash
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 2
```
