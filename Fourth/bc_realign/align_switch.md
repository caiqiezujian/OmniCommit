# 八卡按语种重标 B/C，四卡继续补语义切分

适用于八卡已有 `bc_parallel/snapshot` 和 `bc_parallel/first/phrases` 的双机任务。**保留原目录、原分片、四卡运行包和所有已落盘回答。无需重跑 split、27B 或 ASR。** 尚未完成双机交接时先看[双机命令](parallel.md#save)。

## 1. 八卡宿主机更新代码

以下八卡命令从宿主机执行，容器名为 `Subtitle_yb`。代码、模型、音频和数据目录在容器内须能按同一路径访问。

```bash
cd /data/yb/Code/OmniCommit &&
git switch main &&
git pull --ff-only origin main &&
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/align_switch.py first --help
```

默认使用下表路径。保留所有目录的位置、文件内容和修改时间，断点要核对输入指纹。

| 用途 | 路径 |
|---|---|
| 旧切分快照和已核验短语，只读 | `/data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel` |
| B/C 干声、旧标注和混音映射 | `/data/yb/Code/OmniCommit/Fourth/datasets/1224/timestamp_bc_clean` |
| 可选交叠清单 | `/data/yb/Code/OmniCommit/Fourth/datasets/1224/overlap_bc/index.tsv` |
| 全新的工作目录 | `/data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_switch` |
| Qwen | `/data/yb/models/Qwen3-ForcedAligner-0.6B` |
| 阿语、泰语等使用的 MMS | `/data/yb/models/mms-300m-1130-forced-aligner` |
| 四卡回传包 | `/data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_4gpu_done` |
| 最终合入的 A 和 ABC 索引 | `/data/yb/Code/OmniCommit/Fourth/datasets/1224/timestamp_abc` |

首次执行会用 32 个 CPU 进程扫描干声 B/C 清单，为每行写入一个 8 字节位置。索引建设期间 GPU 暂时空闲。试跑、首批和补跑共用该索引，稀疏行按等级、原行号和摘要校验。若原切分没有交叠索引，本次开始前新加的 `overlap_bc/index.tsv` 会单独与音频映射核对。启动后保持索引配置不变。

## 2. 八卡复跑 V3 同一批 1,024 行

```bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/align_switch.py first \
  --pilot-rows 1024 \
  --pilot-reference /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_v3 \
  --gpus 0,1,2,3,4,5,6,7 --workers 32 --shards 256 \
  --align-batch-size 192 --audio-budget-seconds 3840 \
  --batch-buffer 2 --prefetch-workers 4
```

`--pilot-reference` 要指向跑完同一组样本的 V3 根目录。没有完整 V3 且旧 `bc_parallel/first/align` 仍有断点时，可去掉这一行，从旧断点选前缀。两种试跑不要混在同一新目录。没有旧预测可对照时可直接执行第 3 步。

```bash
cd /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_switch/reports/pilot &&
cat comparison.md &&
cat latest.md &&
python3 - <<'PY'
import json
from itertools import islice
with open("preview.jsonl", encoding="utf-8") as f:
    for line in islice(f, 3):
        r = json.loads(line)
        print(r["merged_line"], r["audio"], r["switch_check"]["outcome"])
        for span in r["timestamps"]:
            print(f'{span["start_ms"]/1000:7.3f} – {span["end_ms"]/1000:7.3f}', span["backend"], span["text"])
PY
```

- `comparison.md` 列出 V3 最终通过数、其原生时间规则、这次完全重标数和含回退可用数。试跑取自旧分片前缀，只适合做同批比较。
- 同一干声用旧标注和新结果各执行一次 `recast_1s`，采用 short-open、300 ms 句中接续、换语种及短语音等待规则。`action_changes.jsonl` 最多记录 128 个动作变化或重铸异常样例。起点按所在秒，结尾按完成秒，只比较相同正文位置。动作变化和时间结构通过均不能证明声学准确率。
- `preview.jsonl` 最多 64 条带新时间的示例。`examples.jsonl` 按类别抽取。动作对照只在试跑执行，不会写训练集。重点试听短切换、交叠、整段回退和长等待样本。

## 3. 八卡启动首批全量

```bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/align_switch.py first \
  --reuse-from /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel \
  --root /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_switch \
  --prepared /data/yb/Code/OmniCommit/Fourth/datasets/1224/timestamp_bc_clean \
  --align-model /data/yb/models/Qwen3-ForcedAligner-0.6B \
  --ctc-model /data/yb/models/mms-300m-1130-forced-aligner \
  --gpus 0,1,2,3,4,5,6,7 --workers 32 --shards 256 \
  --align-batch-size 192 --audio-budget-seconds 3840 \
  --batch-buffer 2 --prefetch-workers 4 --report-every 10000
```

八卡各一个进程，每卡 4 线程预读。以上路径和参数都是默认值。去掉试跑参数时自动复用新试跑的已核验前缀。按 Ctrl+C 后重复相同的 `first` 命令就能续跑，最后一条未写完整的记录会重算。单卡 batch 192 是上限，另按最长音频补齐后的 3,840 秒预算组批。显存不足可降到 `--align-batch-size 128 --audio-budget-seconds 1920`，主机内存不足可改 `--batch-buffer 1`。

首批每 10,000 行更新报告，首次在 1,000 行。新开宿主机终端查看。

```bash
cat /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_switch/reports/first/latest.md
```

**可选**。首批完成后如需提前使用结果，可单独导出到 `bc_parallel_switch/first_export/timestamped.jsonl`。该文件不含 A 和四卡尚未补齐的行。最终 `finish` 会完整导出一次，提前导出的文件无需再拼接。

```bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/align_switch.py first --export
```

## 4. 四卡补跑结束后打包

已回传且核验成功可跳到第 6 步。四卡只需原有 `bc_remaining` 运行包。等待 `run_4gpu.py` 正常结束，有缺片或待重试时先[按原参数续跑](parallel.md#retry)。

```bash
cd /data/yb/bc_remaining &&
python3 -u runtime/bc_realign/resegment_share.py pack . /data/yb/bc_4gpu_done &&
cd /data/yb/bc_4gpu_done &&
sha256sum manifest.json inference.json verified.json packed.json answers/*.jsonl > SHA256SUMS
```

## 5. 八卡宿主机接收并校验

把 `root@四卡IP` 改成四卡机器实际的 SSH 用户和地址。手动复制整个目录也可以，校验命令相同。传输可以和八卡首批同时执行。

```bash
rsync -aP root@四卡IP:/data/yb/bc_4gpu_done/ \
  /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_4gpu_done/
```

```bash
cd /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_4gpu_done &&
sha256sum --quiet -c SHA256SUMS &&
echo '四卡回传校验通过'
```

## 6. 八卡补标并合并全量

首批和回传都完成后运行。只给补回的切分打时间戳，首批不重复计算。若原快照无待补行，则无需第 4、5 步。

```bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/align_switch.py finish \
  --returned /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_4gpu_done \
  --abc /data/yb/Code/OmniCommit/Fourth/datasets/1224/timestamp_abc \
  --gpus 0,1,2,3,4,5,6,7 --workers 32 --shards 256 \
  --align-batch-size 192 --audio-budget-seconds 3840 \
  --batch-buffer 2 --prefetch-workers 4 --report-every 10000
```

```bash
cd /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_switch &&
cat reports/all/latest.md &&
python3 -m json.tool --no-ensure-ascii final/summary.json
```

| 最终文件 | 用途 |
|---|---|
| `final/timestamped.jsonl` | 后续构建 SFT 的时间戳输入，A 原样合入，B/C 含可用新旧时间。原来加过背景音的换回对应训练音频，其他保持原路径 |
| `final/provenance.jsonl` | 逐条追踪 B/C 的原行号、干声和混音路径、窗口、尝试、时间来源、输出行号。首个短语编号从 1 起算 |
| `final/risks.jsonl` | 已收录但有风险的样本，如局部回退、交叠、弱定位、长片段或时间校正幅度大 |
| `final/pending.jsonl` 与 `final/pending_reasons.jsonl` | 无法安全复用或无法重建的原行及原因，另存复核，不直接进训练 |
| `final/summary.json` | ABC 分组、真实导出数量与 B/C 各处理结果的行数。`timestamped_rows + pending_rows` 等于输入 ABC 总数 |

## 边界策略

1. 保留 27B 的原文字序列及每个说话人、语种边界。单语通常整条对齐。多语按连续语种段处理，A → B → A 保留三个独立区间。同语种内普通换人仍保留标签。长音频按可定位区间分窗。
2. 优先使用当前 `synthesis.clips` 与实际录音匹配的帧位置，忽略缩短前的 `original_synthesis`。有可核验的分轨和裁剪位置时对交叠段分别取声。否则用当前干声和可用的旧 span 或父段粗定位，搜索窗口两侧各留 400 ms。只在缺少独立起点时参考上一段末尾并向前回看 400 ms。任何局部预测均加实际窗口起点。
3. 普通边界冲突时尝试在两侧原标注之间收窄窗口重新推理。不同说话人有交叠依据时可保留交叠，要求起点顺序合法。不会把两个相撞的时间强行对半。
4. 优先保留新时间。局部失败就查找能完整覆盖这段原文和标签的旧 span 或旧父段，连同原切分一起复用。无可用局部组合时，适用的非交叠 Qwen 录音再尝试一次整条对齐。无法恢复时核验整条原标注，语义切分失败行也可走整条复用。没有可靠时间和正文对应关系的保留待复核。
5. 输出来源区分 `qwen_new`、`ctc_new`、`original_span` 和 `original_segment`。整条保留原标注的记录在来源清单中显示为 `original`。已有旧长句可能导致连续 WAIT，建议分开查看复用量、超过 3 秒片段和 1 秒动作变化再决定训练配比。
