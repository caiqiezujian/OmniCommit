# B/C 八卡原生时间戳

适用于八卡已经生成 `bc_parallel/snapshot` 和 `bc_parallel/first/phrases`、四卡继续补跑语义切分的任务。以下命令在八卡宿主机执行，使用正在运行的 `Subtitle_yb` 容器。无需重新执行 `split`，也无需修改四卡任务。

## 1. 更新八卡代码

```bash
cd /data/yb/Code/OmniCommit &&
git switch main &&
git pull --ff-only origin main &&
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/align_only.py first --help
```

默认读取 `/data/yb/Code/OmniCommit/Fourth/datasets/1224` 下的 `bc_parallel` 和 `timestamp_bc_clean`。新工作目录是同级的 `bc_parallel_native`。原始任务、V2、V3 只读。所有路径均须在容器内可见。

## 2. 同一批 1,024 条试跑

如需与已完成的 V3 逐条对照，运行下面这条。没有跑过 V3 时可以跳到第 3 步。试跑只读 V3 保存的预测统计和样本范围，重新执行原生对齐，不调用 27B 或 ASR。

```bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/align_only.py first \
  --pilot-rows 1024 \
  --pilot-reference /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_v3
```

查看同批对照和带标签的短语。`preview.jsonl` 最多保存 64 条通过示例，音频字段是对齐时使用的干声。预览只用于检查，正式清单由第 3 或第 4 步导出。

```bash
cd /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_native/reports/pilot &&
cat comparison.md &&
python3 - <<'PY'
import json
from itertools import islice
with open("preview.jsonl", encoding="utf-8") as f:
    for line in islice(f, 3):
        row = json.loads(line)
        print(row["merged_line"], row["audio"])
        for stamp in row["timestamps"]:
            print(f'{stamp["start_ms"]/1000:7.3f} – {stamp["end_ms"]/1000:7.3f}', stamp["text"])
PY
```

对照时先扣除 `not_aligned` 里的源数据和语义切分异常。比较同批 V3 的原生时间规则与本次通过数。旧流程最终通过数另含 ASR、切换和时间修正检查。不同批次的计算顺序可能影响模型预测，不能将结构通过率视为真实时间精度。

## 3. 首批全量

```bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/align_only.py first
```

完整命令只需要 `first`。试跑的已核验前缀会自动复用，未完成时重复同一命令可续跑。默认八卡各一进程、每卡 4 线程预读。`--workers 32` 控制 CPU 关联与导出。每卡 `--align-batch-size 192` 是上限，`--audio-budget-seconds 3840` 按批中最长音频乘批量限制补齐成本，例如最长 60 秒时最多 64 条。CUDA OOM 会按时长档降批。出现宿主机内存紧张时可改用 `--batch-buffer 1`，显存紧张时可改用 `--align-batch-size 128 --audio-budget-seconds 1920`。同一目录保留模型、语料、分片数和路径配置。

容器中默认模型为 `/data/yb/models/Qwen3-ForcedAligner-0.6B` 和 `/data/yb/models/mms-300m-1130-forced-aligner`。沿用现有的 MMS 和 uroman 环境。Qwen 支持的普通录音按短语、按语种分词，共用一次整条推理，直接采用原生 `parse_timestamp`。每条短语使用首词开始和末词结束，短语内部允许零时长字词，录音末端最多容许 80 ms 量化溢出并裁回实际时长。遇到阿语、泰语等使用 MMS 的语种、多块重叠线索或超过 90 秒的录音时按独立窗口处理。旧时间只定位局部搜索窗口。保留原有语种和说话人映射，不根据 ASR 改写正文。

另开宿主机终端看进度。首份报告在 1,000 行后生成，之后每 10,000 行更新一次。

```bash
cat /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_native/reports/first/latest.md
```

**可选**，四卡还没结束时，若想先用已经完成的 B/C，在首批结束后执行下面的命令。也可以直接在第 3 步加 `--export`。它只生成 `bc_parallel_native/first_export/`，不含 A 和四卡待补的记录。若准备等最终合并再用，跳过本次导出可节省磁盘与读写。

```bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/align_only.py first --export
```

## 4. 四卡回传后，补标并按原顺序合并

沿用[双机文档第 5 步](parallel.md#return)的打包、回传与校验命令。八卡接收目录为 `/data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_4gpu_done`。四卡输出中有待重试行时先完成补跑。首批完整、回传校验完成后在八卡运行以下命令。

```bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u bc_realign/align_only.py finish
```

`finish` 复用首批，补标四卡送回的切分，再根据 `timestamp_abc/index.tsv`、`timestamp_abc/A.jsonl` 和 `timestamp_bc_clean/audio_map.jsonl` 恢复原始顺序。单次扫描重建 B/C，核对正文和标签，恢复训练使用的混音路径，原来未混音的保留原路径。A 原样保留。

```bash
cd /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_parallel_native &&
cat reports/all/latest.md &&
python3 -m json.tool --no-ensure-ascii final/summary.json
```

| 生成文件 | 内容 |
|---|---|
| `final/timestamped.jsonl` | A 加两批成功的 B/C，保留正文，每个新短语有对应的 `timestamps` 和 `spans`。供后续重铸使用 |
| `final/pending.jsonl` | 无法使用的原始 B/C 行，保留旧标注和原路径，单独复核 |
| `final/pending_reasons.jsonl` | 与 pending 同顺序，含原行号、路径和具体原因 |
| `final/risks.jsonl` | 已写进 timestamped 的 B/C 中需要重点检查的行，含时间校正、长短语和切换等信息 |
| `final/summary.json` | 实际写入数量、分组、异常原因与风险统计 |

`timestamped_rows + pending_rows` 等于本次范围内输入总数。风险清单和首批导出均与最终文件重叠，不要重复拼接。`turn_edits` 每项依次为从 1 开始的短语序号、原始结束毫秒、校正结束毫秒，只记跨 1 秒界线的变化。`over_3s`、`large_move` 和 `overlap_hint` 等提示保留在清单里。此步骤未做独立 ASR 核验，也未将长短语按字数平分或套用旧版 2 秒 SFT 筛选。
