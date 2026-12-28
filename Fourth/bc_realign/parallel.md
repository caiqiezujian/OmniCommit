# 八卡先打时间戳，四卡补完剩余切分

适合已经从八卡主任务导出过一包倒序分片，且两边已经写出部分结果的场景。沿用原始 B/C 行号、切点和重试预算。无需重新 prepare、recover 或重跑旧的 merge、run_timestamp_day.sh。

| 顺序 | 四卡机器 | 八卡机器 |
|---|---|---|
| 1 | 停旧切分，打包已写盘结果 | 旧切分可继续，等四卡旧包传到 |
| 2 | 等待新任务 | 停旧切分，执行 split 冻结两机结果 |
| 3 | 接收 remaining，补跑切分 | 执行 first，立刻开始首批时间戳 |
| 4 | 补跑完成后打包回传 | 等首批和补跑都完成再执行 finish |

## 1. 四卡保存旧结果

示例假设旧四卡导出包在 `/data/yb/bc_4gpu`。如果路径不同，进入实际包含 `run_4gpu.py` 的目录。在推理终端按一次 Ctrl+C，等子进程退出，再执行以下命令。保留原目录。

```bash
cd /data/yb/bc_4gpu
python3 -u runtime/bc_realign/resegment_share.py pack . /data/yb/bc_4gpu_snapshot
cd /data/yb/bc_4gpu_snapshot
sha256sum manifest.json inference.json verified.json answers/*.jsonl > SHA256SUMS
```

将整个 `bc_4gpu_snapshot` 复制到八卡的 `/data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_4gpu_snapshot`。旧版 pack 允许未完成任务打包。校验清单用于区分原本缺片与传输漏片。若已另存一份最后的结果包，直接在那个包里生成校验清单即可。

两边只接收完整提交的 `answers/NNNNNN.jsonl`。尚在显存中、只写到 `.tmp` 的结果没有提交，相应行会按最后一份正式断点补跑。两台机器的同名文件可能对应不同原片，不能直接覆盖。

## 2. 八卡冻结两边的已提交断点

先核对传输，成功后再停八卡旧切分并等待子进程退出。

```bash
cd /data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_4gpu_snapshot
sha256sum --quiet -c SHA256SUMS
```

```bash
cd /data/yb/Code/OmniCommit
git pull --ff-only origin main
cd Fourth
python3 -u bc_realign/parallel.py split --workers 32
cat datasets/1224/bc_parallel/snapshot/report.md
```

默认查找 `datasets/1224/bc_resegment_work_v3`，缺少清单时选 v2。若推理使用了其他目录，在 split 后加 `--work /实际八卡工作目录 --snapshot /四卡旧结果包`。只有完整 B/C 主任务可以参与交接。运行时会检查锁、原分片映射、模型校验记录和切分规则。

- 任一方成功，直接复用。两方都成功时采用八卡切点，若结果有差异，另一份写入 `decisions` 的 `alternate`。
- 两方都没成功且仍有 `pending`，四卡接着之前的错误原因和轮次重试。未开始的有效行也一起打包。
- 两边都无待重试机会的最终失败、原文异常，保留旧行和原因，进入待复核文件。它们不送进声学模型。
- 汇总满足 总行数 = 首批成功 + 已耗尽重试 + 原文异常 + 待重试 + 未开始。新目录只在核验完整后出现。

只执行一次 split。复制 `datasets/1224/bc_parallel/snapshot/remaining` 到四卡的 `/data/yb/bc_remaining`，八卡本地也要保留它。包内自带运行代码、文本、分片和重试记录，无需复制音频或模型。若报告的四卡补跑行数是 0，则跳过第 4 步，仍执行 first 和 finish。

## 3. 八卡立即开始首批时间戳

本步和第 4 步可以同时执行。默认使用 `datasets/1224/timestamp_bc_clean` 的 B/C、`audio_map.jsonl` 和 `summary.json`。若此前做过 shorten，就用恢复目录里已缩短的干声。切换边界按原说话人和语种恢复，旧标注只用于限定声学搜索范围。通过切分的行才读取音频。

首次创建声学环境时执行下列安装命令。已有可用环境时跳过。

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3.11 -m venv /data/yb/vens/bc_align
/data/yb/vens/bc_align/bin/python -m pip install -r bc_realign/requirements-align.txt
```

```bash
cd /data/yb/Code/OmniCommit/Fourth
/data/yb/vens/bc_align/bin/python -c 'import torch, qwen_asr, soundfile, scipy, uroman; print(torch.__version__, torch.cuda.device_count())'
/data/yb/vens/bc_align/bin/python -u bc_realign/parallel.py first \
  --gpus 0,1,2,3,4,5,6,7 --workers 32 --report-every 10000
```

| 默认项 | 值 |
|---|---|
| `--asr-model` | `/data/yb/models/Qwen3-ASR-1.7B` |
| `--align-model` | `/data/yb/models/Qwen3-ForcedAligner-0.6B` |
| `--ctc-model` | `/data/yb/models/mms-300m-1130-forced-aligner` |
| `--multilingual-global skip` | 多语录音保留局部 ASR、边界及可疑间隙检查，跳过整段参考 ASR |
| `--asr-batch-size 64 --align-batch-size 128` | 每卡上限，沿用原有显存不足自动缩批 |
| `--audio-budget-seconds 1920 --prefetch-workers 4` | 每批按补齐后音频秒数控制，每卡预读 4 线程 |
| `--prepared`、`--abc` | `datasets/1224/timestamp_bc_clean`、`datasets/1224/timestamp_abc` |
| `--overlap-index` | 如存在则读取 `datasets/1224/overlap_bc/index.tsv`，可缺省 |

自定义模型或输入路径时，同样的参数也要传给 finish。使用 MMS 时需要完整的 Hugging Face 格式目录和 uroman。原有声学环境如果只缺 uroman，可单独安装 `uroman==1.3.1.1`。模型与输入配置会锁定，GPU 编号、预读线程、批量上限和 CPU 进程数可调整。

### 运行中查看首批质量

```bash
cd /data/yb/Code/OmniCommit/Fourth
cat datasets/1224/bc_parallel/reports/first/latest.md
head -n 1 datasets/1224/bc_parallel/reports/first/examples.jsonl | python3 -m json.tool --no-ensure-ascii
```

- 每批先在 1,000 行出预览，随后每 10,000 行保存一份累计 MD 和 JSON。报告只读已写入完整行，结束时更新尾批。声学吞吐和 ETA 由原推理终端打印。
- `examples.jsonl` 按类别保留样例。`audio` 是干声路径，`original_line` 是原始行，`search_ms` 是旧定位，`new_ms` 才是首末对齐字词给出的新时间。失败例会保留原因及可用的局部识别结果。
- 录音先按切分异常和进入声学检查两类统计。声学通过率以实际进入声学检查的行为分母，完整录音的最终可用率还要看重建和筛选。每个语种分别统计涉及该语种的录音。
- Overlap 精确组使用按原始物理行排序的 TSV，至少含 `original_line`、`line`、`grade`、`grade_line`，只含 B/C 行。未提供时单列旧时间戳交叠线索。换语种后短片段按旧定位和短文本分别观察。阶段数据随写盘顺序变化，不能当作随机抽样。

## 4. 四卡运行新包并回传

必须在刚复制的 `bc_remaining` 内启动。模型内容须与原任务相同。原任务 TP=2 时，四卡分两组。示例按一张 80 GB 卡另占约 13 GB 的情况，先给 vLLM 设 0.78 的比例。按实测调整，显存比例不保证一定能启动。

```bash
cd /data/yb/bc_remaining
python3 -u run_4gpu.py \
  --model /data/yb/models/Qwen3.8-27B \
  --gpus 0,1,2,3 --gpu-memory 0.78 --batch-size 256 --queue-size 1024
python3 -u runtime/bc_realign/resegment_share.py pack . /data/yb/bc_4gpu_done
```

新包 pack 遇到缺片或待重试行会拒绝生成。将整个 `/data/yb/bc_4gpu_done` 复制到八卡的 `/data/yb/Code/OmniCommit/Fourth/datasets/1224/bc_4gpu_done`。只需回传结果包。

## 5. 八卡补标、核验、恢复混音

```bash
cd /data/yb/Code/OmniCommit/Fourth
/data/yb/vens/bc_align/bin/python -u bc_realign/parallel.py finish \
  --gpus 0,1,2,3,4,5,6,7 --workers 32 --report-every 10000
cat datasets/1224/bc_parallel/reports/all/latest.md
cat datasets/1224/bc_parallel/realigned/report.md
cat datasets/1224/bc_parallel/screened/summary.json
```

finish 核查首批完成标记和回传包，只给补跑成功的新行打时间戳。合流按 B/C 组内行号逐行核对原文摘要、切点、声学记录和全量行数，再用原始 ABC 索引恢复顺序及混音路径。

| `datasets/1224/bc_parallel/` 下的文件 | 用途 |
|---|---|
| `reports/rest/latest.md`、`reports/all/latest.md` | 补跑批、两批合计的声学统计 |
| `realigned/B.jsonl`、`realigned/C.jsonl` | 含所有 B/C 原位置。未通过行仍有旧标注，查看 `status.jsonl` 区分 |
| `realigned/word_timestamps.jsonl`、`realigned/review/` | 声学证据及分原因复核文件 |
| `screened/timestamped.jsonl` | 最终选中的时间戳主集，已恢复混音路径，供后续重铸 |
| `screened/structural_only.jsonl` | 默认单列仅通过结构检查的 A。首次 finish 加 `--include-a` 可并入主集 |
| `screened/pending.jsonl` | 原文、切分、声学或重建失败的完整行 |
| `screened/review.jsonl`、`screened/review_reasons.jsonl` | 额外 SFT 质量筛选拦下的行及原因 |

### 断点与文件保留

- 四卡补跑、八卡 first 或 finish 中断就重跑同一命令。四卡以本地最新提交断点优先。声学任务复用完整分片和 `.partial` 中已写完的行，截断不完整的尾行。
- 交接后保留两机旧目录、八卡交接快照、核对后的回传包、干声和 ABC 原文件。不要移动或替换已经绑定的文件。新阶段的输出不写回原推理目录。
- 若首批或补跑提前结束，检查日志。错误模型、漏传、错序或内容改变会阻止合流发布。未通过的录音不补造时间戳。
