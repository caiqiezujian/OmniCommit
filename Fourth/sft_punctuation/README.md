# 换语种句号审查与全量 1 秒 SFT

## 只读检查 1230 清单可以复用多少 1221 句号判断

在宿主机运行以下命令。先校验旧文件并建立临时 SQLite 索引，再用 32 个 CPU 进程按字节分块扫描新清单。程序只写新目录，不读取 WAV、不加载模型、不重铸，也不修改输入。旧目录需保留 `plan.json`、`summary.json`、`candidates.jsonl`、`decisions.jsonl` 和 `failed.jsonl`，无需旧音频、旧主集或 GPU 断点。新目录已存在时指定其他输出目录。

~~~bash
cd /data/yb/Code/OmniCommit
git pull --ff-only origin main
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u sft_punctuation/audit_reuse.py \
  --timestamps datasets/1230/timestamp_final/timestamped.jsonl \
  --old-dir datasets/1221/punctuation_review \
  --output-dir datasets/1230/punctuation_reuse \
  --workers 32
head -n 32 Fourth/datasets/1230/punctuation_reuse/report.md
head -n 2 Fourth/datasets/1230/punctuation_reuse/unmatched.jsonl
~~~

统计范围限于新清单中仍存在的语种切换前普通句号。沿用原筛选规则，合并相邻同语种同说话人的正文再比对。新旧行号和时间可以变化。匹配要求完整音频路径、带标签的上下文、句号原字符、切点序号、方向和段内位置一致。去尾样本额外允许核实后的严格前缀，要求切点左右两段均完整保留。多个匹配的旧判断必须一致，包括实际替换字符。仅复用明确的 COMPLETE 和 INCOMPLETE，旧失败与 UNCERTAIN 分开列入待处理。

| 输出文件 | 内容 |
|---|---|
| `report.md`、`summary.json` | 可复用比例、整行与部分复用、去尾单列、原替换方案、待处理原因及各语种方向统计 |
| `reusable.jsonl` | 可复用切点及原判断和替换字符，全文匹配记为 `exact`，去尾前缀匹配记为 `trim_prefix` |
| `unmatched.jsonl` | 不能直接复用的切点及原因，包含新上下文，有唯一旧候选时也附旧上下文 |
| `scan_errors.jsonl` | 无法正常筛选的原始行号和错误，单独统计 |
| `examples.jsonl` | 每种匹配方式或待处理原因最多 3 个切点示例 |

两份切点清单按新清单行序输出。`source_line` 从 1 开始，`sha256` 对应新原始行，`old_lines` 是供比对的旧行号。部分可复用时一条录音会出现在两份清单内，各自的 `boundaries` 只列本组切点，`text` 保留全部编号以便查看上下文。两份清单的行数不能直接相加，也不要把其中一份直接当作旧版 `build` 的决策文件。

## 应用已匹配的句号判断

已有 `punctuation_reuse` 结果时直接执行这一步。默认读取上一步的 `summary.json`、`reusable.jsonl`、`unmatched.jsonl` 和匹配时的原始 `timestamp_final/timestamped.jsonl`，不需要旧推理目录、WAV 或 GPU。

~~~bash
cd /data/yb/Code/OmniCommit
git pull --ff-only origin main
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u sft_punctuation/apply_reuse.py --workers 32
cat Fourth/datasets/1230/timestamp_punctuated/report.md
~~~

每个切点单独处理。`COMPLETE` 保留原句号，`INCOMPLETE` 直接采用已选好的逗号或空串，未匹配处保持原样。同一条录音可以同时包含这三种情况。程序核对源行摘要、音频路径、正文、切点和匹配报告的数量，发现错配后停止，不发布半成品。

新目录 `datasets/1230/timestamp_punctuated/` 下的 `timestamped.jsonl` 是全量清单。只同步改动位置的助手文本、语义块和时间戳文本，行序、时间区间、说话人、语种、新批次标记和去尾标记均保留。原目录有 `trim_tail.jsonl` 时原样复制，训练仍须遵守 `edge_triage.keep_audio_ms`。如果删除会清空独立标注块，保留该点。若整行文本无法同步校验，保留原行。两种情况均记录到 `skipped.jsonl`，实际修改数量见 `report.md` 和 `summary.json`。重复运行可用 `--output-dir` 指定另一个新目录。

## 原 1221 全量构建流程

从已经合并、混音的全量主集开始。保留单语和多语原声，追加全部单人术语和旧去人声 WAV。无需重新 shorten、混音、去人声或切分 GSPO。脚本只读原始标注和音频。

## 运行顺序

在服务器的 `Fourth` 目录运行。数据处理需要 Python 和 `requirements-data.txt` 中的 soundfile。推理用已有的 Qwen vLLM 环境，Cache 用原来的 ms-swift 3.x 训练环境。两边需能访问同一份工作目录。

| 用途 | 默认位置 |
|---|---|
| 混音后的完整主集 | `/data/yb/Code/OmniCommit/Fourth/datasets/1221/timestamped.background.jsonl` |
| 单人术语 | `/data/data_process/yb/multilingual_asr/data/TTS-terms-2/timestamped.jsonl` |
| 去人声 WAV | `/data/yb/Code/OmniCommit/Fourth/datasets/sft90_gspo10_1128/residual_20000/audio` |
| 标点判断模型 | `/data/yb/models/Qwen3.8-27B` |
| Cache 的 Hugging Face 基座 | `/data/shc/pretrained_models/Qwen3-Omni-30B-A3B-Instruct` |
| 审查文件 | `datasets/1221/punctuation_review/` |
| 新训练集 | `datasets/1221/sft_full_v3/` |

可在 [run.py](run.py) 顶部改路径，或执行 `python3 sft_punctuation/run.py --help` 查看参数。CPU 并发默认 32，串行写入保持原顺序。

### 1. 筛选主集

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u sft_punctuation/run.py plan
head -n 2 datasets/1221/punctuation_review/candidates.jsonl
```

并行读取 JSONL，不读取 WAV。候选使用和重铸相同的规范化参考转录，保留说话人、语种、顺序和完整上下文。连续相同语种和说话人的小片段先拼起来。只要有换语种前的普通句号就审查，不要求间隔大于 2 秒，也不要求成功找到两条原始音频。遇到语种别名按原多语筛选器归一。未知语种不推断。扫描异常记在 `scan_errors.jsonl`，原始行仍会交给正常重铸流程检查。

### 2. 八卡离线审查

```bash
python3 -u sft_punctuation/run.py infer
cat datasets/1221/punctuation_review/inference.json
```

四组卡分别为 `0,1`、`2,3`、`4,5`、`6,7`，每组一个 TP=2 实例。每批最多 2048 条，组内最多并行调度 512 条，批次由可用的卡组领取。卡少时可运行 `python3 -u sft_punctuation/run.py infer --gpu-groups 0,1 2,3`。卡号使用容器内实际可见编号。

每条录音一次请求，将候选句号替换为 `[B1]`、`[B2]` 等。模型只返回判断，输出内容不能直接写进训练正文。编号不齐、重复、非法标签、截断等只重试一次，失败或文本超出上下文则保留该录音原标点。引擎异常会终止任务，修复后原命令重跑，复用已完整写入的批次。模型文件、Prompt、TP 或输入计划发生改变时使用新的 `--work-dir`。

### 3. 汇总判断、分配标点

```bash
python3 -u sft_punctuation/run.py decide
python3 -m json.tool datasets/1221/punctuation_review/summary.json
head -n 5 datasets/1221/punctuation_review/examples.jsonl
```

- `COMPLETE`、`UNCERTAIN` 保留原句号。失败的整行计入 `UNCERTAIN`，另存 `failed.jsonl`。
- 对全体 `INCOMPLETE` 位置按固定种子 42 无放回抽取 5% 删除，数量四舍五入到整数，其余改为前一语种的停顿标点。中文用 `，`，日语用 `、`，阿语等用 `،`，英语、韩语、俄语等用 `,`。
- 例如 `<zh><spk1>需要的是。<ko><spk2>맞아요.<de><spk3>Guten Tag.`，审查中文和韩语的句号。若前者不完整、后者完整，一种结果为 `<zh><spk1>需要的是，<ko><spk2>맞아요.<de><spk3>Guten Tag.`。德语末尾在下一步沿用原来的尾部规则。
- `decisions.jsonl` 保存每条候选的源行号、原行摘要、说话段内偏移、判断和实际替换。汇总按位置统计，`examples.jsonl` 可对照标记和判断，`failed.jsonl` 供检查失败原因。
- 调整比例时只需重跑 `python3 -u sft_punctuation/run.py decide --delete-percent 10 --seed 42`，然后用新的输出目录执行 `build`。无需再次运行 Qwen。重新分配会更新工作目录里的决策文件，保留已完成的推理批次。

### 4. 全量重铸

```bash
python3 -u sft_punctuation/run.py build
python3 -m json.tool datasets/1221/sft_full_v3/summary.json
head -n 5 datasets/1221/sft_full_v3/rejected.jsonl
python3 -u SFT-Scripts/check_sft.py datasets/1221/sft_full_v3/train.jsonl --rows 100
```

原始主集按行与决策匹配。校验主集、候选原行及标点位置，先由原来的解析器检查参考文本、时间戳和 spans，再同时修改内存中的参考文本和对应时间片。若发生文件错配则不发布最终训练文件。未入选行仍按旧规则构建。

主集延用有 spans 优先、换语种满足条件时等一轮、仅换人不主动等、同语种 300 ms 接续规则和 `short-open` 末尾规则。尾隙严格小于 1 秒时按标注截尾，并按旧规则处理最后一个普通句号。单人术语单独重铸，残差 WAV 全 WAIT。三类都用同一版原语转录指令。

`train.jsonl`、`turns.jsonl` 与 token 文件同时生成。审查阶段统计在 `punctuation_summary.json`，实际写入量看 `summary.json` 的 `sources.main.stats.switch_periods_to_comma` 与 `switch_periods_removed`。原重铸器拒绝的无效数据会在 `rejected.jsonl` 中列出来源和行号，因此两个阶段的统计可能不同。已有 SFT 输出受保护，若需重新构建，指定新的 `--output-dir`。

如需连续执行以上四步，可直接运行 `python3 -u sft_punctuation/run.py all`。执行到训练 JSONL 为止。已分步跑完后无需再运行 all。

### 可选步骤　用第二批单人 TTS 更新已构建的训练集

在 `Fourth/` 下运行。三个输入按顺序是上一步的训练集、第一批术语时间戳、第二批术语时间戳。`--output` 指定新的文件完整路径。第二批的文件名以实际存放位置为准。

```bash
python3 -u Data-Scripts/merge_tts_terms.py \
  /data/yb/Code/OmniCommit/Fourth/datasets/1221/sft_full_v3/train.jsonl \
  /data/data_process/yb/multilingual_asr/data/TTS-terms-2/timestamped.jsonl \
  /data/data_process/yb/multilingual_asr/data/entity_yb_tts/timestamped.jsonl \
  --output /data/yb/Code/OmniCommit/Fourth/datasets/1221/sft_full_v4/train.jsonl \
  --workers 32
```

- 第一批按 `术语` 和 `audio` 定位旧训练行。第二批用 `term` 匹配，去掉首尾空白，区分大小写、符号和内部空格。第一批独有的训练行照原样保留。若两批各有 2 条和 3 条 `SPDT`，合并后保留第二批的 3 条。第二批独有的录音也全部加入。
- 只重铸第二批，`text` 是全文，`split_text` 是分行文本。沿用单人 1 秒重铸、跨秒术语保护、300 ms 接续和 `short-open` 规则。第二批 WAV 必须可读。无需重新运行标点模型或全量构建。
- 有配套的 `turns.jsonl` 时逐行核对并同步输出，只替换来源为 `terms` 的行。单独提供训练文件时按完整音频路径定位，需确保第一批与其他来源没有共用同一路径。两批录音的文件名可以相同。
- 输出附带 token 文件和 `train.jsonl.merge.json` 统计。输入文件保持不变，若第二批有坏行会报告行号并停止，已有文件不会被覆盖。

使用新训练集时，下一步直接执行 `python3 -u sft_punctuation/run.py cache --output-dir /data/yb/Code/OmniCommit/Fourth/datasets/1221/sft_full_v4 --workers 32`。训练加载新目录的 `train.cache`。

### 5. 训练前 Cache

在原来的 ms-swift 3.x 训练环境执行。请先确认 ASR 基座与后续训练匹配。

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u sft_punctuation/run.py cache
cat datasets/1221/sft_full_v3/train.cache/fourth_cache.json
```

调用原 `SFT-Scripts/prepare_packing_cache.py`，默认 32 个进程、长度统计上限 4096、打乱种子 42。超过长度的行仍在缓存中，检查 `over_limit`。若训练集目录有变动，`cache` 要与 `build` 使用同一个 `--output-dir`。训练脚本的数据集参数改用 `/data/yb/Code/OmniCommit/Fourth/datasets/1221/sft_full_v3/train.cache`。脚本不自动启动训练。

## 本地回归

```bash
python3 -m pytest -q sft_punctuation/test_pipeline.py
```

用临时 WAV 和模拟 vLLM 输出检查流程、断点、失败回退和新旧标点规则。实际语义判断质量需要在服务器查看样例。
