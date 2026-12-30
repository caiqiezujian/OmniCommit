# 1230 全量训练集构建

在 `Fourth` 下运行。使用已经应用换语种标点的全量清单、两批单人术语 TTS、原有去人声 WAV 和 **mix 前**的旧热词训练集。沿用仓库的 1 秒重铸、口水词检查、分块及训练校验代码。无模型推理，不改动输入 JSONL 或 WAV。

## 运行

在宿主机更新代码并进入挂载了以上数据的容器。构建使用 Python 3.10+、orjson、soundfile，非 16 kHz 音频还需要 scipy。

~~~bash
cd /data/yb/Code/OmniCommit
git pull --ff-only origin main
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb bash
~~~

下面均在容器的 Fourth 目录执行。按默认路径一条命令完成构建和预检，或按下文分步执行。默认 32 进程，mix 比例固定为全量训练录音数的 2%，种子 42。请预留 1 秒基础分片和最终 train 两套数据的空间，另计索引、轮次信息、临时分片及后续缓存。

~~~bash
python3 -u train_pipeline/run.py all --workers 32
~~~

### 1. 准备输入

下面是默认路径，若完全一致可只运行 `python3 -u train_pipeline/run.py prepare`。输入位置仅首次指定。换一个任务时用 `--root` 指定新目录，后续每条命令使用同一个目录。

~~~bash
python3 -u train_pipeline/run.py prepare \
  --timestamps datasets/1230/timestamp_punctuated/timestamped.jsonl \
  --tts1 /data/data_process/yb/multilingual_asr/data/TTS-terms-2/timestamped.jsonl \
  --tts2 datasets/1224/merged.timestamps_v2.jsonl \
  --residual datasets/sft90_gspo10_1128/residual_20000/audio \
  --old-train datasets/1224/sft_entity/train.jsonl \
  --workers 32
~~~

先过滤两批正文中的保留尖括号，记录到 `prepare/tts_filtered.jsonl`。术语只去首尾空白，保留大小写、符号和内部空格。相同术语整组采用第二批，第一批独有和第二批全部合格录音保留。某个术语在第二批只剩无效行时保留第一批。音频相对路径仍以各自原始清单为基准。递归读取残差音频目录并检查 WAV 文件头。

### 2. 提取旧热词

~~~bash
python3 -u train_pipeline/run.py index
cat datasets/1230/train_pipeline/index/summary.json
~~~

从旧 train 的 user 轮提取 `Entity Reference: …\n<audio>`，同时记录完整录音路径、时间区间和用于比对的上下文。每组指一个旧提示轮，包括所有干扰词。旧 system 中提到词表不计为提示。SQLite 只索引含提示的录音，读取位置与索引在同一个事务提交。

### 3. 重铸 1 秒数据

~~~bash
python3 -u train_pipeline/run.py build
cat datasets/1230/train_pipeline/build/summary.json
~~~

主集沿用细粒度 spans、换语种等待、短片段等待、300 ms 接续和 short-open。去尾录音先按 `edge_triage.keep_audio_ms` 限制音频引用，后续不会拼回旧尾部。两批 TTS 都用单人术语调度。去人声 WAV 保留全长并生成全 WAIT。主集标注拒收行在 `rejected.jsonl`，WAV 不可读、TTS 或残差重铸失败时停止该分片。基础分片中的 train 和 turns 仅供后续步骤使用。

### 4. 识别可清理的口水词

~~~bash
python3 -u train_pipeline/run.py clean
cat datasets/1230/train_pipeline/clean/summary.json
head -n 3 datasets/1230/train_pipeline/filler_edits.jsonl
~~~

只处理主集，采用原保守规则检查呃、um、uh 等。上下文不明确、换人、等待及补发等受保护轮不改。安全删除后为空的独立犹豫轮转 WAIT，音频不动。保存逐轮改动清单，下一步按清理后的新答案匹配热词。两批 TTS 和残差不清理。此步同时统计同一路径在新数据中的出现次数。

### 5. 注入热词并看迁移率

~~~bash
python3 -u train_pipeline/run.py entities
cat datasets/1230/train_pipeline/report.md
head -n 3 datasets/1230/train_pipeline/migration.jsonl
~~~

所有行采用 `ENTITY_SPEAKER_DIGITS`。只迁移旧 user 的提示，保留新 assistant 的 WAIT、DIRECT、正文和说话人切换。历史翻译替换 `history_intervention` 不参与迁移。

1. 先核对完整 WAV 路径、切片起止时间、输入时长、切换段和对应回复。区分完全一致、标点空白差异及保守口水词差异。
2. 首轮不匹配时，只有在旧轮确实出现的词表项才可用于重新定位。限同一连续说话段，检查前后各最多 4 个上下文字符和新旧提交轮起点相差不超过 2 秒。词横跨新轮时放在首个出字片段。多组指向同一轮时按原顺序合并去重，保留干扰词。
3. 重复路径、目标不唯一、裁剪掉的区间、缺少可靠依据等仅跳过相应提示。原样保留的新录音仍参与训练。全路径不符时不按 WAV 文件名猜测。

`migration.jsonl` 记录每个成功定位到唯一录音的旧提示组的结果，`new_turn` 是 **mix 前**的轮次。未找到路径和重复路径另存 `unmatched_paths.jsonl`。迁移成功率以旧提示组数为分母，不等同于最终带热词的轮次占比。建议查看 `relocated`、`missing_audio`、`outside_cut`、`ambiguous` 等数量。

### 6. 全局分层抽样、混合和预检

~~~bash
python3 -u train_pipeline/run.py mix
cat datasets/1230/train_pipeline/report.md
cat datasets/1230/train_pipeline/final/train.jsonl.preflight.json
~~~

按有效录音总数的 2% 向下取整，在可合并录音中按全 WAIT、普通、带提示三类分配名额，可选行不足时只取可选行。普通和全 WAIT 合并 2–8 秒，带提示上限 5 秒。保留尾部不足一秒的块、换人、短等待及补发轮。每行核查最终 Prompt、热词、协议、音频文件头、监督范围及切片连续性，不逐段解码。完成后一次发布 `final/`。

| 文件 | 用途 |
|---|---|
| `final/train.jsonl` | 最终训练集 |
| `final/train.jsonl.tokens.txt`、`final/token.txt` | 训练 token 清单 |
| `final/origins.jsonl` | 逐行来源、TTS 批次、去尾、新批次标识。混合行的 mix_widths 按最终轮次列出各轮包含的原始块数 |
| `final/train.jsonl.preflight.json` | 训练预检及首个热词和普通样例的字节偏移 |
| `report.md`、`summary.json` | 分来源、清理、迁移和混合统计 |

### 7. 单独构建训练缓存

在已有 ms-swift 3.x 训练环境执行，确保模型和数据在相同绝对路径可读。这里使用 Hugging Face 基座。若训练基座不同，请修改 `--model`。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u train_pipeline/run.py cache \
  --model /data/shc/pretrained_models/Qwen3-Omni-30B-A3B-Instruct \
  --workers 32
cat datasets/1230/train_pipeline/final/train.cache/fourth_cache.json
~~~

复用原缓存器，统计长度上限 4096，打乱种子 42。确认 rows、over_limit 和 entity_probe_verified。训练数据参数使用 `datasets/1230/train_pipeline/final/train.cache`。请勿混入旧缓存或 1 秒分片的 turns 索引。

## 中断与恢复

构建期间不要改输入 JSONL、WAV 或目录结构。校验路径、大小和修改时间，未逐个计算 WAV 的哈希。准备阶段中断会重新准备，旧词表索引按事务续跑。build、clean、entities 默认每 2048 行一片，完成的分片会复用。口水词和提示只保存差异，最后写出时应用。mix 按已写完的有序分片和两个输出文件的偏移量恢复，未提交的尾部会被截掉。重跑原步骤或执行 `python3 -u train_pipeline/run.py all` 即可，进程数可改。cache 是独立步骤，完整缓存可复用，未完成的缓存按原缓存器重新生成。
