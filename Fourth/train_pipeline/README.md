# 1230 全量训练集构建

在 `Fourth` 下运行。使用已经应用换语种标点的全量清单、两批单人术语 TTS、原有去人声 WAV 和 **mix 前**的旧热词训练集。`1230/new_data` 已在主集中，按 `source_batch` 标记统计，不再单独追加。旧 train 只用于提取干预词。无模型推理，不改动输入 JSONL 或 WAV。

**更换第一批清单**　第一批默认读取 `datasets/1221/TTS.timestamps.jsonl`，原有 WAV 绝对路径不变。旧任务若未生成 `recipe.json`，直接按下面命令运行。已有断点会记住原来的输入路径。若路径不同，每步加 `--root datasets/1230/train_pipeline_tts` 从头构建，并相应替换下文查看结果的目录。无需删除旧任务。

如果所有输入均未变动，只升级干预词迁移逻辑，已经完成 clean 的任务可沿用原目录，执行第 2、5、6 步。新索引为 `index/hints_v2.sqlite3`，训练使用 `v2/final/`。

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
  --tts1 datasets/1221/TTS.timestamps.jsonl \
  --tts2 datasets/1224/merged.timestamps_v2.jsonl \
  --residual datasets/sft90_gspo10_1128/residual_20000/audio \
  --old-train datasets/1224/sft_entity/train.jsonl \
  --workers 32
~~~

先过滤两批正文中的保留尖括号，记录到 `prepare/tts_filtered.jsonl`。术语只去首尾空白，保留大小写、符号和内部空格。相同术语整组采用第二批，第一批独有和第二批全部合格录音保留。某个术语在第二批只剩无效行时保留第一批。音频相对路径仍以各自原始清单为基准。递归读取残差音频目录并检查 WAV 文件头。

### 2. 提取旧热词

~~~bash
python3 -u train_pipeline/run.py index
cat datasets/1230/train_pipeline/index/summary_v2.json
~~~

从旧 train 的 user 轮提取 `Entity Reference: …\n<audio>`，记录完整录音路径、各连续说话段的比对文本、词语出现的字符位置和旧提示区间。每组指一个旧提示轮，包括所有干扰词。旧 system 中提到词表不计为提示。SQLite 只索引含提示的录音，读取位置与索引在同一个事务提交。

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
cat datasets/1230/train_pipeline/v2/report.md
head -n 3 datasets/1230/train_pipeline/v2/migration.jsonl
~~~

所有行采用 `ENTITY_SPEAKER_DIGITS`。只迁移旧 user 的提示，保留新 assistant 的 WAIT、DIRECT、正文和说话人切换。历史翻译替换 `history_intervention` 不参与迁移。

1. 按完整 WAV 路径唯一匹配录音。分别拼接新旧 DIRECT 正文，遇到 SPK_CHANGE 重新起段，WAIT 不占字符。旧提示轮与一个词的任何部分重合时，记录完整词的位置。按原协议用英文逗号加空格分隔词表。
2. 在同一段内按正文位置找回词语。比较时忽略大小写、排版、常用停顿标点和部分带停顿的犹豫音，另验实际词形和边界，避免把 P2 对到 P20。全文一致或新版仅保留前缀时按字符区间定位重复词。正文有改动时核对左右上下文，重名时扩大范围，仍无法区分目标轮就跳过。出字时间差超过 2 秒也能迁移。
3. 同一词跨轮时只在首次出字轮放完整提示。不同词落到多轮时拆分原词表，多个词表落到同一轮时按原顺序合并去重。嵌套短词跟随最长词。原组中未在对应旧正文命中的项作为干扰词，按原顺序轮流分给各个成功目标轮，每项只分配一次。原组全部为干扰项或旧轮是 WAIT 时，只允许相同音频区间、切换段和相符回复的原位迁移。
4. 只有一部分真词能定位时仍迁移成功的部分。找不到的真词、被裁掉的真词不会再作为干扰词注入。跳过提示不影响保留对应的新录音。

例如旧第 8 轮一次输出「华为 Mate 60 Pro 和华为云」，词表为「华为 Mate 60 Pro, 华为云, 云盘」。新第 2 轮输出「华为」，第 3 轮 WAIT，第 4 轮「Mate 60 Pro 和」，第 5 轮「华为云」。第 2 轮会收到「华为 Mate 60 Pro, 云盘」，第 5 轮收到「华为云」，第 3、4 轮不重复注入。

`v2/migration.jsonl` 中 `moves` 每项对应一组旧提示。`new_turns` 列出所有目标轮，单目标时也保留 `new_turn`。轮号从 1 开始，均为 **mix 前**的轮次。`terms` 给出各命中词的比对位置（段内归一化字符区间，左闭右开）、首末轮和相对旧提示轮起点的偏移毫秒数。`split` 表示整组拆到多轮，`partial` 表示仅找回部分命中。`v2/unmatched_paths.jsonl` 另存路径缺失和重复。旧提示组迁移率包含部分成功和原位保留的干扰提示，逐词定位统计仅覆盖路径唯一匹配的录音。

抽查前 3 组拆分或部分迁移结果。

~~~bash
grep -m 3 -E '"status":"(split|partial)"' datasets/1230/train_pipeline/v2/migration.jsonl
~~~

### 6. 全局分层抽样、混合和预检

~~~bash
python3 -u train_pipeline/run.py mix
cat datasets/1230/train_pipeline/v2/report.md
cat datasets/1230/train_pipeline/v2/final/train.jsonl.preflight.json
~~~

按有效录音总数的 2% 向下取整，在可合并录音中按全 WAIT、普通、带提示三类分配名额，可选行不足时只取可选行。普通和全 WAIT 合并 2–8 秒，带提示上限 5 秒。保留尾部不足一秒的块、换人、短等待及补发轮。每行核查最终 Prompt、热词、协议、音频文件头、监督范围及切片连续性，不逐段解码。完成后一次发布 `v2/final/`。下表相对路径以 `datasets/1230/train_pipeline/v2/` 为基准。

| 文件 | 用途 |
|---|---|
| `final/train.jsonl` | 最终训练集 |
| `final/train.jsonl.tokens.txt`、`final/token.txt` | 训练 token 清单 |
| `final/origins.jsonl` | 逐行来源、TTS 批次、去尾、新批次标识。混合行的 mix_widths 按最终轮次列出各轮包含的原始块数 |
| `final/train.jsonl.preflight.json` | 训练预检及首个热词和普通样例的字节偏移 |
| `report.md`、`summary.json` | 分来源、清理、迁移和混合统计 |

### 6.1 向已完成的训练集追加独立静音

`all` 已包含去人声的 residual 数据。另有单独构建的静音清单时，在 `Fourth` 下执行一次下面的命令，无需重跑前六步。默认使用 `datasets/sft90_gspo10_1128/train.silence.1000ms.jsonl`，其他位置可用 `--silence` 指定。自定义过 `--root` 时继续使用相同的目录。

~~~bash
python3 -u train_pipeline/run.py append-silence --workers 32
cat datasets/1230/train_pipeline/v2/final_with_silence/report.md
~~~

结果在 `v2/final_with_silence/`。请为新 train、来源索引和追加的静音预留磁盘空间。脚本读取并原样复制 `v2/final/` 中的 train 和 origins，核对原 Prompt、行号和混合数量，保留第三批行号、干预、原有 Mix 和去尾范围。第三批单独导出后新增的提示仍需另行回填。

- 只接受 1 秒分块、全 WAIT、无干预的静音清单，检查音频头、边界和结束轮。追加行统一使用最新的 `ENTITY_SPEAKER_DIGITS`。按规范化后的完整音频路径去重，跳过的行写入 `duplicates.jsonl`。保留不同目录的同名录音。
- 以去重后合计录音数的 2% 向下取整，扣除已经混合的条数，只在新增静音里补齐。沿用原种子和 2–8 秒合并规则，不足一秒的尾块单独保留。可合并行不足时，报告会列出缺额。新增来源在 `origins.jsonl` 中标为 `silence`。
- 重跑同一条命令可续跑。静音预检或原文件复制中断时会重做准备，准备完成后按静音分片续写。完成后重复运行直接复用，输入有变动时停止，避免重复追加。

### 6.2 回填第三批干预词

先完成 6.1。保留之前 `export_new_data.sh` 导出的 `datasets/1230/train_pipeline/v2/new_data/mapping.jsonl` 即可，原始子集 train 可以已被加词版替换。只需把 `--input` 改成容器内第三批**完整的**加词后文件路径，包含这一批中未加词的录音。使用默认目录时运行

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u train_pipeline/run.py backfill \
  --input "/填写容器内加好干预词的第三批路径/train.jsonl" \
  --workers 32
cat datasets/1230/train_pipeline/v2/final_with_hints/report.md
~~~

- 脚本按 `mapping.jsonl` 的原始训练行号核对 `final_with_silence/origins.jsonl` 中的第三批来源、批内行号和 Mix 宽度。加词文件可以乱序，按完整音频路径一一匹配，并逐轮比较音频引用、角色、答案及结束标记。以本次实际导出的第三批为准，不追加录音。
- 只将音频 user 轮提供的有效 `Entity Reference: 词一, 词二\n<audio>` 写回同一轮。这里的 `\n` 表示换行。只提供 `<audio>` 时保留这一轮原有提示。沿用主集的最新 system 指令、音频、WAIT、DIRECT、说话人、去尾和全部 Mix。即使原先选中的 6–8 秒块现在有了热词，也保留原宽度。`summary.json` 的 `mix.quotas` 仍为抽样当时的分组。
- 32 进程检查第三批训练格式及音频头。未回填行原样复制，沿用之前的预检。核对整批覆盖，发现重复、缺失、分块或正文变化、无有效修改时停止发布。新预检更新带词行数、轮数、样例字节偏移及文件信息。原数据和缓存不动，请预留一份新 train 和索引的磁盘空间。
- 新目录 `v2/final_with_hints/` 包含 `train.jsonl`、`origins.jsonl`、`train.jsonl.preflight.json`、token 文件、`summary.json` 和 `report.md`。`backfill.jsonl` 记录第三批的输入行、子集行、原 train 行和修改的 user 轮。核对阶段中断后重新核对，写出阶段按断点恢复。输入未变化时重复运行原命令即可，不会重复注入。

### 7. 单独构建训练缓存

在已有 ms-swift 3.x 训练环境执行，确保模型和数据在相同绝对路径可读。这里使用 Hugging Face 基座。若训练基座不同，请修改 `--model`。

**已追加静音且已回填第三批的版本**用下面的命令构建新缓存。训练时选择 `datasets/1230/train_pipeline/v2/final_with_hints/train.cache`。下面的三种版本按需选一种。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u train_pipeline/run.py cache --with-hints --workers 32
cat datasets/1230/train_pipeline/v2/final_with_hints/train.cache/fourth_cache.json
~~~

**原始 final 版本**不含单独追加的静音和第三批回填。

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u train_pipeline/run.py cache \
  --model /data/shc/pretrained_models/Qwen3-Omni-30B-A3B-Instruct \
  --workers 32
cat datasets/1230/train_pipeline/v2/final/train.cache/fourth_cache.json
~~~

复用原缓存器，统计长度上限 4096，打乱种子 42。确认 rows、over_limit 和 entity_probe_verified。训练数据参数使用 `datasets/1230/train_pipeline/v2/final/train.cache`。请勿混入旧缓存或 1 秒分片的 turns 索引。

**含独立静音的版本**使用下面这条命令替代上面的缓存命令。它读取 `v2/final_with_silence/train.jsonl`，缓存写到同目录的 `train.cache`。原版缓存不包含新增录音。

~~~bash
python3 -u train_pipeline/run.py cache --with-silence --workers 32
~~~

## 训练期间只读统计输出 Token

在建缓存的环境里运行，使用 orjson 和 tokenizers。默认读取
~~~text
datasets/1230/train_pipeline/v2/final_with_hints/train.jsonl
~~~

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u train_pipeline/token_stats.py --workers 32
cat datasets/1230/train_pipeline/v2/token_stats/report.md
~~~

脚本从旁边的 train.cache/fourth_cache.json 获取 hf_model，检查来源路径、大小、修改时间、协议词表和行数。只用本地 tokenizer.json。若移动过文件或目录，可用 --model 指定建缓存时的 Hugging Face 模型目录。--train 和 --output-dir 可指定其他输入及独立输出目录。

每轮单独分词，保留空格。分母为 assistant 输出中受监督的正文（含标点）、WAIT、DIRECT 和全部 SPK_CHANGE。结束轮 WAIT 计入总数并单列。排除 ChatML 包装、用户热词、音频和历史干预中屏蔽的正文。原始 JSONL 按行全量统计，包含缓存中标为超长的行。

report.md 和 summary.json 列出四类占比、含切换的录音及轮次、紧跟 DIRECT 和轮内的切换次数。对总数 T 和切换标签数 C，只把切换权重调为 w 时，切换的权重份额为 wC / (T + (w − 1)C)。模拟不改训练参数，实际效果需看漏报和误报等验证指标。

脚本使用低 CPU 优先级，不打开音频或加载模型权重。与训练共用磁盘时，若训练数据加载变慢，可降低 --workers 或停止统计。

## 中断与恢复

构建期间不要改输入 JSONL、WAV 或目录结构。校验路径、大小和修改时间，未逐个计算 WAV 的哈希。准备阶段中断会重新准备，旧词表索引按事务续跑。build、clean、entities 默认每 2048 行一片，完成的分片会复用。口水词和提示只保存差异，最后写出时应用。mix 按已写完的有序分片和两个输出文件的偏移量恢复，未提交的尾部会被截掉。重跑原步骤或执行 `python3 -u train_pipeline/run.py all` 即可，进程数可改。cache 是独立步骤，完整缓存可复用，未完成的缓存按原缓存器重新生成。
