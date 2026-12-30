# 中文单人录音与同名文本入库

输入可以是多层目录。每个 WAV 在自己所在的目录匹配一个同名的 `.txt` 或 `.text` 文件，文件名和扩展名忽略大小写。每个文本只放这条录音的实际转写。英文术语仍属于同一位说话人的中文正文。输出为独立的 `timestamped.jsonl`，可以在数据审查网站试听，也可以直接交给主集的 1 秒 recast。

## 1. 更新代码并设置路径

以下命令在宿主机的同一个 Bash 窗口中执行。修改前三个路径，三个目录要互相区分。建议为每一批指定新的工作目录。容器需要能以相同的绝对路径访问代码、模型和数据。整理需要 soundfile，切分使用之前的 vLLM，时间戳使用原有 qwen-asr、PyTorch、NumPy、soundfile 和 SciPy 环境。

~~~bash
cd /data/yb/Code/OmniCommit
git pull --ff-only origin main

SRC=/data/yb/new_speech/source
AUDIO=/data/yb/new_speech/wav
WORK=/data/yb/Code/OmniCommit/Fourth/datasets/paired_zh_v1
F=/data/yb/Code/OmniCommit/Fourth
SUB=(docker exec -it -w "$F" Subtitle_yb python3 -u)
QWEN=/data/yb/models/Qwen3.8-27B
ALIGN=/data/yb/models/Qwen3-ForcedAligner-0.6B
~~~

## 2. 先预览，再集中 WAV

~~~bash
"${SUB[@]}" paired_speech/run.py collect "$SRC" "$AUDIO" \
  --work-dir "$WORK" --mode plan --workers 32
head -n 2 "$WORK/collect_plan.jsonl"
head -n 10 "$WORK/collect_issues.jsonl"
~~~

默认预览只写计划和问题清单。空文本、保留尖括号、无法解码、未配对、音频头损坏、同名多份文本或目标已存在都会阻止整批移动。请先检查 `collect_issues.jsonl`。源文本默认是 UTF-8，可用 `--encoding gb18030` 指定其他编码，预览与正式执行保持一致。换行会拼回正文，两个英文字母或数字之间的换行替换为空格。原始文本文件保持不动。

确认路径和数量后执行正式移动。需要保留源 WAV 时，将 `move` 改为 `copy`，选择一种即可。

~~~bash
"${SUB[@]}" paired_speech/run.py collect "$SRC" "$AUDIO" \
  --work-dir "$WORK" --mode move --workers 32
head -n 1 "$WORK/pairs.jsonl"
~~~

跨目录重名会附加根据源相对路径生成的唯一后缀。所有 WAV 传输完成后，逐个核验目标内容再移除源 WAV。中断后保留 `collect_job.json` 和已经集中的 WAV，原命令续跑。不要在移动期间修改文本或录音。完成后 `pairs.jsonl` 记录 id、原始路径、实际音频路径、正文、时长和音频摘要。后续步骤读取这份清单。

## 3. Qwen 语义切分

复用之前的中文短意群提示词、示例、逐字校验、失败重试和断点。中文以 3～6 字的自然搭配为主，紧密搭配可略长。保留术语、数字、原有标点和重复词。模型只确定切点，最终短语从输入文本原样截取。模型看不到录音路径，切分结果还没有时间戳。

~~~bash
"${SUB[@]}" paired_speech/run.py segment --work-dir "$WORK" \
  --model "$QWEN" --gpus 0,1 --tp 2 --batch-size 128
cat "$WORK/segment_summary.json"
head -n 1 "$WORK/segmented.jsonl"
~~~

- 如果 Subtitle_yb 没有 vLLM，仅这一步切换到原来的 27B 推理环境。在 `Fourth` 下将命令开头的 `"${SUB[@]}"` 换成 `python3 -u` 即可。
- 如需先查看实际提示词，给切分命令加 `--prepare-only`，查看 `$WORK/qwen/prompt_preview.json` 及 `$WORK/qwen/inputs/000000.jsonl`，再去掉该选项运行。无需单独执行旧版 B/C 的 prepare 或 finish。
- 可选 `--terms-file /path/terms.txt` 指定不可切开的专有名词，每行一个，UTF-8 编码，放在输入目录外。只传递出现在对应正文中的术语。自动保护部分型号，例如 Ascend P2。预览、推理和续跑使用相同术语表。
- 每片最多 128 条。两卡为一组，需要多组时可传 `--gpus 0,1,2,3 --tp 2`。中断后重跑原命令会复用已写入的结果。默认额外重试两次，耗尽重试的录音写入 `segment_review.jsonl`。开始时间戳之前可加 `--retry-failed` 再跑失败项。

## 4. Qwen3-ForcedAligner 时间戳

~~~bash
"${SUB[@]}" paired_speech/run.py align --work-dir "$WORK" \
  --align-model "$ALIGN" --gpus 0,1 --batch-size 128
cat "$WORK/align_summary.json"
wc -l "$WORK"/{pairs,segment_review,segmented,align_review,timestamped}.jsonl
~~~

每张卡独立跑，可以只用 `--gpus 0`。该步骤只对已通过切分的录音做强制对齐，不生成新转录。对齐前核对 WAV 摘要。按完整录音计算每个短语的起止毫秒数，保留短语之间的停顿。输入为非 16 kHz 或多声道时，仅在内存中重采样或混为单声道。原音频不裁剪、不重编码。

短于 40 毫秒、超过 300 秒、无信号或时间结构不合法的录音写入 `align_review.jsonl`，不插值或均分时间。中断后原命令续跑，保留 `align_cache/`。两次计数关系如下。

~~~text
pairs 行数 = segmented 行数 + segment_review 行数
segmented 行数 = timestamped 行数 + align_review 行数
~~~

## 5. 试听和可选的 1 秒重铸

使用独立端口，查看原文短语、时间边界和 1 秒 WAIT/DIRECT 预览。容器需已开放对应端口或使用宿主机网络。

~~~bash
"${SUB[@]}" data_studio/run.py --jsonl "$WORK/timestamped.jsonl" \
  --state-dir "$WORK/studio" --host 0.0.0.0 --port 8878
~~~

在正式合入主集之前，也可以单独生成这批数据的训练行。使用空的输出目录。

~~~bash
"${SUB[@]}" Data-Scripts/recast_1s.py "$WORK/timestamped.jsonl" \
  --output-dir "$WORK/recast" --workers 32 --focused-prompt
cat "$WORK/recast/summary.json"
~~~

输出 `recast/train.1000ms.jsonl`、`turns.jsonl` 和 `rejected.jsonl`。沿用主集的短片段等待、short-open 末尾策略和 300 ms 接续规则。用于后续统一构建时，将这批通过抽查的 `timestamped.jsonl` 纳入主时间戳清单一次即可，避免再把本次独立生成的训练行追加一遍。
