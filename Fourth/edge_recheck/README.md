# 首尾 ITN 预筛与末尾复跑

使用已完成的全量 [edge_asr](../edge_asr/README.md) 结果。只生成处理清单，保留原始 WAV、时间戳、训练数据和首轮复核库。0 ms 换语种审查为另一批任务，本流程不合并它的排除名单。

## 运行

在八卡宿主机打开已有容器。

~~~bash
cd /data/yb/Code/OmniCommit
git pull --ff-only origin main
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb bash
~~~

在容器内执行。使用首轮相同的模型和依赖，不需要额外安装数字转换库。

~~~bash
python3 -u edge_recheck/run.py all
cat datasets/1224/timestamp_audit/edge_recheck/report/report.md
~~~

也可以分开执行，便于确认实际复跑量。首步和末步不加载模型。

~~~bash
python3 -u edge_recheck/run.py prepare --workers 32
python3 -u edge_recheck/run.py infer --gpus 0,1,2,3,4,5,6,7 \
  --workers 32 --batch-size 1024 --audio-budget-seconds 3072 \
  --asr-model /data/yb/models/Qwen3-ASR-1.7B
python3 -u edge_recheck/run.py report --workers 32
~~~

默认从 datasets/1224/timestamp_audit/edge_asr 读取 edge_inputs.json、plan.json 和 full/edges.sqlite3。原始时间戳和稀疏干声映射的路径由首轮记录提供，需保持相同挂载。另选目录请在各步都提供 --edges-dir 和 --output-dir。输出目录须独立于首轮目录。

预筛用 32 个进程分段读取全量首轮库，按行号、音频路径关联原始数据，不读取 WAV。推理每卡一个模型，32 个预读线程分配给所有卡。每卡 1024 是上限，实际按补齐音频时长预算分批，显存不足会拆小批量。默认每 1024 条复跑任务原子保存一片。中断后重复原命令，可调整卡号、批量、秒数预算和并发。预筛中断需重做预筛。预筛完成和复跑完成的分片均可复用，包括记录下来的音频或识别失败。替换音频、修改取窗或短音频阈值、换模型时另选输出目录。程序不逐个校验 WAV 内容变化。

## 如何判定

1. 候选为首轮任一端 suspect，以及 review 或 uncertain 中有数字差异线索且有转录、无语种冲突的端点。检查首轮差异字段和外侧 24 字符内的数字串，覆盖因数字表达不同而没能建立匹配的情形。首轮其他待定和失败记录保持原状态，未参与本轮的录音不计作已通过。
2. 对候选两侧的标注和识别文本分别做比较用的归一化。中英文支持常见数字、年月日、小数、百分比及金额，其他语言覆盖部分常用读法和 Unicode 数字。区分正负、数字值与单位。数字规则覆盖有限。首轮标记 partial_ref 时允许参考文本内侧超出识别窗口。ITN 不改写训练文字。
3. 首轮开头疑似多字且归一化后仍不匹配，优先建议整条排除。仅有开头数字疑点而无法消解时单列复核。其余末尾未消解者按首轮记录的音轨时长分流，≤ 5000 ms 直接建议排除，超过才送模。可用 --short-ms 调整。
4. 按末段结束时间向前取约 8 秒完整语义块（--context-ms 8000），仅包含同语种、同说话人的连续尾段。前缘最多留 160 ms，后缘取到 WAV 结尾或标注结束后 1 秒，以较早者为限。优先读取与主轨时长相差不超过 1 ms 的干声，失败时使用原清单音轨并记下原因。模型只接收音频。
5. 归一化后按字或词做局部序列对齐。中间少量增删替换可以容忍，末尾即使只少一个字也单独核对。只有两次识别在同一位置缺失相同尾部、前文有足够匹配时，才依据缺失范围建议去尾或整条排除。若拟保留的上一块没有被听到或结尾不稳定，单列待复核。识别语种冲突、数字冲突、重复或取窗失败也单列。交叠、末块混合、窗口不完整不自动裁切。两次同模型识别相符仍可能误判。
6. 去尾单位为最后一个外层 timestamps 块（有整数 index 时先排序），包含其全部 spans。保留时长用最早外层起点到保留段结束的标注跨度计算，少于 3000 ms 或没有可留块时建议整条排除。--min-keep-ms 可在 report 阶段调整，无需重跑模型。

## 输出

默认目录 datasets/1224/timestamp_audit/edge_recheck。预筛的 screened.jsonl 保存直接判定，jobs.jsonl 只含复跑任务，blocks/ 保留二次转录。最终 report/ 内有 report.md、summary.json 和四份互斥、按原始行号排序的 JSONL。

| 文件 | 内容 |
|---|---|
| keep.jsonl | 候选中建议完整保留的录音，不能直接作为全量训练清单 |
| drop.jsonl | 建议整条排除 |
| trim_tail.jsonl | 建议仅移除最后一个语义块。trim.keep_blocks 为保留块数，trim.keep_audio_ms 为从 0 起、右端不含的训练音频区间，单位毫秒 |
| review.jsonl | 仍需复核，包括读取和模型失败 |

每条建议含原始时间戳行号 line、audio、原始行摘要 source_sha256、ITN 对照及判定原因。复跑项另存 second 和 alignment。后续构建训练数据时需要同时应用保留区间和保留块数，并重新做 1 秒 recast。本流程不会直接修改任何训练集。

## 离线统计待复核录音中的数字差异

在八卡服务器宿主机执行以下命令。已保存的两轮识别结果足够完成统计，不读取 WAV、不调用模型，也不改变三类清单。

~~~bash
cd /data/yb/Code/OmniCommit
git pull --ff-only origin main
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u edge_recheck/number_audit.py --workers 32 --examples 3
~~~

默认优先读取 `datasets/1224/triage/review.jsonl` 和同目录的汇总，按原行号、音频、原因关联 `datasets/1224/timestamp_audit/edge_recheck/report` 中的识别证据。若尚未导出，脚本按网站三分类规则临时建立索引，使用同一批首尾、0 ms 结果和全量时间戳，排除已过滤的录音并纳入无法安全去尾的录音。网站的手动标记不参与自动分类。使用其他目录时可传 `--audit-dir` 和 `--triage-dir`。仅需查看首尾复核报告本身时才用 `--edge-only`，其统计范围与网站不同。

每个原始行号只计一次。开头数字疑点取首轮开头，其余优先取末尾复跑。各轮的标注与 ASR 取自相同窗口。复跑失败单列。逐块 ITN 和保留原空格拼回再做 ITN 两种结果都会记录。例如标注分为「三百」「五十元」，ASR 为「350元」，拼回后可以检查数字差异是否消失。归一化相同不能保证音频一定正确。

输出写入 `datasets/1224/timestamp_audit/review_numbers/`。再次运行请用 `--output-dir` 指定新目录。

| 文件 | 用途 |
|---|---|
| report.md | 中文报告，含分语种主类型、数字表达形式和原判定原因。主类型互斥，表达形式可重叠 |
| summary.json | 全部统计，by_language 为分语种统计，form_issues 为表达形式与主类型的交叉计数 |
| examples.md 和 examples.jsonl | 同一批对照案例，含原行号、原始切分和各轮识别。按语种与类型稳定抽样，每组最多 3 条，可用 --examples 调整。JSONL 中 selected_for 标明入选的组 |
| share.zip | 以上四个文件。没有音频和音频路径，仍含原文和识别文本，分享前请检查敏感信息 |
