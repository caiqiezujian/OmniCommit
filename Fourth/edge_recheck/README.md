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

## 用保存的转录重判 105,398 条待复核录音

在服务器宿主机执行以下命令。输入是 `datasets/1224/triage/review.jsonl`、三分类汇总和原 `timestamp_audit/edge_recheck/report/` 下的逐行证据。脚本沿用数字统计脚本的关联规则。没有新推理，不会改写旧清单、网站索引、训练集或 WAV。

~~~bash
cd /data/yb/Code/OmniCommit
git pull --ff-only origin main
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u edge_recheck/rejudge.py \
  --workers 32 --expect-rows 105398 --examples 3 --export-timestamps
head -n 80 Fourth/datasets/1224/timestamp_audit/review_rejudge/report.md
~~~

默认目录为 `datasets/1224/timestamp_audit/review_rejudge/`。重复运行时用 `--output-dir` 指定新目录。处理其他批次请设置对应的 `--expect-rows`，可用 `--triage-dir` 和 `--audit-dir` 指定两个输入目录。省略 `--export-timestamps` 时只输出判定和报告。若尚未导出三类清单，也可省略该选项，按网站规则取得待复核录音。

### 如何判定

1. 比较专用 ITN 保留数值、符号、百分比、币种和编号。合并复跑语义块时保留原空格。中文支持词汇中的“一”、时间、分数、部分数字范围和逐位读法。日语支持常见数量、时间和分数。韩语支持带量词的固有数词、汉字数词、数量级、时刻和分数。英语补充序数、日期、时刻、金额及数量级，德法西意葡俄阿等语种补充部分常见读法。存在多种解释的数字仍可能需要人工判断。
2. 首轮开头、首轮末尾和末尾复跑均对照各自窗口。开头和末尾分别从最外沿检查。首轮内侧超窗时，只允许覆盖范围内的文字从外沿连续匹配。端点稳定、数字一致、按词或字符计的相似度至少 90% 时，允许窗口内部最多两个指定虚词或犹豫词的增删。数字相同仍需核对正文。
3. 只有缺少明确的开头前缀、剩余正文完全匹配且证据充分时才建议整条过滤。数字冲突、边界替换、转录失败、语种冲突、末块混合、时间重叠或两轮证据矛盾等保留复核。
4. 去尾需要两个不同窗口都缺少同一后缀，缺失前的文字能对上，只影响一个外层语义块，且能核验上一块结束时间与原标注。若明确缺失跨块、没有可保留块或保留标注跨度不足 3000 毫秒（可用 `--min-keep-ms` 调整），建议整条过滤。若重建失败则继续复核。两次 ASR 仍可能重复同一错误，建议先抽查。

### 查看结果

根目录下四份 JSONL 保存判定、原始行号和证据。带 `--export-timestamps` 时，另在 `timestamps/` 下写出同名的四份时间戳子集，合计应为输入的 105,398 条，每条只出现一次。

| 时间戳子集 | 含义 |
|---|---|
| `timestamps/keep.jsonl` | 建议完整保留，正文维持原标注 |
| `timestamps/trim_tail.jsonl` | 已在副本中同步去掉最后一个外层块，更新 messages、output、timestamps 及 edge_triage.keep_audio_ms |
| `timestamps/drop.jsonl` | 建议整条过滤，保留原始标注供抽查 |
| `timestamps/review.jsonl` | 仍有疑问，暂不入训 |

这四份仅覆盖原待复核子集。抽查后可将前两份作为原可用集的增量，后续使用支持 `edge_triage.keep_audio_ms` 的 recast。不要把根目录的判定文件交给 SFT。

报告 `report.md` 与 `summary.json` 含四类数量、按语种分布、原原因与新去向、数字差异消除情况。`examples.md` 和 `examples.jsonl` 按动作、语种及最终原因抽样，包含原行号和转录对照。仅看终端时可以直接复制上方命令显示的报告内容。

### 用 Qwen 27B 复核规则仍无法确定的记录

上一步带上 `--export-timestamps` 后，可按 [Qwen 文本复核命令](qwen_review.md) 处理剩余待复核子集。仅使用已保存的首尾转录，试跑分片在全量推理时自动复用。
