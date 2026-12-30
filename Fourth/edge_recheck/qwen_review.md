# Qwen 27B 复核首尾待定文本

这一步只处理 `review_rejudge/review.jsonl` 及其同序的 `timestamps/review.jsonl`。本批共 101,504 条。上轮已建议完整保留的 3,050 条、去尾的 145 条和排除的 699 条不会再参与。沿用现成转录，无需读取 WAV、重跑 ASR 或重复切分。

## 1. 在八卡宿主机准备

以下命令在同一个 Bash 窗口依次执行。默认工作目录是 `Fourth/datasets/1224/timestamp_audit/review_qwen`，首次运行时由脚本创建。宿主机和 Subtitle_yb 需能用同一路径读取代码、清单和模型。准备、汇总各用 32 个 CPU 进程。

~~~bash
cd /data/yb/Code/OmniCommit
git pull --ff-only origin main
cd Fourth
WORK="$PWD/datasets/1224/timestamp_audit/review_qwen"
QR=(docker exec -it -w "$PWD" Subtitle_yb python3 -u edge_recheck/qwen_review.py)
GPU=(--model /data/yb/models/Qwen3.8-27B --gpus 0,1,2,3,4,5,6,7 --tp 2 --batch-size 256)
"${QR[@]}" prepare --workers 32 --expect-rows 101504 --pilot-rows 1024
~~~

准备阶段按原始行号、上轮判定、音频路径和总数核对两份文件，生成输入分片、`manifest.json` 和各语种首条可用提示的 `prompt_preview.json`。上轮需要带 `--export-timestamps` 才会有对应的时间戳文件。可用 `prepare --input-dir 路径` 选择其他重判目录，修改 `--expect-rows` 以匹配该批。改工作目录需在所有子命令上加同一个 `--work-dir 路径`。

## 2. GPU 空闲后试跑

按语种与上轮原因组合轮流抽样，固定随机种子。试跑覆盖低频问题，各类占比不代表全量。默认八卡分四组，每组两卡、并发上限 256。若只有两张空卡，可以把 GPU 数组中的卡号改为这两张，正式运行时再改回八张，保持 TP 一致。容器里需要上次语义切分的 vLLM 环境。如果该环境只在宿主机，请在 Fourth 下将两次 infer 命令的 `"${QR[@]}"` 换成 `python3 -u edge_recheck/qwen_review.py`。

~~~bash
"${QR[@]}" infer --pilot "${GPU[@]}"
"${QR[@]}" finish --pilot --workers 32
head -n 65 "$WORK/pilot/report.md"
head -n 90 "$WORK/pilot/examples.md"
~~~

重点查看建议保留中的数字摘引、去尾的两个窗口、建议整条过滤的开头和模型无有效回答的数量。若大量回答格式错误或上下文不足，先查 `examples.md` 中的失败原因。

## 3. 全量复核并汇总

~~~bash
"${QR[@]}" infer "${GPU[@]}"
"${QR[@]}" finish --workers 32
head -n 80 "$WORK/report/report.md"
head -n 90 "$WORK/report/examples.md"
wc -l "$WORK"/report/timestamps/*.jsonl
~~~

- 试跑 256 条一片，其余 1,024 条一片。推理中断后直接重跑同一条 infer 命令，已完整写入的分片连同试跑一起复用。缺片、损坏、输入或模型配置不匹配会阻止汇总。模型路径、模型文件、提示、TP、上下文上限和重试次数要保持一致。调小并发可用 `--batch-size 128`。
- 无效 JSON 或引文默认额外重试 1 次。上下文放不下时保留待复核，不裁掉窗口。引擎错误会终止当前任务。prepare 和 finish 不覆盖已经发布的目录。试跑与全量各有独立的报告目录。
- 报告中的 `valid_verdicts`、`blocked`、`errors` 分别统计得到有效回答、前置检查拦截、未获得有效模型结果的录音。后两类留在待复核。`by_label.itn.keep` 可以查看模型认为有等价数字读法且最终建议保留的录音数。

## 4. 如何理解结论

每条只送入实际保存的窗口，分别比较 `head` 开头、`tail` 首轮末尾和 `second` 末尾复跑内的标注与 ASR。提示覆盖中、英、韩、日、意、俄、法、葡、德、西、阿语。模型只能选择文字关系、摘引原串。例子如 `Room 304` 与 `Room three oh four` 可以举证等价。`2019年` 与 `一九年` 可能涉及缩读或漏读，应继续复核。

程序核对引文顺序、数字读法、单位、符号和引文之间的文字。轻微差异仅允许首尾吻合、整体相似度至少 0.82 且内部至多两处指定虚词或犹豫音增删。未覆盖的数字表达和相互矛盾的证据可能继续留在待复核。模型看不到音频，识别和标注也可能同时出错，结论供抽查。

| `report/timestamps/` 下的文件 | 对应处理 |
|---|---|
| `keep.jsonl` | 所检窗口均通过，保留原标注 |
| `trim_tail.jsonl` | 两个不同末尾窗口缺少同一后缀且仅影响末块，复核原时间戳后重建完整前缀，剩余标注跨度至少 3 秒 |
| `drop.jsonl` | 建议排除，有强证据表明开头缺失，或两次均显示尾部缺失跨块、去尾后过短等 |
| `review.jsonl` | 暂无充分证据，留待复核 |

四份文件合计应为 101,504 条。`report/` 根目录同名文件保存判定、上轮证据、模型标签和引文，仅供追溯。`report.md` 与 `summary.json` 按语种、原因和标签统计，`examples.md` 与 `examples.jsonl` 给出抽样对照。抽样和提示预览含真实文本，分享前请检查敏感信息。

原始音频、源清单、网站索引和 train 均不变。去尾只更新副本的 messages、output、timestamps、`edge_triage.keep_audio_ms` 等字段。后续构建训练集时必须使用支持该区间的 recast。抽查后仅使用全量报告中的建议可用增量，试跑已包含在内，不可重复追加。
