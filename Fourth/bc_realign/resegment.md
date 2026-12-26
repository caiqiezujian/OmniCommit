# 整条对话重新切分 B 和 C

直接用上一步合并好的 `merged.jsonl`，包括原先判为 `no_split` 的行。只读原始 JSONL，保留所有 B/C 行的位置。这个阶段不听 WAV，不调用 ASR 或强制对齐，不生成新的毫秒数。输出给下一步重新打时间戳用。

## 在服务器运行

使用已有 Qwen3.8-27B 的 vLLM 环境。准备和恢复只依赖 Python 标准库，默认各 32 个进程。

如果此前仅跑过 `prepare`，可以沿用已有工作目录执行新版 `infer`、`finish`。目录里的旧 `prompt_preview.json` 只是当时的预览，推理会读取当前代码。若已有旧版 `inference.json`，请按下面的命令使用新目录，避免串用断点。

### 1. 准备原文

```bash
cd /data/yb/Code/OmniCommit
git switch main
git pull --ff-only origin main
cd Fourth
python3 -u bc_realign/resegment.py prepare \
  datasets/1224/bc_partition_text_v2/merged.jsonl \
  datasets/1224/bc_resegment_work_v2 \
  --workers 32
cat datasets/1224/bc_resegment_work_v2/prompt_preview.json
```

`prepare` 生成 `manifest.json`、`inputs/` 和一份实际请求预览。每片最多 1,024 条录音。保留同目录的 `index.jsonl`，可自动带上 B/C 分组行号及原始行号。单独的 `merged.jsonl` 也能用，此时用合并文件行号和 SHA-256 关联。旧分流结果不参与取舍。

如要先试跑，在准备命令末尾追加 `--limit 200`。试跑的工作目录和最终输出目录都要与全量分开，三步使用对应路径，试跑报告含 `partial: true`。

### 2. 离线推理

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u bc_realign/resegment.py infer \
  datasets/1224/bc_resegment_work_v2 \
  --model /data/yb/models/Qwen3.8-27B \
  --gpus 0,1,2,3,4,5,6,7 --tp 2 --batch-size 256
```

八卡分四组，每组两卡，组间动态领取分片。四卡改成 `--gpus 0,1,2,3 --tp 2`。小样本只启动有任务的组。每组每批最多提交 256 条完整录音，显存紧张时可下调。沿用 BF16、关闭思考、前缀缓存和分块预填充，默认显存比例 0.90、上下文 8192 token。生成长度按原文估算。脚本使用当前模型的 tokenizer 计算容量，空间不足时先减少示例，依次尝试精简版、每语种一例、仅规则。所有版本保留完整原文和术语。仍装不下的录音登记失败，禁止截断后当成成功。

- 首次贪心生成。未通过校验的行携带失败原因最多再试两次，原文始终不变。模型加载或推理引擎故障会停止任务。
- 每个完成的分片原子写入 `answers/`，中断后重跑相同的 `infer` 命令。只有要再试推理失败的行时才加 `--retry-failed`。原文有问题的行需检查来源，重复推理无效。
- 可以跨机器。准备后把整个工作目录复制到推理机，在同一版代码下跑第二步，结束后把 `inference.json` 和 `answers/` 复制回原工作目录。推理机不需要原始音频、原始 JSONL 或索引。断点绑定输入、模型文件信息、TP 和生成设置等，换模型或改 Prompt 请用新工作目录。

### 3. 按原序恢复

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u bc_realign/resegment.py finish \
  datasets/1224/bc_partition_text_v2/merged.jsonl \
  datasets/1224/bc_resegment_work_v2 \
  datasets/1224/bc_resegmented_v2 \
  --workers 32
cat datasets/1224/bc_resegmented_v2/summary.json
head -n 3 datasets/1224/bc_resegmented_v2/failed.jsonl
```

每行核对准备时的原始字节摘要，文件不能换序、重新序列化或修改换行。缺片或校验失败会停止发布。重新汇总时指定新的输出目录，保留上次结果。

| 文件 | 用途 |
| --- | --- |
| `segmented.jsonl` | 与输入逐行对应。成功行含 `ok=true` 和完整映射。失败行留在原位置，带 `ok=false`、阶段、原因、行号和摘要。后续打时间戳只取成功行。 |
| `failed.jsonl` | 同步汇集失败行。按 `stage=source` 查原始标注冲突或归属不明，按 `stage=model` 查模型异常、改字、切分问题或上下文不足。 |
| `summary.json` | 检查 `rows = ok + failed`，看各语种块数、切换次数、尝试次数。软提示如 `inner_pause` 和 `long_text` 按片段统计，可在成功片段 `flags` 中抽查。 |

### 怎样判断切得是否合适

`summary.json` 中的 `counts.prompt_full`、`prompt_short`、`prompt_minimal`、`prompt_bare` 分别统计成功录音最后一次推理采用的提示版本，未出现的计数为零。按语言看 `phrase_lengths` 的片段总数、`p50`、`p90` 和 `histogram`。分位数按片段计算，包含短应答和强制换人的短片。中文统计汉字，日语统计汉字和假名，泰语统计基础字符，其余统计含字母或数字的空格分隔单位。纯数字片段在中文中可能记作 0。统计只反映文字长度，不代表时长。

## 27B 如何选择切点

找到能尽早提交的自然短语，给后续对齐留下可用的切点。模型只输出切分，后续重铸决定每秒发什么。比如同一人说「然后它有分｜一个大份｜跟小份，」，三个片段结束于 6.08、6.56、7.20 秒。第 7 秒会合并前两片，第 8 秒发最后一片。如果把整句只标到 7.20 秒，第 7 秒就会多等一轮。这里的竖线仅用来演示。

| 语种 | 参考粒度 | 允许偏离的情况 |
| --- | --- | --- |
| 中文 | 通常 3～6 字 | 紧密搭配可以 7～8 字，短应答可以更短 |
| 英、法、西 | 通常 2～4 词 | 短词连读、代词和动词组合可稍长 |
| 俄、德、意、葡、阿 | 通常 2～3 词 | 长词可以单独成片，介词短语或完整数量可稍长 |
| 韩语、日语 | 韩语常用 1～2 个空格单位，日语常用 1～2 个文节 | 词尾、助词和补助动词保持依附 |
| 泰语 | 自然短语 | 按语法和音节切分，不用空格或固定字数判断 |

这些是初始偏好。姓名、术语、日期、数值和单位优先保持完整。重标后要检查实际时长、长时间连续等待和孤立虚词。不可据此把文字均摊到每秒。

[示例库](resegment_examples.py) 含 12 种语言，每种 10 条专属示例，另有 25 组混合对话。只带本条录音涉及的规则。完整提示中单语和双语每种各 10 条，三语每种各 8 条，更多语言均分约 24 条。再选一组匹配的对话，没覆盖的组合用相应语言的三个问答话轮演示。长输入优先保证原文和回答空间。

## 一个录音怎样重切

原来四个片段为 `<zh><spk1>你明天`、`<zh><spk1>几点到？`、`<zh><spk2>等我查一下。`、`<ko><spk2>아홉 시요.`。程序将前两段接回，同语种换人、同人换语种各强制断开一次。Qwen 收到整条对话，实际正文类似下面的 JSON。

```json
{"blocks":["你明天几点到？","等我查一下。","아홉 시요."],"terms":[]}
```

可接受的回答如下。每个块只能在自己的内层数组里切分。

```json
[["你明天","几点到？"],["等我查一下。"],["아홉 시요."]]
```

每个块的非空白文字逐字核对，片内空格也必须一致。即使模型漏掉短语交界处的空白，输出也始终从原文切片。强制边界来自原标注，不靠文字相似度或语言猜测。原标注有冲突时留待复核。完整例子和语种策略见 [示例库](resegment_examples.py) 与 [Prompt](resegment_prompt.py)。

## 后续对齐如何取回标签

- `merged_line` 从 1 开始，`source_sha256` 对原始整行字节计算。保留 `merged.jsonl`。带索引时还有 `grade`、`grade_line`、`line`、`original_line`。相同音频路径的多次出现独立处理。
- `audio` 指向本次重标的音频。原有 `_bc_audio` 整体保留，包括之后换回混音用的 `background_audio`。
- `text` 是去掉归属标签后的整段原文。所有 `start` 和 `end` 均为其 Python 字符下标，从 0 开始，左闭右开。每片恒有 `text[start:end] == segment["text"]`。
- `blocks` 存原语种和说话人及范围，`change` 列出触发边界的字段。每个 `segments` 元素都给出 `block` 的零基下标、`language`、`speaker`、`start`、`end` 和原文 `text`。
- `source_units` 保留旧父段数组位置 `position`、已有的 `index`、子段 `spans` 和整段读音 `alignment_text`。用字符区间交集查询跨旧段的新片。旧时间可回源参考，不能按字数分配。读音串不能按显示文字下标硬切。
- 旧 `run.py segment` 按旧片段分组，不能直接接这个输出。后续应对新的片段做声学对齐后再重建时间戳。
