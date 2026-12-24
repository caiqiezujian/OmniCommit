# 迁移旧训练集的 Entity Reference 词表

以最新训练集为准，每条新录音原位输出一行，只更新 system 指令和确认匹配的 user 提示。无需读取 WAV、原始 timestamps 或重新跑标注模型。普通行、替换后的 TTS、去人声行也使用包含词表说明的同一条指令。

## 1. 迁移

下面第一条 JSONL 路径是示例，替换成实际的旧干预文件。旧文件可包含普通录音，也可只提供有提示的录音。两个文件都需每行一条完整的 JSON 记录。

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u Data-Scripts/migrate_entity_references.py \
  /data/yb/Code/OmniCommit/Fourth/datasets/1224/old_entity/train.jsonl \
  /data/yb/Code/OmniCommit/Fourth/datasets/1224/sft_clean/train.jsonl \
  --output /data/yb/Code/OmniCommit/Fourth/datasets/1224/sft_entity/train.jsonl \
  --workers 32
```

- 旧集只提取 `Entity Reference: 词表\n<audio>` 格式的用户轮，保留原来的词序和干扰词。未找到任何提示时会报错。
- 用完整音频路径、切片起止时间和输入时长定位。行号不同无影响。只比较对应轮，不要求整段转录完全相同。
- 允许停顿标点、空白及已识别的犹豫音清理差异，保留新版的答案。动作变化、换人边界变化、正文不符、切片不符和旧录音来源重复时跳过有歧义的提示。新数据中已存在的词表不会被覆盖。
- 例如原来的第 18 轮提示为 `Entity Reference: 黑后, Pinot Noir, 慕山\n<audio>`。若最新第 18 轮把“25%的慕山。”改成“25%的慕山，”，迁移整组提示，监督正文仍以逗号结尾。若换了 TTS 录音路径，即使 WAV 同名，也不会复用旧词表。
- 脚本在输出目录创建临时 SQLite 索引。需要为索引、新训练文件和配套索引预留空间。运行完成后自动清理临时文件，不覆盖已存在的输出。

## 2. 核对结果

```bash
cat /data/yb/Code/OmniCommit/Fourth/datasets/1224/sft_entity/train.jsonl.entities.json
```

`train_rows` 是新集总行数，`prompt_updated_rows` 只计算实际变更的行。对比 `old_hint_turns` 和 `migrated_turns` 了解旧词表轮数和实际迁移轮数。`output_hint_rows` 是最终有提示的录音数。`missing_audio_turns` 表示新版中找不到对应录音的词表轮数。`outcomes` 按原因计数，`examples` 给出各类样例位置。发现迁移量异常时先核对两个文件的来源和音频路径。

主训练文件为 `train.jsonl`。自动生成 token 文件，有新版 `turns.jsonl` 时核对并同步更新逐行校验值。只有当同目录索引与输入无关时才加 `--no-turns`。

## 3. 在训练环境重算 Cache

```bash
python3 -u sft_punctuation/run.py cache \
  --output-dir /data/yb/Code/OmniCommit/Fourth/datasets/1224/sft_entity \
  --workers 32
```

提示词会增加 token 数。Cache 流程读取迁移报告中的首个提示行位置，用训练模板比对快速计算和真实音频编码的 token 序列。核对 `train.cache/fourth_cache.json` 中的 `over_limit`。使用新目录内的 `train.cache` 训练。词表是用户输入，没有修改 assistant 的监督范围。
