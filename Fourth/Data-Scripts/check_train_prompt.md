# 训练前检查与 Prompt 更新

在 OmniCommit 的 `Fourth` 目录运行以下命令。针对使用 speaker 协议和 Entity Reference 热词的 train.jsonl。热词放在 user 消息，音频前的整组候选词保持原样。没有词表的录音也采用同一条 system 指令。不会给普通录音自动添加词表。

## 1. 检查并原地修正

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u Data-Scripts/check_train_prompt.py \
  /data/yb/Code/OmniCommit/Fourth/datasets/1224/sft_entity/train.jsonl \
  --workers 32
```

默认按文件头检查每条录音的路径、时间范围、采样率和长度。需要完整解码每个音频切片时加 `--audio decode`，仅核对训练格式时加 `--audio none`。后者需要 annotation_end 行提供裁剪帧数。发现坏行会显示行号并停止，原训练文件保留。不要同时运行其他写入脚本。

仅替换首条 system 的 content，保留原有答案、音频、热词、标点和行序。缺少 system 消息或消息结构异常会报错。存在匹配的 turns.jsonl 时同步更新行哈希。只有明确该索引属于另外一份数据时才用 `--no-turns`。若需更新，预留一份 train.jsonl 和索引的磁盘空间。全是最新版时训练文件本身不会重写。

运行后查看 `train.jsonl.preflight.json` 中的 rows、updated、entity_rows、entity_turns。若热词行数为 0，先核对是否选中了已迁移热词的文件。缺失的 train.jsonl.tokens.txt 会根据 speaker 协议补齐。

## 2. 在训练环境构建新缓存

```bash
python3 -u sft_punctuation/run.py cache \
  --output-dir /data/yb/Code/OmniCommit/Fourth/datasets/1224/sft_entity \
  --workers 32
```

该命令使用目录内的 train.jsonl，要求 train.cache 尚不存在。若已存在旧缓存，改用新路径运行下面的命令，两种方式选一种。把模型路径改成训练配套的 Hugging Face 基座。

```bash
python3 -u SFT-Scripts/prepare_packing_cache.py \
  /data/yb/Code/OmniCommit/Fourth/datasets/1224/sft_entity/train.jsonl \
  --model /data/shc/pretrained_models/Qwen3-Omni-30B-A3B-Instruct \
  --output /data/yb/Code/OmniCommit/Fourth/datasets/1224/sft_entity/train_v2.cache \
  --workers 32 --max-length 4096 --shuffle-seed 42
```

预检报告匹配当前文件时优先抽取带热词与普通样本，使用真实训练模板验证 token、标签和 packing。检查新缓存目录的 fourth_cache.json。含有热词数据时应看到 `entity_probe_verified` 为 true。检查 `over_limit` 并与实际训练的 max_length 对照。这里的 `intervention_rows` 专指历史译文替换，出现 0 不代表热词缺失。

## 3. 开始训练

使用原来训练环境的 SFT-Scripts/train_sft.sh 和原来的 MCore 模型及超参数，将第二个参数改为刚生成的缓存目录。旧缓存不会自动更新。预检通过只说明数据通过了对应检查，模型、环境、显存及实际训练效果仍需在训练服务器上验证。
