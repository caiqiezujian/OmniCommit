# B、C 重标前恢复混音前的音频路径

在 OmniCommit 的 `Fourth/` 下运行。两个阶段默认使用 32 个 CPU 进程，每处理 5 万条 B/C 打印一次进度。使用 Python 标准库和仓库内的清单匹配函数，无须模型、GPU、背景音目录或音频处理库。脚本不读取、复制或修改 WAV，也不检查 WAV 是否仍然存在。

## 1. 生成供重标使用的清单

```bash
python3 -u Data-Scripts/restore_bc_audio.py prepare \
  datasets/1224/timestamp_abc \
  datasets/1221/timestamped.jsonl \
  datasets/1221 \
  datasets/1224/timestamp_bc_clean \
  --workers 32
```

1. 第一个参数是分级目录，读取 `index.tsv`、`B.jsonl`、`C.jsonl`。无需重新分级或提供 A 文件。
2. 第二个参数是当时传给 `merge_codeswitch_background.py` 的全量原始 JSONL。请勿填混音生成的 `timestamped.background.jsonl`。
3. 第三个参数是当时混音使用的那一份 shorten JSONL。也可以像示例一样给目录，脚本递归查找唯一的 `*.shortened.jsonl`。零份或多份时请直接指定当时使用的文件。不要将多个版本自行拼接。
4. 第四个参数是新建的输出目录。请留出 B、C 文件和路径备份所需的磁盘空间。内存开销主要来自全量多语录音的索引，换回时主要来自 B、C 路径索引。不会一次性加载所有正文和时间戳。

脚本按混音时的规则重建全量清单与 shorten 行之间的对应关系，分别核对原清单物理行号、去空行后混音清单的行号和分组内行号。除顶层 `audios` 外，原分级记录应与混音前的对应记录一致。请先做这一步再修改标注。

| 当时的处理 | 这次重标用哪条音频 |
| --- | --- |
| 先缩短再混音 | 缩短后、混音前的 WAV |
| 只混音 | 全量原始清单中的 WAV |
| 未混音，包括排除目录 | 维持当前路径，已缩短的也维持缩短版 |

新目录中的 `B.jsonl` 和 `C.jsonl` 可以送去重新切分、打时间戳。仅对实际换过路径的行增加 `_bc_audio`，其中 `original_line` 是原清单物理行号，`background_audio` 是原混音 WAV 的完整路径。保留整个目录，特别是以下两个文件。

- `audio_map.jsonl` 逐条保存 B、C 的原行号、等级、组内行号、shorten 行号、重标路径和混音路径。未混音行的 `background_audio` 为 `null`。
- `summary.json` 记录路径映射文件的校验值和分组统计。每组的 `to_shortened`、`to_original`、`unchanged` 分别表示换到缩短版、换到原始版、没有换路径的条数。

## 2. 重标完成后换回混音音频

将重标结果保存在另一个目录，两份文件仍命名为 `B.jsonl`、`C.jsonl`。保留每行的分组、音频路径和 `_bc_audio` 字段。允许组内乱序、重写正文和时间戳。不要在这一步裁剪或拼接 WAV，混音前后必须共用同一条时间轴。

```bash
python3 -u Data-Scripts/restore_bc_audio.py restore \
  datasets/1224/timestamp_bc_clean \
  datasets/1224/timestamp_bc_realigned \
  datasets/1224/timestamp_bc_background \
  --workers 32
```

按重标后的顺序输出 B、C 文件，只换回顶层音频路径并移除临时字段，保留新标注。原分级目录内的 A 继续使用。若重标工具删了临时字段，只有同组中重标路径唯一的混音记录可以从映射恢复。共享同一条 WAV 的不同混音记录需要保留 `_bc_audio` 才能区分。缺行、重复替换、路径不符或映射校验失败时中止，不发布部分结果。两阶段均要求输出目录尚不存在。
