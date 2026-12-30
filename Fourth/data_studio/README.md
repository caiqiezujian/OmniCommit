# OmniCommit Data Studio

## 三分类审听与导出

在八卡服务器宿主机更新代码，进入已有的 Docker 容器。无需重新推理。

~~~bash
cd /data/yb/Code/OmniCommit
git pull --ff-only origin main
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb bash
~~~

在容器里启动简洁页面。若 8877 已被旧网站占用，先在旧网站的终端按 Ctrl+C。

~~~bash
python3 -u data_studio/run.py --triage --host 0.0.0.0 --port 8877
~~~

在可信内网使用终端打印的链接，替换服务器 IP 并保留 `#key=...`。点击分类可切换录音，支持按原始行号搜索、随机抽听和逐段播放。「可用」里勾选「仅看去尾」，默认播放到保留终点，也可单独听去掉的部分。展开「查看识别文本」可查看已有识别。详细模式可看 1 秒重铸，去尾项按保留区间预览。

另开宿主机终端执行导出。网站和导出共用相同的原始数据与复核结果，可独立运行。

~~~bash
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u data_studio/run.py --triage --export-triage datasets/1224/triage
~~~

导出目录必须是新目录，预留一份全量时间戳清单的磁盘空间。每 5 万行打印进度，完成后一次性发布文件。每条原始记录按行号只属于一类，同一录音行命中多处仅计一次。

| 输出文件 | 规则 |
| --- | --- |
| `usable.jsonl` | 没有进入二次复核的记录、复核保留项、去掉最后一个外层时间戳块后可用的记录。未进入复核仅表示本轮未排除 |
| `filtered.jsonl` | 首尾复核建议整条排除，或有 0 ms 换语种疑似切早、切晚或未完成检查。整条排除优先 |
| `review.jsonl` | 首尾二次复核仍存疑，或复跑记录按偏移量检查发现无法安全生成去尾前缀。保留完整标注供人工复核 |
| `summary.json` | 三类数量与总数，`trimmed` 已包含在 `counts.usable` 中 |

默认使用 `datasets/1224/bc_parallel_switch/final/timestamped.jsonl`，并读取 `datasets/1224/timestamp_audit` 下的 `edge_recheck/report` 与 `zero_asr` 全量结果。更换目录可用 `--root 路径/bc_parallel_switch --triage 路径/timestamp_audit`。仅有 0 ms 证据不足或方向不明时沿用首尾结论。网站人工标记独立保存，不影响自动分类。

三份 JSONL 含时间戳原始字段。首尾候选和 0 ms 排除项增加 `edge_triage`，记录原行号和原因。去尾样本同步缩短正文、`output.segments` 和 `timestamps`，在 `edge_triage.keep_audio_ms` 中记录训练区间，原 WAV 不变。只把 `usable.jsonl` 作为新版 `Data-Scripts/build_full_sft.py` 的主时间戳输入，或交给新版 `Data-Scripts/recast_1s.py`。旧脚本可能仍读取被去掉的音频。导出后行号已改变，依赖旧行号的标点等侧表需要重新关联。

## 常规审听

在同一张波形上听切分、核对说话人和语种、逐秒检查 `WAIT` 与 `DIRECT`。直接打开八卡首批对齐分片，或读取完整的 `timestamped.jsonl`。只读访问音频和标注，复核记录另存。页面和依赖已打包，无需启动模型、GPU 或 Node 服务。

![1s Recast 审听界面，展示第九轮的换语种等待](preview.png)

上图使用测试信号和示例文字。点击第 9 轮可以单听 8～9 秒的音频，点击第 10 轮的「上次出字后」可以连听两轮，再判断该次等待是否合适。

## 边跑边听首尾，同时看 0 ms 切点的 ASR 结果

在宿主机另开终端。保留正在运行的推理，若已有网站占用 8877，仅关闭旧网站或改用容器可访问的其他端口。

```bash
cd /data/yb/Code/OmniCommit
git pull --ff-only origin main
docker exec -it -w /data/yb/Code/OmniCommit/Fourth Subtitle_yb \
  python3 -u data_studio/run.py --source final --live-asr \
  --host 0.0.0.0 --port 8877
```

在可信内网打开终端打印的地址，替换服务器 IP，保留 `#key=...`。网站只读核验结果，在网站状态目录单独建索引，不调用模型。

- 「零间隔复核」读取 `zero_asr/full/all.jsonl`。选「未见明显边界差异」或「疑似切点偏移」等条件，逐个切点对照左右标注和转录，也可查看移位对照。疑似切早或切晚仅作为复听线索。
- 「首尾复核」持续读取 `edge_asr/blocks/` 下已完整写入的分片。服务和页面各约 10 秒刷新一次，进度按已索引的录音计算，未检查的录音不计为一致。两种筛选同时启用时取录音交集。

默认核验目录为 `datasets/1224/timestamp_audit`，可用 `--live-asr 其他目录` 指定。只看一项时把 `--live-asr` 换成 `--live-edges datasets/1224/timestamp_audit/edge_asr` 或 `--zero-asr datasets/1224/timestamp_audit/zero_asr`。以上结果需与网站使用同一份全量时间戳文件。

## 只看已汇总的首尾复核库

运行 [Qwen3-ASR 首尾核验](../edge_asr/README.md) 后，在容器的 `Fourth` 目录执行以下命令。只看试跑时把路径里的 `full` 换成 `pilot`。

```bash
python3 -u data_studio/run.py --source final \
  --edges datasets/1224/timestamp_audit/edge_asr/full/edges.sqlite3 \
  --host 0.0.0.0 --port 8877
```

点击「首尾复核」按疑似多字、未标注时长等条件筛选。切换「开头」「末尾」对照原文和识别结果。点击首段前或末段后的时长可试听临近的未标注区间，按 `3` 看 1 秒重铸。网站只读核验库，人工标记保存在原网站索引中。

## 全量 A/B/C 专项审听

默认读取 `bc_parallel_switch/final/timestamped.jsonl`。只读访问标注与音频，不调用模型。专项扫描和网站可用同一个进程启动，首批写入后就能边扫边听。仅在可信内网使用以下监听方式，容器需要能直接访问数据和对外提供 8877 端口。

![专项审听示例，中文转英文的时间戳间隔为零，提供干声与混音对照](audit-preview.png)

图中是合成测试信号。同一条录音有三处命中，当前选中第一处，试听区间为 1.45～5.45 秒。

**第一步**　在宿主机更新代码并进入现有容器。若旧版网站还在运行，先在对应终端按 `Ctrl+C`，保留原索引和复核记录。

```bash
cd /data/yb/Code/OmniCommit
git switch main
git pull --ff-only origin main
docker exec -it Subtitle_yb bash
```

**第二步**　在容器内启动。已装过依赖可跳过 pip。首轮请用新的报告目录。若网站之前已给同一份 final 建过普通索引，本次会补算专项，保留已有标记。

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -m pip install -r data_studio/requirements.txt
DATA=/data/yb/Code/OmniCommit/Fourth/datasets/1224
python3 -u data_studio/run.py --source final --audit \
  --root "$DATA/bc_parallel_switch" \
  --report-dir "$DATA/timestamp_audit" \
  --workers 32 --host 0.0.0.0 --port 8877
```

**第三步**　浏览器打开日志打印的完整链接 `http://服务器IP:8877/#key=...`，替换服务器 IP 并保留密钥。左侧打开「专项审听」，或在「数据概览」里按类别选取录音。数字分成去重录音数和命中位置数。同一处可能符合多项条件。普通筛选中的分组、时间来源、语种路径等条件按整条录音匹配，专项条件按位置匹配。

| 想听的内容 | 建议先选 | 对照 |
|---|---|---|
| 语种切换 | 曾缩短且旧标注参考 200～400 ms 变为 0 ms、零间隔且低能量 ≥ 80 ms | 全部零间隔、正间隔、交叠分别抽听 |
| 句号 | 涉及中文、带句号、标注间隔 0～200 ms | 其他普通句号，听前一句是否能独立结束 |
| 蒸馏末尾 | 尾隙 0～160 ms 且仍有能量 | 160～320 ms 和大于 320 ms 的末尾。只看 Code Switch 时叠加「多语种」 |

按 `E` 播放或暂停当前审听点。切换点从两侧较早边界前 2 秒播放至较晚边界后 2 秒，末尾播放实际录音最后 4 秒，均限制在音频内。`[` 和 `]` 切换同一录音的命中点，`A` 和 `D` 切换录音，`3` 看 1 秒重铸。点击审听点详情可核对能量和间隔来源。使用「标记此处」分别保存每个位置的结论，之后在「复核记录」回访或导出。整条和单个位置可分别标记。

### 统计口径与局限

- 按标注顺序优先使用非空 `spans`，否则使用父段。使用原筛选脚本的语种别名。只比较相邻、语种明确且各自区间合法的片段。不会跨过未识别的语种。后段开始减前段结束，严格等于 0 才算零间隔，保留小数毫秒。
- 普通句号沿用 SFT 的 `simple_period_offset` 和数值接续保护，兼顾后引号、缩写和单列的句号。换人不换语种不计入。只标记候选，语义完整性仍需人工判断。
- 尾隙为主音频实际帧数换算的时长减最后一个标注片段的结束时间。重叠语音可能在最后一段以后还有另一人发声。负值、音频头无法读取和无效尾段单独统计。单语和多语都检查末尾。
- 通过同级 `provenance.jsonl` 的 `timestamped_line` 稀疏关联 B/C，忽略 `pending_line`。仅在来源明确时显示录音曾被缩短。旧标注间隔取语种路径完全一致的 `check.regions[].hint_ms` 投影，拼接间距取当前 `synthesis.clips` 的帧边界。二者都不能证明存在真实静音。没有对应映射的 A 类仍检查主音频，无法据此确认 shorten 历史。
- 有等长干声时优先测量干声，时长相差超过 1 ms 或读取失败时回退主轨并记录提醒。每个位置最多读取约 800 ms，按 20 ms 分帧。以切换中点或文件末端为基准，连续低能量时长统计紧邻该点且 ≤ −55 dBFS 或比局部峰值低至少 20 dB 的帧。尾部仍有能量指最后约 80 ms 的 RMS 大于 −45 dBFS 且相对局部峰值不低于 −12 dB。这些阈值只决定试听优先级，底噪也会命中。

### 查看报告和续跑

扫描期间每约 5 秒随新块打印进度。进度和剩余时间按输入字节估算，不含最后导出时间。在另一个终端查看完成后的报告。

```bash
cd /data/yb/Code/OmniCommit/Fourth/datasets/1224/timestamp_audit
cat report.md
head -n 2 zero_switches.jsonl
```

| 文件 | 内容 |
|---|---|
| `report.md`、`summary.json` | 录音数、位置数、语种方向、尾隙分布与详细分类 |
| `zero_switches.jsonl` | 全部零间隔切换点，含旧标注参考、拼接帧间距及低能量线索 |
| `period_switches.jsonl` | 全部换语种前的普通句号 |
| `near_tails.jsonl`、`tails_overrun.jsonl` | 尾隙 0～160 ms 及末段超出音频的录音 |
| `audio_errors.jsonl`、`invalid.jsonl` | 音频时长不可读的录音、标注解析失败的行 |

候选清单每个位置一行，`line` 为输入文件行号，`index` 为录音内审听点编号，`left`、`right` 为展开后的短语序号，均从 1 开始。左右正文分别摘录靠近边界的最多 120 个字符。完整正文与音频从原清单按需读取。网页可下载每类前 5 万个位置，表中的服务器文件包含对应类别的全部位置。

原命令可断点续跑，重复启动会复用完成的扫描。只跑统计时加 `--index-only`，结束后用原命令启动网站。同一缓存同时只运行一个建索引实例。缓存依据清单及映射文件识别版本，不逐一检查 WAV 是否被替换。若原地改过音频或修复挂载，请指定新的 `--state-dir` 和 `--report-dir` 重新扫描，保留旧目录以便查阅历史复核。只持有单个文件时，用 `--jsonl /实际路径/timestamped.jsonl` 替换 `--source final`，其余参数可沿用，报告另存新目录。

## 在八卡宿主机启动

### 1. 更新仓库并打开首批结果

在八卡服务器的宿主机上运行，保持这个终端打开。沿用已运行的 `Subtitle_yb` 容器。

```bash
cd /data/yb/Code/OmniCommit
git switch main
git pull --ff-only origin main
cd Fourth
bash data_studio/serve_docker.sh first
```

脚本读取 `datasets/1224/bc_parallel_switch/first/plan.json` 和 `first/align/*.jsonl`。保留计划文件引用的短语目录、`B.jsonl`、`C.jsonl`、偏移索引及可选交叠索引在原位置。计划可指向之前的工作目录。容器内要能用相同路径访问仓库、这些文件和音频。无需先导出首批 JSONL。

脚本只运行 `docker inspect` 和 `docker exec`，不会重启容器。首次启动时，缺少的 Python 依赖会通过 pip 安装到网页专用的 `datasets/1224/data_studio_cache/py-版本号`。无网络时需提前准备好 `requirements.txt` 中的依赖。默认最多用 32 个 CPU 进程建立本地索引，首批索引写入后即可浏览。建索引期间筛选只覆盖已写入的记录，进度可在列表上方查看。

### 2. 从自己电脑访问

在本地 PowerShell 或终端里复制启动日志 `[连接]` 下方的 SSH 命令，把末尾改成平时登录八卡机器的用户名和地址。用 SSH 别名也可以。保留这个终端。容器使用 host 网络时命令形如

```powershell
ssh -N -L 8877:127.0.0.1:8877 root@八卡服务器IP
```

桥接网络下，中间的 `127.0.0.1` 会换成容器地址，请以脚本打印的命令为准。SSH 连接后没有输出是正常的。浏览器打开日志 `[打开]` 后的完整网址。host 模式通常为 `http://127.0.0.1:8877/`。带 `#key=...` 时首次打开要连同密钥一起复制。密钥只在当前标签页的会话中保存。请勿公开链接、日志或音频目录。

### 3. 切到全量或单独指定文件

右上角下拉框显示启动时已找到的数据集。生成全量文件后，若下拉框尚未列出它，可在启动网页的终端按 `Ctrl+C`，然后执行

```bash
cd /data/yb/Code/OmniCommit/Fourth
bash data_studio/serve_docker.sh final
```

同一端口和容器 IP 可复用原有 SSH 隧道。重新启动后以本次打印的网址为准。启动器有四种入口，任选其一。

| 命令末尾参数 | 默认读取位置 | 网页中的编号 |
| --- | --- | --- |
| `first` | `bc_parallel_switch/first/align` 完整分片 | 原始 `merged_line`，允许跳号 |
| `first_export` | `bc_parallel_switch/first_export/timestamped.jsonl` | 导出文件的物理行号，从 1 开始 |
| `final` | `bc_parallel_switch/final/timestamped.jsonl` | 全量文件的物理行号，从 1 开始 |
| `/绝对路径/timestamped.jsonl` | 指定的时间戳文件，无需首批目录 | 文件物理行号，从 1 开始 |

其他位置的 JSONL 也能直接打开。例如，审听之前的全量加背景音版本时运行

```bash
cd /data/yb/Code/OmniCommit/Fourth
bash data_studio/serve_docker.sh /data/yb/Code/OmniCommit/Fourth/datasets/1221/timestamped.background.jsonl
```

独立 JSONL 中每行需有 `timestamps`，以及单条音频的 `audios` 或单人术语的 `audio`。相对路径默认以独立文件所在目录为基准，用 `--audio-root /数据根目录` 覆盖。可直接查看时间戳的文本与区间。重铸同时要求该行符合仓库的 SFT 输入格式且音频可读，失败时页面显示该行的具体原因。

`timestamped.jsonl` 同目录的 `provenance.jsonl` 用于恢复 B/C 行号、处理结果和音轨。用导出记录中的 `timestamped_line` 关联，跳过 `pending_line`。保留 `summary.json` 可识别完整导出中的 A 类。独立模式也可用 `--provenance /路径/provenance.jsonl`。没有映射时可直接听当前结果，不猜测所属分组和旧时间。若要对比旧标注，需保留原工作目录，可用 `--root /路径/bc_parallel_switch` 指定它。

## 审听方法

1. **切分文本**　点短语播放精确区间，选「前后 300 ms」或「前后 500 ms」检查第一个字和最后一个字。波形可定位、放大、循环、调速。点击换人或换语种分隔线，听新段起点前后各 800 ms。交叠时会同时高亮对应短语。
2. **新旧对比**　旧标注和当前标注共用播放位置。首批和有映射的 B/C 可对比。可用时能在干声、混音与拼接分轨间切换。分轨按拼接位置填零放回原时间轴，主轨与备选轨时长不一致时会提示。待复核且无法重建的行只展示可读的原标注。
3. **1s Recast**　点轮次只听该轮，选「上次出字后」从上一个 `DIRECT` 的终点连听至本轮。还可选「截至本轮」和「连听下一轮」。若某轮 `DIRECT` 前连续等待至少 3 秒，点击「长等待」跳转试听。点「协议原文」核对 `<|WAIT|>`、`<|DIRECT|>` 和 `<|SPK_CHANGE|>`。旧版本可用时一并展示旧动作及有变化的旧正文。
4. **复核记录**　用旗标标注整条、当前短语、原短语或某个 1 秒轮次。每个位置保留一条最新结论，可改、可清除。点「复核记录」回看定位，或导出当前数据集全部标记为 JSONL，包含行号、路径、音轨、时间区间、结论和备注。标记只存于网页缓存中的 SQLite，与输入文件分开。
5. **定向抽查**　在「数据概览」点一类录音，或在列表筛选「局部回退」「交叠线索」「切换段 ≤ 1 秒」「短语 > 3 秒」。输入 `zh>ko>zh` 匹配连续语种顺序。搜索框支持当前行号、`B:123`、`C:456`、原始行号 `o:614`、分片名、文件名和路径片段。交叠线索来自标注、来源或路径，需结合音频判断。

| 快捷键 | 动作 | 快捷键 | 动作 |
| --- | --- | --- | --- |
| 空格 | 播放或暂停 | `A` / `D` | 上一条或下一条 |
| `↑` / `↓` | 上一段或下一段 | `←` / `→` | 前后移动 1 秒 |
| `S` | 下一处语种切换 | `R` / `L` | 重听或循环 |
| `3` | 切到 1s Recast | `M` | 标记当前片段或轮次 |
| `1` | 整条正常 | `2` | 标记整条 |

### 如何理解 1 秒预览

- 当前标注按 `spans` 优先展示，缺少或为空时用父段。首批按 `bc_realign.precut.rebuild` 重建，识别局部回退区间和整条保留。首批默认听干声，导出默认听导出的音频路径。
- 页面按选中录音调用 `Data-Scripts/recast_1s.py`，采用 `short-open`、300 ms 接续、规范数字及当前等待策略。单人术语使用 `recast_terms_1s.py`。完整短语与一秒区间相交，并不说明整段文字都在这一秒发声。动作对应本轮真正的监督标签。尾块标明真实区间和补齐长度，`<end_of_audio>` 单独列出。
- 这里检查从当前时间戳得到的 1 秒重铸标签。后续的干预、口水词清理、混合块及已生成 `train.jsonl` 的其他改动不会自动叠加。网页不运行模型，也不会依据动作差异自动修改训练数据。

## 运维与开发

- 默认在 `Fourth/datasets/1224/data_studio_cache` 保存索引和复核记录。使用本机支持 SQLite WAL 的文件系统，可用 `--state-dir /可写目录` 指定。相同输入重启时复用已完成的分片或文件块。文件位置、大小或修改时间变化时会创建新索引。更换输入前先导出需要保留的复核记录。索引异常可在「数据概览」查看。
- 可用 `STUDIO_PORT=8878 STUDIO_WORKERS=8 bash data_studio/serve_docker.sh first` 改端口和进程上限。`STUDIO_CONTAINER` 指定其他已运行的容器。无需向公网暴露端口。若使用非默认容器网络，请保证 SSH 宿主机能访问打印的转发地址。
- 若直接在具备数据挂载的机器内运行，下面是不用 Docker 包装器的等价方法。Python 需为 3.10 及以上。在 `Fourth` 执行，默认只监听 `127.0.0.1`。

```bash
python3 -m pip install -r data_studio/requirements.txt
python3 -u data_studio/run.py --source first --workers 32 --port 8877
```

- 只建索引可在 `run.py` 命令后加 `--index-only`。不要让两个实例同时建立同一索引。网页通过服务端已索引的录音 ID 读取音轨，按需返回单声道 PCM WAV。仅加载可信的本地清单。
- 静态资源已提交。仅在修改前端或运行测试时需要下列开发命令。测试使用临时音频信号、仓库的切分与重铸代码及 CPU 模型替身。

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -m pip install -r data_studio/requirements.txt pytest httpx
python3 -m pytest -q data_studio/tests
cd data_studio
npm ci
npm run build
```
