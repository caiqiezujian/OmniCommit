# OmniCommit Fourth 流式 ASR GSPO

从 Fourth 合并后的 SFT HF 模型出发，每条录音在线生成 **8 条完整轨迹**。每轮只追加已到达的音频，评分参考不会送给 actor。支持四卡 / 八卡：micro batch 2，global batch 分别为 32 / 64。默认 1 秒新音频、2000 步、每 500 步保存，开启 TensorBoard，不划分验证集。

- [四卡 / 八卡环境、旧数据方案及导出指南](四卡GSPO训练指南.md)
- [原始数据到在线轨迹](DATA_FORMAT.md)
- [奖励公式、论文依据及限制](REWARD_DESIGN.md)

## 从预留的 10% 原始时间戳开始

使用同一份代码里的 Fourth 和 ASR-GSPO。起点为新 Prompt 训练并合并后的 Fourth SFT 模型。只需把下方示例中的模型路径换成实际目录。每次实验使用新输出目录。

~~~bash
cd /data/yb/Code/OmniCommit/ASR-GSPO
source /data/yb/vens/flex-gspo-online/bin/activate
bash run_gspo.sh prepare
bash run_gspo.sh check-data
bash run_gspo.sh check /data/yb/models/fourth-sft-merged
CUDA_VISIBLE_DEVICES=0,1,2,3 bash run_gspo.sh train /data/yb/models/fourth-sft-merged
~~~

1. prepare 默认用 32 个 CPU 进程读 Fourth/datasets/sft90_gspo10_1128/split/gspo.jsonl。若找不到该文件，尝试 sft90_gspo10/split/gspo.jsonl。原来划分的 summary.json 提供相对路径的音频根目录，gspo.lines.txt 提供原始行号。无需再次划分、SFT 缓存、加噪或历史翻译。只做一次准备。
2. 在分区上一级的 gspo_1s/ 中查看 train.jsonl、summary.json 和 rejects.jsonl。重点看 kept、rejected、segments_with_spans、fallback_segments、language_changes。拒绝清单中的 line 是分区行号，timestamp_line 是原始大文件行号。音频缺失、时间戳越界、正文不齐、重复任务 ID 或超过 64 个音频轮会跳过并记录。整批无可用数据时不发布训练文件。
3. check-data 仅检查训练文件和组大小。check 还检查 Swift 源码接口、模型权重、词表及续训配置，两者均不启动分布式训练。plan 加模型路径只展示命令，不验证文件。train 会再次预检，默认写入 OmniCommit/output/gspo_span_1s/。
4. 每步 4 条录音、每条在线采样 8 次，2000 步约抽取 8000 条次。若先验证 GPU 流程，单独运行下面的 2 步测试，正式训练继续用上面的 train 命令。两次输出隔离。

~~~bash
RUN_DIR=/data/yb/Code/OmniCommit/output/gspo_smoke bash run_gspo.sh train /data/yb/models/fourth-sft-merged --train-iters 2 --save-steps 2
~~~

**换路径**可以设置 WORK_DIR 指向含 split/ 的目录。GSPO_DIR 控制新数据目录，GSPO_TRAIN 可指定另外划分好的训练文件，WORKERS 调整构建进程数。移动过音频时给 prepare 追加 --audio-root 和实际根目录。构建不会覆盖既有输出。如只有无配套清单的时间戳文件，使用 prepare_data.py 显式指定 --timing-mode span-first、--audio-root 和 --output。

**留出验证集**时在训练前用 split_data.py 对已构建的任务按源录音分组。例如下面留出约 2%，后面所有 check-data、check、train 都沿用这个环境变量。已有独立测试集时可跳过这一步。

~~~bash
python3 split_data.py ../Fourth/datasets/sft90_gspo10_1128/gspo_1s/train.jsonl --output-dir ../Fourth/datasets/sft90_gspo10_1128/gspo_eval --dev-fraction 0.02
export GSPO_TRAIN=/data/yb/Code/OmniCommit/Fourth/datasets/sft90_gspo10_1128/gspo_eval/train.jsonl
~~~

比较 SFT 和 GSPO 时，对同一份独立 dev.jsonl 分别运行 evaluate.py model。TensorBoard 和评估汇总提供以下四个指标。没有可评样本的比例在汇总中为 null。

| 指标（TensorBoard 加 asr_ 前缀） | 含义 |
| --- | --- |
| switch_first_accuracy | 换语种后第一个可核验语段的原文完全匹配率，按归一化 CER 判断 |
| switch_next_recovery_rate | 上述首段出错且同语种还有下一段时，下一段恢复正确的比例 |
| early_timed_rate | 可计时语段中，已知提前输出的比例 |
| late_timed_rate | 可计时且匹配、归属正确的语段中，超过允许提交时间的比例 |

首段识别错误可能来自翻译、漏字或其他识别错误。结合 rewards/rollouts-rank*-pid*.jsonl 的逐轮输出和 timestamp_line 回查原文。训练时另看 train/frac_reward_zero_std，整组候选同分时缺少组内偏好信号。

## 环境和协议

复用同仓库 Fourth/fourth_asr 的协议、音频读取和末尾投影，需要整个 OmniCommit checkout。GPU 环境沿用 FLEX-GSPO 的 ms-swift 提交 f15bb91439d756d4a366b51956d72d1f088b7af6、mcore-bridge 1.6.3 及原有 Megatron/vLLM。不要仅凭发行版本号替换镜像。数据准备需要 soundfile，非 16 kHz 音频按需使用 scipy。评分优先用 RapidFuzz，缺少时回退到同定义的 Python 编辑距离。

~~~text
<|DIRECT|>新增正文
<|WAIT|>
<|DIRECT|>前人的句尾。<|SPK_CHANGE|>新人的开头。
~~~

新任务使用 Fourth 的 FOCUSED_SPEAKER_DIGITS。人或语言改变时输出一个 SPK_CHANGE，两者同时变化也只标一次。模型自行选择 WAIT 或 DIRECT。

新流程使用 fourth_span_v3 和 span-first。优先使用时间戳子段，缺少子段时使用父段。每次只给模型当前已到达的音频和它自己生成的历史。参考答案和时间戳只给评分器。同语种换人没有额外等待宽限。新语种在本轮开始并说完，且是本轮最后一个切换段时，可以晚一轮提交。跨轮说完的内容不会再额外顺延。

## 旧版无详细时间监督的对照实验（可跳过）

完整参考只取 `messages` 中的 `assistant.content`。移除 `<ru>`、`<zh>` 等语种标签得到正文，标签信息用于评分侧语言区间；说话人标签生成真正换人边界。原 output 的 WAIT/DIRECT 不规定新的动作，WAIT 中的正文也保留。默认 `--timing-mode tail-only` 不再严格重建旧中间切分，因此旧段落重新分配空格不会误伤完整转录。

先用 `filter_tail.py` 检查末尾：真实末尾无标点则保留，即使离音频结束不足 1 秒；末尾有标点时，只有“音频总时长减最后正文 end 严格大于 1000 ms”才保留。整行复制，原音频/正文/标点不改动。只有带标点的尾部必须提供相关可信 end；必需信息有错或音频不可读会记录原因并继续。具体命令见四卡 / 八卡指南。

准备器只生成第一块虚拟音频引用及私有评分元数据，不复制每秒 WAV。既有 `--tail-policy short-open` 仍支持保留截取样本的其他实验；它会调整有效音频范围及末尾标点，和本次“整行过滤后 keep”的策略不同。

过滤后以 `--tail-policy keep --timing-mode tail-only` 准备任务。最后 end 不当作整句话所有字的时间：任务 alignment 为空、不提供 switches 时间条目，全文 CER、局部语种、换人及标点目标仍生效，延迟罚分为 0。若完整参考仍有末尾标点而对应最后 DIRECT 没有，保留原正文，仅关闭该末尾标点的可信监督，句内评分不受影响。需要详细时间监督的另一个实验可显式用 `--timing-mode aligned`，并承担全量对齐校验。末尾间隔只是筛选条件，不保证剩余音频无漏标语音或句末标点一定正确。

~~~bash
bash 02_train.sh /data/models/fourth-sft-merged /data/OmniCommit/gspo04/tasks.jsonl /data/OmniCommit/output/gspo04-g8 \
  --gpu-ids 0,1,2,3 --group-size 8 --micro-batch-size 2 --global-batch-size 32 \
  --train-iters 2000 --save-steps 500 --reward-mode quality_latency --switch-grace-turns 1
~~~

四卡使用 TP2/EP2 训练、TP4 colocated vLLM 采样，LoRA 更新 Thinker 语言模型，冻结声学编码器和对齐层，保留学习率 1e-6、KL 0.01。全局 batch 按候选轨迹计：32/8=4 条录音/步；2000 步是 8000 次录音抽取、64000 条轨迹，2500 步是 10000 次抽取、80000 条轨迹，不等于整个大数据集走完一遍。

八卡按当前 FLEX 06/07 配方使用 `--gpu-ids 0,1,2,3,4,5,6,7 --group-size 8 --micro-batch-size 2 --global-batch-size 64`。训练 TP2/EP2/DP4、两组 TP4 vLLM，每步 8 条录音各 8 个候选。八卡 2000 步共 16000 次录音抽取、128000 条候选。保持 G8/micro2 时不能沿用 B32；当前入口会检查布局。完整命令在运行指南中。

默认 save_total_limit=6，保留本计划全部保存点。实际显存与耗时取决于音频轮数和候选长度。--dry-run 只展示实际框架参数，不分配 GPU、不写文件。确切续训需要保持原来的 train-iters 学习率计划；要训 2500 步应启动时设定。

## 奖励

CER 是主质量项。切换区间另外计算局部 CER 和原词覆盖，检查短段是否被吞、翻译或替换。quality_latency 对 span-first 和有详细时间戳的 aligned 数据计算等待成本。tail-only 没有详细时间监督。

换人位置偏移按归错文字量区分程度；删除新人的开头也计入成本。漏一个换人标记不会机械改变后续全部人的归属。对 aligned 数据，`--switch-grace-turns 1` 给新发言区间一个共享的确认截止轮，不能每个词不断顺延；tail-only 没有该时间效应，也不强制 WAIT。

句子终止符在拼接后的正文中按位置评分，不因一个 DIRECT 只有几个字就罚分；真实短句和正确句号后的新句开头允许出现。标点是受上限约束的辅助项，防止“写错字破坏对齐，比正确文字多句号反而分高”。截取末尾与句内分开处理。错误参考仍会污染奖励，不能靠加大权重修复。正确数字的小数点、正负号、百分号在全文和局部 CER 中保持一致。

本版沿用序列级 GSPO；借鉴固定角色 SA-WER 的归属原则和确认宽限，未宣称复现固定角色身份识别或 token 级局部 advantage。依据、公式、参数取舍见 [REWARD_DESIGN.md](REWARD_DESIGN.md)。

## 保存和直接部署

Fourth 的 SFT merge 完成后，GSPO 启动命令的第一个参数和 Web 启动命令可以指向同一个 HF 目录。GSPO 读取该目录中的训练词表和模型权重。

GSPO 每次同步保存都会产生新权重。`checkpoint-N` 用于续训，`checkpoint-N-merged` 用于部署和评测。导出回调会从该次训练的 SFT 父目录补齐缺失的静态文件，对 Swift 重新保存的 tokenizer 执行与 SFT merge 相同的兼容处理。回调在临时目录核对 tokenizer 和 processor 的词表、协议 ID、模板及音频设置，同时检查目标权重能覆盖协议 ID，核对成功才发布服务文件。

成功写 omnicommit_export_status.json，ready:true 表示静态检查通过。失败打印 [export ERROR] 和 ready:false，保留原生训练结果并继续训练；失败目录不要直接部署。已有缺文件的 Fourth RL 导出可执行：

~~~bash
python3 finalize_export.py /data/models/fourth-sft-merged /data/OmniCommit/output/gspo04-g8/实际版本/checkpoint-500-merged
~~~

第一个目录必须是这次 RL 的准确起点，不能混拷另一个 tokenizer 版本。

## 旧版合并模型的兼容修复

新 merge 的正常启动流程可直接跳过本节。旧目录可能报 `Protocol token is not registered special: <|WAIT|>`，表示 tokenizer 已能读入，该 token 的注册信息缺失。另一个可能的错误是 `special_tokens.keys()` 报 `'list' object has no attribute 'keys'`，表示加载器读取 `extra_special_tokens` 时遇到与其接口不兼容的列表。两种情况都可以对同一份已有 HF 导出运行下面的一次性修复。

在同一个 FLEX-GSPO 环境检查启动命令的第一个模型目录：

~~~bash
python3 repair_tokenizer.py /data/models/fourth-sft-merged
python3 repair_tokenizer.py /data/models/fourth-sft-merged --apply
~~~

第一条只读；第二条先核对全部协议 ID、词表和权重行覆盖，再修复已有 token 的特殊注册。发现缺 token、ID 冲突或权重不完整则拒绝修复。修复保留原有特殊 token，在临时目录重载校验后只写 tokenizer 文件，不改模型权重、模型 config、音频 processor 或训练数据。成功后重新运行原训练命令，不需要重建 tasks。不要在服务或训练进程正在使用该目录时修改 tokenizer。

这类现象可能来自导出元数据或 Transformers 环境差异，不能仅凭日志认定具体版本。上游曾记录新旧特殊 token 字段并存时加载丢失注册的问题：[Transformers #47838](https://github.com/huggingface/transformers/issues/47838)。`rope_parameters` 的警告与这里的显式校验异常是不同信息；不要为消除警告删除 Omni 的 mRoPE 配置。

## 评测与监视

~~~bash
python3 evaluate.py model /data/OmniCommit/test/tasks.jsonl \
  --model /data/OmniCommit/output/gspo04-g8/实际版本/checkpoint-500-merged \
  --backend vllm --switch-grace-turns 1 --output /data/OmniCommit/test/gspo04-step500.jsonl
~~~

用已有独立测试集比较 SFT 和各保存点。评测逐轮解码，不混入 Web 的 VAD/补识别。汇总同时看 CER、切换漏段、归错字符、换人误报/漏报与碎句，不能只看总 reward。另按只有语种切换、只有换人、两者都有、都没有四类分别汇总。当 span-first 或 aligned 数据具有可信详细标注时才解释正确提交延迟，并同时看删除与计时覆盖；tail-only 的未知时间不是零延迟。

TensorBoard 包含 reward、组内奖励相同比例及 CER、语言/换人/标点/时延罚分。rewards/rollouts-*.jsonl 记录逐轮输出及评分，metrics-*.json 是小型累计快照，不保存波形。CPU 测试验证数据/评分/导出契约，不能代替 GPU 训练和真实会议评测。
