# 八卡继续运行，四卡从末尾倒序切分

若要提前腾出八卡打时间戳，已有倒序包可直接转入[分批重标流程](parallel.md)。改走该流程后，跳过本页第 4 步以后的原地合并和八卡补跑。

两台机器独立写各自的目录，无需共享磁盘。导出不会改动八卡的输入、断点或队列。两台机器接近时可能有少量重复计算。脚本会按原始分片和行位置合并结果。

## 1. 八卡机器另开终端，导出尾部分片

```bash
cd /data/yb/Code/OmniCommit
git pull --ff-only origin main
cd Fourth
ps -eo args | grep '[r]esegment.py infer'

python3 -u bc_realign/resegment_share.py export \
  datasets/1224/bc_resegment_work_v3 datasets/1224/bc_4gpu
```

以实际运行的 `infer` 工作目录为准。下文以已恢复的 `bc_resegment_work_v3` 为例。导出脚本核对推理版本，跳过已写断点和临时文件，默认导出其余分片的三分之一（向上取整），为八卡最前面 4 个可能在途的任务留出空间。可用 `--parts 300` 指定数量。导出目录须为原工作目录之外的新目录。

等看到 `[导出完成]`，把整个 `datasets/1224/bc_4gpu` 移到四卡服务器。包内有输入、原分片映射、运行脚本和必需的 Python 源码，不含音频、模型权重或完整的 `merged.jsonl`。保留原始八卡工作目录。

## 2. 四卡机器独立推理

假设移动到了 `/data/yb/bc_4gpu`。使用已安装 vLLM 且能运行原模型的 Python 环境，无须另外拉仓库。两端模型路径可以不同。导出和启动四卡时均逐文件读取模型核对 SHA-256，需要一些磁盘读取时间。

```bash
cd /data/yb/bc_4gpu
python3 -u run_4gpu.py --model /data/yb/models/Qwen3.8-27B
```

默认使用 GPU 0、1、2、3，可传 `--gpus 0,1,2,3`。沿用原 TP、上下文长度和重试预算，每组并发上限默认 256，队列 1024。中断后重复上述命令即可。四卡的 `000000.jsonl` 对应原任务最后一个被选中的分片，原编号保存在清单的 `original` 中。切勿将四卡的 `answers/` 直接覆盖到八卡目录。

## 3. 四卡机器打包结果

```bash
cd /data/yb/bc_4gpu
python3 -u runtime/bc_realign/resegment_share.py status .
python3 -u runtime/bc_realign/resegment_share.py pack . /data/yb/bc_4gpu_results
```

跑完后打包最省事。也可在运行中或提前停止后打包，未写完的临时文件会跳过。再打包请选择新目录。把整个 `bc_4gpu_results` 传回八卡机器的 `Fourth/datasets/1224/bc_4gpu_results`。无需回传输入文件。

## 4. 八卡仍在跑时核对覆盖范围

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u bc_realign/resegment_share.py status \
  datasets/1224/bc_resegment_work_v3 datasets/1224/bc_4gpu_results
```

**看到 `[可以收尾]` 再停八卡**。这表示两边合计未覆盖 0 片、待重试 0 行。任务编号体现领取顺序，不能单看两个终端编号来判断。还没齐时可以保持八卡运行，稍后再查。结果包只反映打包时已写出的断点。

## 5. 八卡原进程退出后合并

若八卡仍在跑，可在原终端按一次 Ctrl+C，等进程退出。合并会获取写锁，原任务仍持锁时会拒绝执行。

```bash
cd /data/yb/Code/OmniCommit/Fourth
python3 -u bc_realign/resegment_share.py merge \
  datasets/1224/bc_resegment_work_v3 datasets/1224/bc_4gpu_results --workers 32
```

脚本先核对推理策略、分片摘要和切分位置，验证全部回传结果后按原编号逐片原子写入。两边均通过时保留八卡切点，四卡成功可补八卡失败行。重复合并同一包不会新增重复行。

**仅当合并提示仍需补齐时**，使用原八卡命令补跑。已通过的行和最终复核行都会跳过。

```bash
python3 -u bc_realign/resegment.py infer datasets/1224/bc_resegment_work_v3 \
  --gpus 0,1,2,3,4,5,6,7 --tp 2 --batch-size 256 --queue-size 1024
```

合并已齐或补跑完成后，仅在八卡机器用原始全量清单执行一次 `finish`。

```bash
python3 -u bc_realign/resegment.py finish \
  datasets/1224/bc_partition_text_v2/merged.jsonl \
  datasets/1224/bc_resegment_work_v3 datasets/1224/bc_resegmented_v3 --workers 32
```

## 可选的单机估时

```bash
python3 -u bc_realign/resegment_eta.py datasets/1224/bc_resegment_work_v3
```

每 60 秒刷新。采样 10 分钟后按最近最多 30 分钟新增的通过和最终复核行数估算。可传 `--initial-rate 18.54` 为前 10 分钟提供参考速度。单机估时不含另一台尚未合并的进度，两机何时合并请看第 4 步。
