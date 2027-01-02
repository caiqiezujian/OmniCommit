# 实验三 · 音频投影与切换标签加权

在原来的八卡 Megatron-SWIFT 3.x 训练环境中运行。等基线训练释放 GPU 后再启动。两次启动都读取原始 MCore 基座及同一个 Fourth 缓存，不继承试跑权重，也不改基线脚本。每次指定新的输出目录。

## 试跑（可选）

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
git pull --ff-only origin main
bash SFT-Scripts/train_sft_exp3.sh pilot \
  /data/yb/models/qwen3_omni_mcore_3.12.1 \
  /data/yb/Code/OmniCommit/Fourth/datasets/1230/train_pipeline/v2/final_with_hints/train.cache \
  /data/yb/Code/OmniCommit/output/sft-1230-exp3-pilot \
  --gpu-ids 0,1,2,3,4,5,6,7
cat /data/yb/Code/OmniCommit/output/sft-1230-exp3-pilot/exp3_verified.json
~~~

试跑只走 3 个优化步，global batch 为 64。准备阶段仍需读取缓存长度、计算 packing 方案并加载模型。也可以直接启动正式训练，首次保存时会自动验证。试跑时关注以下信号。

- checkpoint 应为 checkpoint-3，first_save_change_tokens 应大于零，first_save_loss_errors 应为零。
- projector_peak_grad_norms 记录保存进程上两层权重的梯度范数峰值。程序检查梯度有限且非零、权重确实更新，并逐项比对导出的音频投影张量与内存中的值。
- 没有监督到任何切换标签、训练接口不匹配或保存缺失时会报错。请保留错误日志。试跑只验证训练链路，效果要用独立音频评测。

## 正式训练

~~~bash
cd /data/yb/Code/OmniCommit/Fourth
git pull --ff-only origin main
mkdir -p logs
nohup bash SFT-Scripts/train_sft_exp3.sh full \
  /data/yb/models/qwen3_omni_mcore_3.12.1 \
  /data/yb/Code/OmniCommit/Fourth/datasets/1230/train_pipeline/v2/final_with_hints/train.cache \
  /data/yb/Code/OmniCommit/output/sft-1230-exp3-full-bs2992 \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  > logs/train_sft_1230_exp3_bs2992.log 2>&1 < /dev/null &
tail -f logs/train_sft_1230_exp3_bs2992.log
~~~

正式训练 1 个 epoch，global batch 2992（16 × 187），每 50 步保存。两种模式都使用 4096 packing、FlashAttention、micro batch 2、EP 2、学习率 1e-4。显存不足时可在启动命令中加上 --micro-batch-size 1，全局 batch 不变。默认端口 29683，可通过 EXP3_MASTER_PORT 更改。

## 实现与复核范围

- 语言模型使用 LoRA Rank 32、Alpha 128，词嵌入与输出层沿用全量更新。音频塔仅 proj1、proj2 通过 modules_to_save 全量训练。freeze_aligner 保持 true 以排除通用多模态 LoRA 目标，避免同时训练视觉 merger。见 [SWIFT 的 Qwen3-Omni 层定义](https://github.com/modelscope/ms-swift/blob/v3.12.1/swift/megatron/model/mm_gpt/qwen3_vl.py#L36-L42)。
- 仅实验入口加载专用插件。沿用原来的模板、热词和历史正文掩码，直接在 [Megatron 逐 Token 损失计算](https://github.com/modelscope/ms-swift/blob/v3.12.1/swift/megatron/trainers/trainer.py#L49-L77) 时，对已经移位的有效 SPK_CHANGE 标签乘 3。保留原始有效 Token 数分母，其他位置的系数不变。轮内多次切换逐个计算。换语种也会产生这个标签。
- 第一份检查点前校验真实 loss 总和及有效 Token 数。每次保存检查 LoRA 配置和音频投影权重。输出目录的 exp3_verified.json 指向最近验证通过的检查点，梯度与标签统计始终来自首次保存前的训练。
- 本实验同时调整多个因素。与基线比较时使用相同测试音频、提示和解码参数，分别查看误翻译、同语种换人及跨语种切换的漏报和误报、切换后首词缺失以及 CER/WER。
