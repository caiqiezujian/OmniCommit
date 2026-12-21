#!/usr/bin/env bash
# 和 Fourth 一样依次传 HF 基座、LoRA、最终输出目录，再加 --gpu-ids 0,1
# 也可只传一个步数，例如 GPU_IDS=0,1 bash merge_lora.sh 200
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# OUTPUT_DIR 与 run.sh 的训练输出目录同义。留空时查找服务器训练目录和 run.sh 默认目录。
# HF_MODEL 留空时优先读训练时的 args.json。MERGE_DIR 下按 checkpoint-步数 分开保存。
MERGE_DIR="${MERGE_DIR:-$here/../output/offline-asr-merged}"
export CUDA_VISIBLE_DEVICES="${GPU_IDS:-${CUDA_VISIBLE_DEVICES-0,1}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

options=(--output-root "$MERGE_DIR")
if [[ -n "${OUTPUT_DIR:-}" ]]; then options+=(--train-dir "$OUTPUT_DIR"); fi
if [[ -n "${HF_MODEL:-}" ]]; then options+=(--base "$HF_MODEL"); fi
exec "${PYTHON:-python3}" -u "$here/merge_lora.py" "${options[@]}" "$@"
