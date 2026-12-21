#!/usr/bin/env bash
# 在原有的 ms-swift 3.12.1 + Megatron 镜像中运行。相对路径从本目录开始。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# 首次使用主要核对这里的路径。HF 目录提供分词器和音频处理器，MCore 目录提供同一基座的权重。
TRAIN_FILE="${TRAIN_FILE:-$PWD/datasets/train.jsonl}"
HF_MODEL="${HF_MODEL:-/data/shc/pretrained_models/Qwen3-Omni-30B-A3B-Instruct}"
MCORE_MODEL="${MCORE_MODEL:-/data/yb/models/qwen3_omni_mcore_3.12.1}"
CACHE_DIR="${CACHE_DIR:-$PWD/datasets/train.cache}"
OUTPUT_DIR="${OUTPUT_DIR:-$PWD/outputs/offline-sft}"

CACHE_WORKERS="${CACHE_WORKERS:-32}"                 # CPU 并行编码数
GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
PACK_LENGTH="${PACK_LENGTH:-4096}"                  # 每包上限，含音频、指令和正文
MICRO_BATCH="${MICRO_BATCH:-2}"                     # 每卡每个微批的包数
TARGET_STEPS="${TARGET_STEPS:-200}"                 # 一轮训练的目标更新次数
GLOBAL_BATCH="${GLOBAL_BATCH:-0}"                   # 0 按实际打包数自动计算
SAVE_INTERVAL="${SAVE_INTERVAL:-20}"

export ENABLE_AUDIO_OUTPUT=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
# 两个阶段都采用基座处理器的采样率，避免继承其他实验的重采样设置。
unset SAMPLING_RATE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cache() {
  CUDA_VISIBLE_DEVICES="" python3 -u offline_cache.py "$TRAIN_FILE" \
    --model "$HF_MODEL" --cache "$CACHE_DIR" --workers "$CACHE_WORKERS"
}

launch() {
  python3 -u train.py --cache "$CACHE_DIR" --model "$HF_MODEL" --mcore "$MCORE_MODEL" \
    --output "$OUTPUT_DIR" --gpu-ids "$GPU_IDS" --pack-length "$PACK_LENGTH" \
    --micro-batch "$MICRO_BATCH" --global-batch "$GLOBAL_BATCH" \
    --target-steps "$TARGET_STEPS" --save-interval "$SAVE_INTERVAL" "$@"
}

if (( $# > 1 )); then echo "修改顶部配置或使用环境变量指定路径和参数" >&2; exit 2; fi
case "${1:-all}" in
  cache) cache && launch --plan-only ;;
  plan)  launch --plan-only ;;
  train) launch ;;
  all)   cache && launch ;;
  *) echo "用法 bash run.sh [cache|plan|train|all]" >&2; exit 2 ;;
esac
