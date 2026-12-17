#!/usr/bin/env bash
# 在 Fourth/ 下执行 bash run_history_mix.sh recast|plan|translate|build|cache|all
# 默认依次生成数据、翻译、回填和准备缓存。不会启动训练，不覆盖现有数据。
set -euo pipefail
cd "$(dirname "$0")"

# 可直接修改下列路径，或在启动前设置同名环境变量。
TIMESTAMPS="${TIMESTAMPS:-/data/yb/Code/OmniCommit/Fourth/datasets/timestamps/All_data/Train_data/timestamped.jsonl}"
WORK_DIR="${WORK_DIR:-/data/yb/Code/OmniCommit/Fourth/datasets/1217/history_mix}"
MT_MODEL="${MT_MODEL:-/data/yb/models/HY-MT1.5-1.8B}"
ASR_MODEL="${ASR_MODEL:-/data/shc/pretrained_models/Qwen3-Omni-30B-A3B-Instruct}"
WORKERS="${WORKERS:-32}"
MT_GPU="${MT_GPU:-0}"
MT_BATCH="${MT_BATCH:-256}"
SEED="${SEED:-20261217}"
# 均以原始时间戳总行数为分母，各组互斥。
TOKEN_PERCENT=3
SENTENCE_PERCENT=5
PARAGRAPH_PERCENT=7
CLEAN="$WORK_DIR/recast"
PLAN="$WORK_DIR/plan"
SFT="$WORK_DIR/sft"

recast_data() {
    python3 -u Data-Scripts/recast_1s.py "$TIMESTAMPS" --output-dir "$CLEAN" --workers "$WORKERS"
}

plan_tasks() {
    python3 -u Data-Scripts/plan_history_mix.py "$CLEAN" "$PLAN" --workers "$WORKERS" --seed "$SEED" \
        --token-percent "$TOKEN_PERCENT" --sentence-percent "$SENTENCE_PERCENT" --paragraph-percent "$PARAGRAPH_PERCENT"
}

translate_tasks() {
    CUDA_VISIBLE_DEVICES="$MT_GPU" python3 -u Data-Scripts/translate_vllm.py "$PLAN/shards" \
        --model "$MT_MODEL" --batch-size "$MT_BATCH"
}

build_data() {
    TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python3 -u Data-Scripts/build_history_intervention.py "$CLEAN/train.1000ms.jsonl" \
        "$PLAN/vllm_translations/translated.jsonl" "$SFT/train.intervention.jsonl" \
        --workers "$WORKERS" --asr-tokenizer "$ASR_MODEL" --plan "$PLAN/input.txt"
}

prepare_cache() {
    python3 -u SFT-Scripts/prepare_packing_cache.py "$SFT/train.intervention.jsonl" \
        --model "$ASR_MODEL" --output "$SFT/train.intervention.cache" --workers "$WORKERS" --max-length 4096
}

case "${1:-all}" in
    recast) recast_data ;;
    plan) plan_tasks ;;
    translate) translate_tasks ;;
    build) build_data ;;
    cache) prepare_cache ;;
    all)
        recast_data
        plan_tasks
        translate_tasks
        build_data
        prepare_cache
        ;;
    *) echo "用法: bash run_history_mix.sh [recast|plan|translate|build|cache|all]" >&2; exit 2 ;;
esac
