#!/usr/bin/env bash
# 从 Fourth 已划分的 10% 原始时间戳构建任务。不会重抽，也不会写入 SFT 目录。
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
data="$here/../Fourth/datasets"
if [[ -z "${WORK_DIR:-}" ]]; then
    WORK_DIR="$data/sft90_gspo10_1128"
    if [[ ! -f "$WORK_DIR/split/gspo.jsonl" && -f "$data/sft90_gspo10/split/gspo.jsonl" ]]; then
        WORK_DIR="$data/sft90_gspo10"
    fi
fi
prepared="${GSPO_DIR:-$WORK_DIR/gspo_1s}"
dataset="${GSPO_TRAIN:-$prepared/train.jsonl}"
output="${RUN_DIR:-$here/../output/gspo_span_1s}"
python="${PYTHON:-python3}"
action="${1:-help}"
if (( $# )); then shift; fi
case "$action" in
    prepare)
        # 单进程读写，多个工作进程并行读取音频头并对齐时间戳。
        export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
        exec "$python" -u "$here/prepare_data.py" "$WORK_DIR/split/gspo.jsonl" \
            --from-split --workers "${WORKERS:-32}" --output "$prepared/train.jsonl" \
            --rejects "$prepared/rejects.jsonl" --summary "$prepared/summary.json" "$@"
        ;;
    check-data|plan|check|train)
        flags=()
        if [[ "$action" == check-data ]]; then
            model="-"
            flags+=(--check-data)
        else
            if [[ $# -lt 1 || "$1" == -* ]]; then
                echo "请在 $action 后提供 SFT 已合并的 HF 模型目录。" >&2
                exit 2
            fi
            model="$1"
            shift
            if [[ "$action" == plan ]]; then flags+=(--dry-run); fi
            if [[ "$action" == check ]]; then flags+=(--check-only); fi
        fi
        echo "[GSPO] $action  数据 $dataset" >&2
        exec "$python" -u "$here/train_gspo.py" "$model" "$dataset" "$output" \
            --require-span-first --gpu-ids "${CUDA_VISIBLE_DEVICES:-0,1,2,3}" \
            --reward-mode quality_latency --switch-grace-turns 1 "${flags[@]}" "$@"
        ;;
    *)
        echo "用法  bash run_gspo.sh prepare | check-data | plan 模型目录 | check 模型目录 | train 模型目录"
        echo "目录  WORK_DIR=$WORK_DIR  GSPO_DIR=$prepared  RUN_DIR=$output"
        [[ "$action" == help ]] || exit 2
        ;;
esac
