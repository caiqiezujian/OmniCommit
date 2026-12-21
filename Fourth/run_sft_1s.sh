#!/usr/bin/env bash
# 默认全量追加三份数据，不再划分 GSPO。也可直接传入三个路径。
# bash run_sft_1s.sh 主集.jsonl 术语.jsonl residual_20000
set -euo pipefail
cd "$(dirname "$0")"

TIMESTAMPS="${TIMESTAMPS:-$PWD/datasets/1221/timestamped.background.jsonl}"
TERMS_JSONL="${TERMS_JSONL:-/data/data_process/yb/multilingual_asr/data/TTS-terms-2/timestamped.jsonl}"
RESIDUAL_DIR="${RESIDUAL_DIR:-$PWD/datasets/sft90_gspo10_1128/residual_20000}"
WORK_DIR="${WORK_DIR:-$PWD/datasets/1221/sft_full}"
WORKERS="${WORKERS:-32}"
PYTHON="${PYTHON:-python3}"

case "${1:-}" in
    recast)
        # 兼容单独重铸主集的用法。
        input="${2:-$TIMESTAMPS}"
        exec "$PYTHON" -u Data-Scripts/recast_1s.py "$input" --audio-root "${AUDIO_ROOT:-$(dirname "$input")}" \
            --output-dir "$WORK_DIR/recast" --workers "$WORKERS" --focused-prompt ;;
    all|full) shift ;;
esac
if (( $# != 0 && $# != 3 )); then
    echo "用法 bash run_sft_1s.sh [主集.jsonl 术语.jsonl residual_20000]，或 bash run_sft_1s.sh recast [主集.jsonl]" >&2
    exit 2
fi
exec "$PYTHON" -u Data-Scripts/build_full_sft.py "${1:-$TIMESTAMPS}" "${2:-$TERMS_JSONL}" \
    "${3:-$RESIDUAL_DIR}" --output-dir "$WORK_DIR" --workers "$WORKERS"
