#!/usr/bin/env bash
# 只构建 1 秒 SFT。10% 仅保存原始时间戳，留给后续 GSPO。
# 已有 90% 文件时运行 bash run_sft_1s.sh recast /路径/sft.jsonl
# 只有全量文件时运行 bash run_sft_1s.sh all
set -euo pipefail
cd "$(dirname "$0")"

TIMESTAMPS="${TIMESTAMPS:-/data/yb/Code/OmniCommit/Fourth/datasets/timestamps/All_data/Train_data/timestamped.jsonl}"
WORK_DIR="${WORK_DIR:-/data/yb/Code/OmniCommit/Fourth/datasets/sft90_gspo10}"
WORKERS="${WORKERS:-32}"
SEED="${SEED:-20261218}"
SPLIT="$WORK_DIR/split"

split_timestamps() {
    python3 -u Data-Scripts/split_sft_gspo.py "$TIMESTAMPS" --output-dir "$SPLIT" \
        --audio-root "${AUDIO_ROOT:-$(dirname "$TIMESTAMPS")}" --seed "$SEED" --workers "$WORKERS"
}

recast_sft() {
    local input="${1:-$SPLIT/sft.jsonl}" root
    if [[ ! -f "$input" ]]; then
        echo "缺少 90% 时间戳 $input。先运行 bash run_sft_1s.sh split，或用 recast 指定已有文件。" >&2
        return 2
    fi
    # 划分只移动标注，WAV 仍在原目录。外部已有的 90% 文件也可用 AUDIO_ROOT 指定音频目录。
    root="$(dirname "$input")"
    if [[ -z "${AUDIO_ROOT:-}" && "$input" -ef "$SPLIT/sft.jsonl" && -f "$SPLIT/summary.json" ]]; then
        root="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["audio_root"])' "$SPLIT/summary.json")"
    fi
    # 使用 recast_1s 默认的 span 优先和仅换语种延迟一轮规则。
    python3 -u Data-Scripts/recast_1s.py "$input" --audio-root "${AUDIO_ROOT:-$root}" \
        --output-dir "$WORK_DIR/recast" --workers "$WORKERS"
}

case "${1:-recast}" in
    split)   split_timestamps ;;
    recast)  recast_sft "${2:-}" ;;
    all)     split_timestamps; recast_sft ;;
    *) echo "用法: bash run_sft_1s.sh [split | recast [已有90%时间戳.jsonl] | all]" >&2; exit 2 ;;
esac
