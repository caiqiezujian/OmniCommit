#!/usr/bin/env python3
"""八卡复用已切好的 27B 短语，运行 Qwen 原生时间戳，按原映射恢复语种、说话人及混音路径。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc_realign import parallel


def main(argv=None):
    return parallel.main(argv, native=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, IndexError, RuntimeError, ValueError, TypeError) as exc:
        sys.exit(f"[错误] {exc}")
