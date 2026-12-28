#!/usr/bin/env python3
"""按连续语种重标 B/C。复用现有切分，保留交叠和可核验的原始时间戳。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc_realign import parallel


def main(argv=None):
    return parallel.main(argv, switch=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, IndexError, RuntimeError, ValueError, TypeError) as exc:
        sys.exit(f"[错误] {exc}")
