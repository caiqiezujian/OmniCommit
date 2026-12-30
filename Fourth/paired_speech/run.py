#!/usr/bin/env python3
"""从单人中文 WAV 和同名文本生成语义切分及带时间戳的清单。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bc_realign.resegment import exclusive
from paired_speech import align, collect, segment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, module, desc in (
        ("collect", collect, "扫描同名文件，预览、复制或移动 WAV，生成 pairs.jsonl"),
        ("segment", segment, "用本地 Qwen 和 vLLM 切分原文，生成 segmented.jsonl"),
        ("align", align, "用 Qwen3-ForcedAligner 对齐原音频，生成 timestamped.jsonl"),
    ):
        command = stages.add_parser(name, help=desc, description=desc)
        command.add_argument(
            "--work-dir", type=Path, required=True, help="本批独立工作目录，三步共用"
        )
        module.add_arguments(command)
        command.set_defaults(handler=module.run)
    args = parser.parse_args(argv)
    args.work_dir = args.work_dir.expanduser().resolve()
    try:
        if args.stage == "collect":
            args.work_dir.mkdir(parents=True, exist_ok=True)
        if not args.work_dir.is_dir():
            raise ValueError(f"缺少工作目录 {args.work_dir}，请先完成 collect")
        with exclusive(args.work_dir):
            args.handler(args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
