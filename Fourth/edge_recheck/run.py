#!/usr/bin/env python3
"""首轮全量首尾复核之后，ITN 预筛、仅复跑剩余末尾、生成独立处置建议。"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_studio.sources import DEFAULT_ROOT
from edge_recheck import screen

AUDIT = DEFAULT_ROOT.parent / "timestamp_audit"


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=("all", "prepare", "infer", "report"),
        help="默认依次执行预筛、复跑、判定。也可单步执行",
    )
    p.add_argument(
        "--edges-dir", type=Path, default=AUDIT / "edge_asr", help="首轮任务目录，包含 full 和 plan.json"
    )
    p.add_argument("--output-dir", type=Path, default=AUDIT / "edge_recheck")
    p.add_argument("--asr-model", type=Path, default=Path("/data/yb/models/Qwen3-ASR-1.7B"))
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--workers", type=int, default=32, help="预筛和判定进程数，复跑时为所有卡合计预读线程数")
    p.add_argument("--batch-size", type=int, default=1024, help="每卡 ASR 批量上限")
    p.add_argument("--audio-budget-seconds", type=int, default=3072, help="每卡每批按补齐长度计的秒数上限")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--block-rows", type=int, default=1024, help="复跑断点分片大小")
    p.add_argument("--context-ms", type=int, default=8000, help="从末段时间戳结束点向前取的上下文")
    p.add_argument("--short-ms", type=int, default=5000, help="末尾异常且音频不超过此值，直接建议排除")
    p.add_argument("--min-keep-ms", type=int, default=3000, help="去尾后至少保留的标注跨度")
    args = p.parse_args(argv)
    args.gpus = [s.strip() for s in args.gpus.split(",")]
    if not all(s.isdecimal() for s in args.gpus) or len(set(map(int, args.gpus))) != len(args.gpus):
        p.error("请指定不重复的 GPU 编号")
    if (
        not 1 <= args.workers <= 128
        or min(
            args.batch_size, args.audio_budget_seconds, args.block_rows, args.max_new_tokens, args.min_keep_ms
        )
        < 1
    ):
        p.error("请使用 1～128 个 worker，批量、预算、分片、生成上限与保留时长须为正数")
    if args.short_ms < 0 or not 1000 <= args.context_ms <= 20000:
        p.error("短音频阈值须非负，上下文范围为 1000～20000 ms")
    args.edges_dir = args.edges_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.asr_model = args.asr_model.resolve()
    return args


def run(args):
    for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[env] = "1"
    src, parts = screen.inputs(args)
    print(f"[输入] {src.path}，共 {src.total:,} 条\n[输出] {args.output_dir}", flush=True)
    with screen.workspace(args, src) as identity:
        state = screen.prepare(args, src, parts, identity)
        counts = state["counts"]
        print(
            f"[预筛完成] 候选 {counts.get('candidates', 0):,} 条，"
            f"需要二次识别 {counts.get('tail_unresolved', 0):,} 条",
            flush=True,
        )
        if args.stage == "prepare":
            return state
        from edge_recheck import infer

        infer.launch(args, src, state)
        if args.stage == "infer":
            print("[复跑完成] 请运行 report 生成处置建议", flush=True)
            return
        from edge_recheck import report

        return report.publish(args, src, state)


if __name__ == "__main__":
    try:
        run(parse())
    except KeyboardInterrupt:
        sys.exit("\n[中断] 已保留完整复跑分片。用原命令继续。")
    except (OSError, RuntimeError, ValueError, KeyError, sqlite3.Error) as exc:
        sys.exit(f"[错误] {exc}")
