#!/usr/bin/env python3
"""离线统计待复核录音中的数字差异。只读已有结果，不运行模型或读取 WAV。"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from contextlib import closing
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_studio.sources import DEFAULT_ROOT
from edge_recheck.number_compare import analyze_batch
from edge_recheck.number_report import FORMS, Audit, write_reports
from edge_recheck.review_input import open_reviews
from edge_recheck.screen import ordered


def _batches(rows):
    while batch := list(islice(rows, 256)):
        yield batch


def run(args):
    audit_dir = args.audit_dir.resolve()
    output = (args.output_dir or audit_dir / "review_numbers").resolve()
    if output.exists():
        raise ValueError(f"为保留原结果，请用 --output-dir 指定新目录。已有 {output}")
    if args.triage_dir and not (args.triage_dir / "review.jsonl").is_file():
        raise ValueError(f"指定的三类导出目录缺少 review.jsonl，{args.triage_dir}")
    print(f"[读取] {audit_dir}，核对待复核范围和首尾报告", flush=True)
    info, rows = open_reviews(audit_dir, args.triage_dir, edge_only=args.edge_only)
    stats = Audit(info, args.examples)
    print(
        f"[范围] {info['scope']}，共 {info['total']:,} 条，{args.workers} 进程，每组最多 {args.examples} 例",
        flush=True,
    )
    started = monotonic()
    step = 5000
    with closing(rows):
        for cases in ordered(analyze_batch, _batches(rows), args.workers):
            for case in cases:
                stats.add(case)
            n = stats.total
            if n >= step or n == info["total"]:
                print(
                    f"[统计] {n:,}/{info['total']:,} 条，数字序列不同 {stats.all['flags']['number_diff']:,} 条，"
                    f"合并后窗口 ITN 一致 {stats.all['issues']['join_exact']:,} 条，耗时 {monotonic() - started:.1f}s",
                    flush=True,
                )
                step += 5000
    summary, examples = stats.results()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".number-audit-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        write_reports(stage, summary, examples)
        if output.exists():
            raise ValueError(f"输出目录已存在 {output}")
        stage.rename(output)
    print(
        f"[完成] {stats.total:,} 条，{len(stats.languages)} 种标注语种（含未知），抽样去重后 {len(examples):,} 条"
    )
    for k, count in stats.all["forms"].most_common(5):
        print(f"  {FORMS[k]}　{count:,} 条")
    print(f"[报告] {output / 'report.md'}")
    print(f"[回传] {output / 'share.zip'}（包含原文与 ASR 抽样，请留意敏感内容）")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--audit-dir",
        type=Path,
        default=DEFAULT_ROOT.parent / "timestamp_audit",
        help="包含 edge_recheck/report 和 zero_asr 的审查根目录",
    )
    source = p.add_mutually_exclusive_group()
    source.add_argument("--triage-dir", type=Path, help="三类清单导出目录，自动查找审查根目录同级的 triage")
    source.add_argument(
        "--edge-only", action="store_true", help="仅统计原首尾报告 review.jsonl，范围与最终网站不同"
    )
    p.add_argument("--workers", type=int, default=32, help="统计进程数，默认 32")
    p.add_argument(
        "--examples", type=int, default=3, help="每个语种下每种主类型和每种表达形式各抽几例，默认 3"
    )
    p.add_argument("--output-dir", type=Path, help="新输出目录，默认审查根目录下的 review_numbers")
    args = p.parse_args(argv)
    if not 1 <= args.workers <= 128 or not 1 <= args.examples <= 100:
        p.error("--workers 范围为 1 至 128，--examples 范围为 1 至 100")
    try:
        run(args)
    except (OSError, ValueError, sqlite3.Error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
