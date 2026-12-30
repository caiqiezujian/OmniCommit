#!/usr/bin/env python3
"""用已保存的首尾转录重新划分最终待复核集。零推理、不读取音频、不修改旧清单。"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections import deque
from contextlib import ExitStack, closing
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import orjson

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_studio.sources import (
    DEFAULT_ROOT,
    audio_name,
    fingerprint,
    read_at,
    sha,
    timed,
)
from data_studio.triage_export import apply_decision
from edge_recheck.rejudge_policy import batch, decision
from edge_recheck.rejudge_report import ACTIONS, publish
from edge_recheck.review_input import open_reviews
from edge_recheck.screen import ordered


def _tasks(rows, pending, min_ms):
    # Preserve the original exported bytes in the parent only. Pool returns
    # batches in order and bounds in-flight work to twice the worker count.
    tasks = []
    for row in rows:
        pending.append((row["line"], row.pop("_review_raw", None)))
        tasks.append(row)
        if len(tasks) == 32:
            yield tasks, min_ms
            tasks = []
    if tasks:
        yield tasks, min_ms


def _stamp(row, original):
    action = row["action"]
    meta = {
        "bucket": {"drop": "filtered", "review": "review"}.get(action, "usable"),
        "action": action,
        "reason": row["reason"],
        "explanation": row["explanation"],
    }
    if action == "trim_tail":
        win = row["second"]
        blocks = [
            "".join(p["text"] for p in group)
            for _, group in groupby(timed(original), key=lambda p: p["parent"])
        ]
        if len(blocks) != win["block_count"] or blocks[win["first_block"] - 1 :] != win["blocks"]:
            raise ValueError("复跑末块和原文不符")
        meta["trim"] = row["trim"]
    return apply_decision(original, meta, row["line"])


def _checked(row, raw, source, export):
    """Verify a proposed trim against the real outer blocks before counting it."""
    trim = row["action"] == "trim_tail"
    if not export and not trim:
        return row, None
    if raw is not None:
        original = orjson.loads(raw)
        meta = original.pop("edge_triage")
        if meta["source_line"] != row["line"] or meta["bucket"] != "review":
            raise ValueError(f"第 {row['line']} 行导出记录错位")
    elif trim and source is not None and type(row.get("offset")) is int and row["offset"] >= 0:
        raw = read_at(source, row["offset"])
        if sha(raw) != row["source_sha256"]:
            raise ValueError(f"第 {row['line']} 行原始时间戳摘要不一致")
        original = orjson.loads(raw.removeprefix(b"\xef\xbb\xbf"))
        if audio_name(original) != row["audio"]:
            raise ValueError(f"第 {row['line']} 行原音频不一致")
    elif export:
        raise ValueError("缺少对应的待复核时间戳清单")
    else:
        return decision(row, "review", "source_missing"), None
    try:
        result = _stamp(row, original)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError):
        if not trim:
            raise
        row = decision(row, "review", "invalid_prefix")
        result = _stamp(row, original)
    return row, result


def _classifications(folder, info, rows):
    started = monotonic()
    expected = info["total"]
    pending = deque()
    streams = {}
    total, allowed, trimmed, following = 0, 0, 0, 5000
    with ExitStack() as stack:
        source = None
        if info["mode"] == "website":
            source = stack.enter_context(Path(info["source"]).open("rb"))
        if info["export_timestamps"]:
            target = folder / "timestamps"
            target.mkdir()
            streams = {k: stack.enter_context((target / (k + ".jsonl")).open("xb")) for k in ACTIONS}
        tasks = _tasks(rows, pending, info["min_keep_ms"])
        batches = stack.enter_context(closing(ordered(batch, tasks, info["workers"])))
        for results in batches:
            for row in results:
                n, raw = pending.popleft()
                if n != row["line"]:
                    raise ValueError(f"待复核原始第 {n} 行并行结果错位")
                row, timestamp = _checked(row, raw, source, bool(streams))
                if streams:
                    streams[row["action"]].write(orjson.dumps(timestamp, option=orjson.OPT_APPEND_NEWLINE))
                total += 1
                allowed += row["action"] == "keep"
                trimmed += row["action"] == "trim_tail"
                yield row
            if total >= following or total == expected:
                elapsed = max(0.001, monotonic() - started)
                print(
                    f"[重判] {total:,}/{expected:,} 条，完整保留 {allowed:,}，去尾 {trimmed:,}，"
                    f"{total / elapsed:.1f} 条/s，预计剩余 {(expected - total) * elapsed / total / 60:.1f} 分钟",
                    flush=True,
                )
                following += 5000
    if pending:
        raise ValueError("并行任务中有未返回的待复核记录")


def run(args):
    root = args.audit_dir.resolve()
    output = (args.output_dir or root / "review_rejudge").resolve()
    if output.exists():
        raise ValueError(f"输出已存在 {output}，请用 --output-dir 指定新目录")
    triage = args.triage_dir or root.parent / "triage"
    if (args.export_timestamps or args.triage_dir) and not (triage / "review.jsonl").is_file():
        raise ValueError(
            f"缺少 {triage / 'review.jsonl'}，请指定三类清单目录，或不导出时间戳直接按网站规则统计"
        )
    print(f"[读取] {root}，只处理最终待复核清单", flush=True)
    inputs = [
        root / "edge_recheck/report" / name for name in ("summary.json", "review.jsonl", "trim_tail.jsonl")
    ]
    inputs += [triage / "summary.json", triage / "review.jsonl"]
    before = {p: fingerprint(p) for p in inputs if p.is_file()}
    info, rows = open_reviews(root, args.triage_dir, include_export=True)
    with closing(rows):
        if args.expect_rows is not None and info["total"] != args.expect_rows:
            raise ValueError(f"待复核数量为 {info['total']:,}，预期 {args.expect_rows:,}，请核对清单")
        info.update(
            workers=args.workers, min_keep_ms=args.min_keep_ms, export_timestamps=args.export_timestamps
        )
        print(f"[范围] {info['scope']}，共 {info['total']:,} 条，{args.workers} 进程，不读取 WAV", flush=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=".rejudge-") as tmp:
            folder = Path(tmp) / "result"
            folder.mkdir()
            with closing(_classifications(folder, info, rows)) as decisions:
                summary = publish(folder, decisions, info, args.examples)
            if any(fingerprint(p) != sig for p, sig in before.items()):
                raise ValueError("处理期间上游报告发生变化，停止发布")
            if output.exists():
                raise ValueError(f"输出目录已存在 {output}")
            folder.rename(output)
    print("[完成] " + "，".join(f"{name} {summary['counts'][key]:,}" for key, name in ACTIONS.items()))
    print(f"[报告] {output / 'report.md'}")
    if args.export_timestamps:
        print(f"[四类时间戳] {output / 'timestamps'}（仅本次待复核子集）")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--audit-dir",
        type=Path,
        default=DEFAULT_ROOT.parent / "timestamp_audit",
        help="含 edge_recheck/report 的审查目录",
    )
    p.add_argument("--triage-dir", type=Path, help="三类导出目录，默认审查目录同级的 triage")
    p.add_argument("--output-dir", type=Path, help="新目录，默认审查目录下的 review_rejudge")
    p.add_argument("--workers", type=int, default=32, help="CPU 统计进程数，默认 32")
    p.add_argument("--min-keep-ms", type=int, default=3000, help="去尾后最小标注跨度，默认 3000 ms")
    p.add_argument("--examples", type=int, default=3, help="每个动作、语种、原因组合的抽样上限，默认 3")
    p.add_argument("--expect-rows", type=int, help="核对待复核总数，防止选错批次")
    p.add_argument(
        "--export-timestamps", action="store_true", help="同时导出本批四类时间戳子集，需三分类导出"
    )
    args = p.parse_args(argv)
    if not 1 <= args.workers <= 128 or not 0 <= args.examples <= 100 or args.min_keep_ms <= 0:
        p.error("进程数应为 1 到 128，抽样数为 0 到 100，最小保留时长须为正")
    try:
        return run(args)
    except (OSError, ValueError, sqlite3.Error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
