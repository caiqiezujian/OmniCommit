#!/usr/bin/env python3
"""只读比对新版语种切换句号和旧 Qwen 结果。不读 WAV，不加载模型，不修改标注。"""

from __future__ import annotations

import argparse
import sqlite3
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import artifacts
import orjson
from reuse_match import OLD_FILES, REASONS, build_index, match
from switch_rules import FOURTH, candidate_record

from bc_realign.resegment import new_dir

DATA = FOURTH / "datasets"
FINAL = DATA / "1230"
KEYS = (
    "rows",
    "multilingual",
    "candidates",
    "periods",
    "scan_errors",
    "full_rows",
    "partial_rows",
    "no_reuse_rows",
    "reusable_points",
    "unmatched_points",
    "trimmed_candidates",
    "trimmed_periods",
    "trimmed_reusable",
    "exact",
    "trim_prefix",
    "kept",
    "to_comma",
    "removed",
)


def _block(task):
    """A row belongs to the block containing its first byte, even for UTF-8 text."""
    source, start, stop, uri = task
    counts = Counter()
    results, errors = [], []
    with closing(sqlite3.connect(uri, uri=True)) as db, source.open("rb") as src:
        if start:
            src.seek(start - 1)
            src.readline()
        while src.tell() < stop:
            raw = src.readline()
            if not raw:
                break
            counts["rows"] += 1
            try:
                row = orjson.loads(raw)
                trimmed = (
                    isinstance(row, dict)
                    and (row.get("edge_triage") or {}).get("action") == "trim_tail"
                )
                item = candidate_record(row, raw, counts)
            except (
                ValueError,
                TypeError,
                AttributeError,
                KeyError,
                IndexError,
                OverflowError,
                RecursionError,
            ) as exc:
                counts["scan_errors"] += 1
                errors.append((counts["rows"], str(exc)[:400]))
                continue
            if item:
                good, pending = match(db, item, trimmed)
                results.append((counts["rows"], good, pending))
    return counts, results, errors


def _write(stream, row):
    stream.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))


def _count(group, point, accepted, counts, reasons, pairs):
    pair = pairs[point["from"] + "->" + point["to"]]
    key = "reusable_points" if accepted else "unmatched_points"
    counts[key] += 1
    pair[key] += 1
    pair["periods"] += 1
    if group["trimmed"]:
        counts["trimmed_periods"] += 1
        counts["trimmed_reusable"] += int(accepted)
    if accepted:
        counts[point["match"]] += 1
        action = (
            "kept"
            if point["decision"] == "COMPLETE"
            else "to_comma"
            if point["replacement"]
            else "removed"
        )
        counts[action] += 1
        pair[action] += 1
    else:
        reasons[point["reason"]] += 1
        pair[point["reason"]] += 1


def scan(source, database, output, workers):
    uri = database.as_uri() + "?mode=ro&immutable=1"
    size = source.stat().st_size
    step = artifacts.BLOCK_BYTES
    jobs = (
        (source, start, min(start + step, size), uri) for start in range(0, size, step)
    )
    counts = Counter(dict.fromkeys(KEYS, 0))
    pairs, reasons, samples = defaultdict(Counter), Counter(), Counter()
    print(f"[匹配] {workers} 进程，扫描 {source}", flush=True)
    next_log = 50000
    with ExitStack() as stack:
        good, bad, errors, examples = [
            stack.enter_context((output / name).open("xb"))
            for name in (
                "reusable.jsonl",
                "unmatched.jsonl",
                "scan_errors.jsonl",
                "examples.jsonl",
            )
        ]
        for totals, results, problems in artifacts.parallel(_block, jobs, workers):
            base = counts["rows"]
            counts.update(totals)
            for line, message in problems:
                _write(errors, {"source_line": base + line, "error": message})
            for line, accepted, pending in results:
                counts[
                    "full_rows"
                    if not pending
                    else "partial_rows"
                    if accepted
                    else "no_reuse_rows"
                ] += 1
                counts["trimmed_candidates"] += int((accepted or pending)["trimmed"])
                for group, stream in ((accepted, good), (pending, bad)):
                    if not group:
                        continue
                    group["source_line"] = base + line
                    _write(stream, group)
                    for point in group["boundaries"]:
                        _count(group, point, stream is good, counts, reasons, pairs)
                        kind = point.get("reason") or point["match"]
                        if samples[kind] < 3:
                            _write(examples, dict(group, boundaries=[point]))
                            samples[kind] += 1
            if counts["rows"] >= next_log:
                print(
                    f"[匹配] 已读 {counts['rows']:,} 行，候选 {counts['candidates']:,} 条，"
                    f"可复用 {counts['reusable_points']:,} 处，待处理 {counts['unmatched_points']:,} 处，"
                    f"扫描异常 {counts['scan_errors']:,} 行",
                    flush=True,
                )
                next_log += 50000
    if (
        counts["full_rows"] + counts["partial_rows"] + counts["no_reuse_rows"]
        != counts["candidates"]
        or counts["reusable_points"] + counts["unmatched_points"] != counts["periods"]
        or counts["reusable_points"]
        != counts["kept"] + counts["to_comma"] + counts["removed"]
        or sum(reasons.values()) != counts["unmatched_points"]
    ):
        raise ValueError("录音数或句号数对账失败")
    return counts, reasons, pairs


def _pct(n, total):
    return f"{n / total:.2%}" if total else "—"


def report(output, summary):
    c = summary["counts"]
    old = summary["old_scan"]
    rows = c["partial_rows"] + c["no_reuse_rows"]
    lines = [
        "# 语种切换句号复用审查",
        "",
        f"当前清单 {c['rows']:,} 行，多语 {c['multilingual']:,} 行。含切换句号的候选 {c['candidates']:,} 行，共 {c['periods']:,} 处。",
        f"可直接复用 {c['reusable_points']:,} 处（{_pct(c['reusable_points'], c['periods'])}），待处理 {c['unmatched_points']:,} 处，涉及 {rows:,} 行。",
        f"候选中整行可复用 {c['full_rows']:,} 行，部分可复用 {c['partial_rows']:,} 行，整行不可复用 {c['no_reuse_rows']:,} 行。",
        f"另有 {c['scan_errors']:,} 行扫描异常，见 scan_errors.jsonl。这些行不计入候选和复用率。",
        "",
        f"旧清单候选 {old['candidates']:,} 行，{old['periods']:,} 处。只按当前仍有的候选统计，已过滤或已消失的切点无需判断。",
        "按完整音频路径、合并后的带语种与说话人标签的正文，以及切换位置和原句号核对。忽略旧行号、时间和内部语义分块。",
        f"全文及切点一致并可复用 {c['exact']:,} 处。另有 {c['trim_prefix']:,} 处属于去尾后的严格前缀，要求切点两侧的完整语种和说话人段不变。",
        f"去尾候选共 {c['trimmed_candidates']:,} 行，{c['trimmed_periods']:,} 处，其中可复用 {c['trimmed_reusable']:,} 处。",
        f"按可复用的旧方案，保留句号 {c['kept']:,} 处，改停顿标点 {c['to_comma']:,} 处，删除 {c['removed']:,} 处。未对数据做任何修改。",
        "",
        "## 待处理原因（按句号计，每处只计一次）",
        "",
        "| 原因 | 处数 |",
        "|---|---:|",
    ]
    reasons = summary["reasons"]
    for key in sorted(REASONS, key=lambda k: -reasons.get(k, 0)):
        lines.append(f"| {REASONS[key]} | {reasons.get(key, 0):,} |")
    lines += [
        "",
        "## 按语种方向统计",
        "",
        "| 方向 | 候选句号 | 可复用 | 复用率 | 待处理 | 保留 | 改停顿 | 删除 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, pair in sorted(summary["by_language_pair"].items()):
        n, good = pair["periods"], pair["reusable_points"]
        lines.append(
            f"| {name} | {n:,} | {good:,} | {_pct(good, n)} | {pair['unmatched_points']:,} | "
            f"{pair['kept']:,} | {pair['to_comma']:,} | {pair['removed']:,} |"
        )
    lines += [
        "",
        "reusable.jsonl 和 unmatched.jsonl 按当前行号分组，部分可复用的录音在两份清单中各出现一次，切点不重复。",
        "text 保留完整候选上下文，方括号编号对应原句号。每份清单只处理其 boundaries 中列出的编号。examples.jsonl 按匹配类型或原因各列最多 3 例。",
        "旧推理失败和明确不确定的结果均列入待处理。本次只比较文字和来源，不读取 WAV，不评估实际停顿或重新推理。",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    (output / "summary.json").write_bytes(
        orjson.dumps(summary, option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE)
    )


def run(args):
    source, old, output = args.timestamps, args.old_dir, args.output_dir
    files = [source, *(old / name for name in OLD_FILES)]
    before = [artifacts.identity(p) for p in files]
    if not before[0]["bytes"]:
        raise ValueError("当前时间戳清单为空")
    with new_dir(output) as stage:
        with TemporaryDirectory(dir=stage) as tmp:
            db = Path(tmp) / "review.sqlite3"
            previous = build_index(old, db)
            counts, reasons, pairs = scan(source, db, stage, args.workers)
        if before != [artifacts.identity(p) for p in files]:
            raise ValueError("审查期间输入文件发生变化，未发布结果")
        summary = {
            "inputs": before,
            "workers": args.workers,
            "old_scan": previous["scan"],
            "old_decisions": previous["decisions"],
            "old_sha256": previous["decisions_sha256"],
            "counts": counts,
            "reasons": reasons,
            "by_language_pair": pairs,
        }
        report(stage, summary)
    print(
        f"[完成] 可复用 {counts['reusable_points']:,}/{counts['periods']:,} 处，"
        f"待处理 {counts['unmatched_points']:,} 处，扫描异常 {counts['scan_errors']:,} 行。报告 {output / 'report.md'}"
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--timestamps", type=Path, default=FINAL / "timestamp_final/timestamped.jsonl"
    )
    parser.add_argument(
        "--old-dir", type=Path, default=DATA / "1221/punctuation_review"
    )
    parser.add_argument("--output-dir", type=Path, default=FINAL / "punctuation_reuse")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("进程数必须为正")
    for key in ("timestamps", "old_dir", "output_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    try:
        return run(args)
    except (
        OSError,
        ValueError,
        RuntimeError,
        sqlite3.Error,
        KeyError,
        TypeError,
        AttributeError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
