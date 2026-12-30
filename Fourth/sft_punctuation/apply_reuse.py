#!/usr/bin/env python3
"""仅应用 audit_reuse 已匹配的判断，另存完整时间戳清单。未匹配切点保持原样。"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter, deque
from pathlib import Path

import artifacts
import orjson
from audit_reuse import FINAL
from reuse_match import REASONS, _same
from switch_rules import candidate_record, comma
from timestamp_edits import apply_edits

from bc_realign.resegment import new_dir

AUDIT_KEYS = (
    "rows",
    "candidates",
    "periods",
    "reusable_points",
    "unmatched_points",
    "kept",
    "to_comma",
    "removed",
)
RESULT_KEYS = ("changed_rows", "skipped_points", "applied_comma", "applied_removal")


def _groups(stream):
    last = 0
    for raw in stream:
        group = orjson.loads(raw)
        line = group["source_line"]
        if type(line) is not int or line <= last or not group["boundaries"]:
            raise ValueError(f"{stream.name} 行号无序、重复或切点为空，原行号 {line}")
        yield group
        last = line


def _jobs(source, good, pending, blocks):
    # Keep untouched lines in the writer. Only candidate rows cross process boundaries.
    streams = [_groups(good), _groups(pending)]
    heads = [next(s, None) for s in streams]
    base = 0
    while lines := source.readlines(2 << 20):
        tasks = {}
        for side, stream in enumerate(streams):
            while heads[side] and heads[side]["source_line"] <= base + len(lines):
                i = heads[side]["source_line"] - base - 1
                tasks.setdefault(i, [lines[i], None, None])[side + 1] = heads[side]
                heads[side] = next(stream, None)
        blocks.append(lines)
        yield tasks
        base += len(lines)
    if any(heads):
        raise ValueError("匹配清单中存在超出时间戳总行数的记录")


def _verify(row, raw, good, pending, counts):
    current = candidate_record(row, raw, counts)
    if not current:
        raise ValueError("已不是句号候选")
    remaining = {p["id"]: p for p in current["boundaries"]}
    trimmed = (row.get("edge_triage") or {}).get("action") == "trim_tail"
    edits = []
    for group in (good, pending):
        if group is None:
            continue
        if group["trimmed"] is not trimmed or any(
            group[key] != current[key] for key in ("sha256", "source_audio", "text")
        ):
            raise ValueError("原始行摘要、音频、上下文或去尾标识与匹配结果不符")
        for point in group["boundaries"]:
            expected = remaining.pop(point["id"], None)
            if not expected or not _same(expected, point):
                raise ValueError("切点重复或位置、语种和原标点不符")
            if group is pending:
                if point["reason"] not in REASONS or "replacement" in point:
                    raise ValueError("待处理切点格式异常")
                counts["unmatched_points"] += 1
                continue
            label, mark = point["decision"], point["replacement"]
            if label == "COMPLETE" and mark == point["original"]:
                counts["kept"] += 1
            elif label == "INCOMPLETE" and mark in ("", comma(point["from"])):
                edits.append(point)
                counts["to_comma" if mark else "removed"] += 1
            else:
                raise ValueError("判断标签或替换标点非法")
            counts["reusable_points"] += 1
    if remaining:
        raise ValueError("两份匹配清单缺少切点")
    return edits


def _block(tasks):
    counts = Counter()
    changes, skipped = {}, []
    for i, (raw, good, pending) in tasks.items():
        line = (good or pending)["source_line"]
        row = orjson.loads(raw)
        try:
            edits = _verify(row, raw, good, pending, counts)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"时间戳第 {line} 行校验失败，{exc}") from exc
        if not edits:
            continue
        try:
            blocked = apply_edits(row, edits)
            reason = "删除句号会清空独立的标注块"
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            # Never publish a partially projected row. Keep its original bytes.
            blocked = edits
            reason = f"标注无法同步，{exc}"
        if blocked:
            counts["skipped_points"] += len(blocked)
            skipped.append(
                {
                    "source_line": line,
                    "ids": [p["id"] for p in blocked],
                    "reason": reason,
                }
            )
        if len(blocked) != len(edits):
            changes[i] = orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE)
            counts["changed_rows"] += 1
            for point in edits:
                if point not in blocked:
                    counts[
                        "applied_comma" if point["replacement"] else "applied_removal"
                    ] += 1
    return changes, counts, skipped


def _write(source, audit, stage, workers, expected):
    counts = Counter(dict.fromkeys(AUDIT_KEYS + RESULT_KEYS, 0))
    blocks = deque()
    next_log = 100000
    with (
        source.open("rb", buffering=4 << 20) as src,
        (audit / "reusable.jsonl").open("rb") as good,
        (audit / "unmatched.jsonl").open("rb") as pending,
        (stage / "timestamped.jsonl").open("xb", buffering=4 << 20) as dest,
        (stage / "skipped.jsonl").open("xb") as log,
    ):
        jobs = _jobs(src, good, pending, blocks)
        for changes, delta, skipped in artifacts.parallel(_block, jobs, workers):
            lines = blocks.popleft()
            for i, raw in changes.items():
                lines[i] = raw
            dest.writelines(lines)
            log.writelines(map(artifacts.encoded, skipped))
            counts.update(delta)
            counts["rows"] += len(lines)
            if counts["rows"] >= next_log:
                print(
                    f"[应用] 已写 {counts['rows']:,}/{expected['rows']:,} 行，"
                    f"变更 {counts['changed_rows']:,} 行，未匹配保留 {counts['unmatched_points']:,} 处",
                    flush=True,
                )
                next_log += 100000
    # candidate_record sees only the two audit streams, not every multilingual row.
    counts.pop("multilingual", None)
    for key in AUDIT_KEYS:
        if counts[key] != expected[key]:
            raise ValueError(
                f"{key} 与匹配报告不符，实际 {counts[key]}，预期 {expected[key]}"
            )
    if (
        counts["applied_comma"] + counts["applied_removal"] + counts["skipped_points"]
        != counts["to_comma"] + counts["removed"]
    ):
        raise ValueError("标点修改数量对账失败")
    return counts


def run(args):
    source, audit, output = args.timestamps, args.audit_dir, args.output_dir
    trim = source.with_name("trim_tail.jsonl")
    files = [
        source,
        audit / "summary.json",
        audit / "reusable.jsonl",
        audit / "unmatched.jsonl",
    ]
    if trim.is_file():
        files.append(trim)
    before = [artifacts.identity(p) for p in files]
    summary = artifacts.load(audit / "summary.json")
    if before[0] != summary["inputs"][0]:
        raise ValueError("当前时间戳的路径、大小或修改时间与匹配时不同")
    print(
        f"[应用] {args.workers} 进程，读取 {source}，未匹配的切点保留原文", flush=True
    )
    with new_dir(output) as stage:
        c = _write(source, audit, stage, args.workers, summary["counts"])
        if trim in files:
            shutil.copyfile(trim, stage / trim.name)
        if before != [artifacts.identity(p) for p in files]:
            raise ValueError("运行期间输入文件发生变化，未发布结果")
        result = {
            "inputs": before,
            "workers": args.workers,
            "counts": c,
            "trim_index": trim in files,
        }
        artifacts.save(stage / "summary.json", result)
        (stage / "report.md").write_text(
            "# 语种切换句号应用结果\n\n"
            f"全量输出 {c['rows']:,} 条录音，其中 {c['changed_rows']:,} 条修改了标点。行序不变。\n\n"
            f"- 匹配 {c['reusable_points']:,} 处，其中原判断保留句号 {c['kept']:,} 处。\n"
            f"- 实际改逗号 {c['applied_comma']:,} 处，删除 {c['applied_removal']:,} 处。\n"
            f"- 未匹配 {c['unmatched_points']:,} 处，全部保留原标点。\n"
            f"- 匹配后无法安全写入 {c['skipped_points']:,} 处，保留原标点，详见 skipped.jsonl。\n\n"
            "未重新推理，未修改音频、时间区间、说话人、语种和去尾标记。训练仍应遵守 edge_triage.keep_audio_ms。\n",
            encoding="utf-8",
        )
    print(
        f"[完成] {c['rows']:,} 行，改逗号 {c['applied_comma']:,} 处，删除 {c['applied_removal']:,} 处，"
        f"未匹配保留 {c['unmatched_points']:,} 处，写入跳过 {c['skipped_points']:,} 处。{output / 'timestamped.jsonl'}"
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--timestamps", type=Path, default=FINAL / "timestamp_final/timestamped.jsonl"
    )
    parser.add_argument("--audit-dir", type=Path, default=FINAL / "punctuation_reuse")
    parser.add_argument(
        "--output-dir", type=Path, default=FINAL / "timestamp_punctuated"
    )
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("进程数必须为正")
    for key in ("timestamps", "audit_dir", "output_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    try:
        return run(args)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
