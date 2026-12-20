#!/usr/bin/env python3
"""Prepare FLEX-style online GSPO rows from OmniCommit full-recording JSONL."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from itertools import islice
from pathlib import Path

from asr_gspo.data import prepare_record, validate_chunk_ms


@contextmanager
def staged_output(destination, *, publish_empty=True):
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(mode="wt", encoding="utf-8", newline="\n", dir=destination.parent,
                                         prefix=destination.name + ".", suffix=".partial", delete=False)
    try:
        with handle:
            yield handle
        if publish_empty or os.stat(handle.name).st_size:
            os.replace(handle.name, destination)
    finally:
        Path(handle.name).unlink(missing_ok=True)


def source_rows(stream, line_map, expected):
    """Check the original timestamp line map in lockstep with split/gspo.jsonl."""
    previous = count = 0
    for count, raw in enumerate(stream, 1):
        origin = count
        if line_map is not None:
            value = line_map.readline().strip()
            if not value.isdigit() or int(value) <= previous:
                raise ValueError(f"gspo.lines.txt 缺行或乱序，分区第 {count} 行")
            previous = origin = int(value)
        yield count, origin, raw
    if line_map is not None and (line_map.readline() or count != expected):
        raise ValueError(f"gspo.jsonl 与划分清单不匹配，预期 {expected} 行，读到 {count} 行")


def convert_batch(batch, root, args):
    converted = []
    for line, origin, raw in batch:
        try:
            record = json.loads(raw.decode("utf-8-sig" if line == 1 else "utf-8"))
            row = prepare_record(record, root, args.chunk_ms, args.max_turns,
                                 tail_policy=args.tail_policy, timing_mode=args.timing_mode)
            task = json.loads(row["asr_task"])
            if args.from_split:
                task.update(gspo_line=line, timestamp_line=origin)
                row["asr_task"] = json.dumps(task, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            encoded = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            encoded.encode("utf-8")
            stats = Counter()
            if any(unit.get("end_ms") is not None for unit in task["alignment"]):
                stats["has_reference_end"] = 1
            elif task.get("switches"):
                stats["switch_onset_without_reference_end"] = 1
            else:
                stats["no_reference_end_or_switch"] = 1
            stats["mode_" + task["timing_mode"]] = 1
            stats["audio_turns"] = len(task["chunks"])
            stats.update(task.get("span_counts", {}))
            stats["language_changes"] = len(task.get("language_changes", []))
            stats["speaker_only_changes"] = len(set(task.get("physical_speaker_changes", []))
                                                 - set(task.get("language_changes", [])))
            result = (task["id"], task["bucket"], encoded, stats)
        except (ValueError, OSError, RuntimeError, OverflowError, TypeError, RecursionError,
                KeyError, IndexError, AttributeError, ZeroDivisionError) as exc:
            converted.append((line, origin, None, f"{type(exc).__name__}: {exc}"))
        else:
            converted.append((line, origin, result, None))
    return converted


def converted_rows(rows, root, args):
    # Bounded producer window. Preserve source order and deterministic duplicate handling.
    if args.workers == 1:
        for item in rows:
            yield from convert_batch([item], root, args)
        return
    pending = deque()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while batch := list(islice(rows, 16)):
            pending.append(pool.submit(convert_batch, batch, root, args))
            if len(pending) >= 2 * args.workers:
                yield from pending.popleft().result()
        for future in pending:
            yield from future.result()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, help="Base for relative audio paths (default: input directory)")
    parser.add_argument("--chunk-ms", default=1000, type=int)
    parser.add_argument("--max-turns", default=65, type=int,
                        help="Maximum number of rollout turns including EOF (default: %(default)s)")
    parser.add_argument("--tail-policy", choices=("keep", "short-open", "annotated-prefix"), default="keep",
                        help="Keep full source audio/text by default; open-tail policies require aligned timing mode")
    parser.add_argument("--timing-mode", choices=("tail-only", "aligned", "span-first"))
    parser.add_argument("--from-split", action="store_true",
                        help="Read Fourth split/gspo.jsonl with summary.json and gspo.lines.txt, use 1 s span-first")
    parser.add_argument("--workers", type=int, default=1, help="Parallel CPU processes for preparation")
    parser.add_argument("--summary", type=Path, help="Write preparation statistics as JSON")
    parser.add_argument("--skip-invalid", action="store_true", help="Continue after invalid input rows")
    parser.add_argument("--rejects", type=Path, help="Write skipped row numbers and reasons here (implies --skip-invalid)")
    args = parser.parse_args(argv)
    args.timing_mode = args.timing_mode or ("span-first" if args.from_split else "tail-only")
    if args.workers < 1:
        parser.error("--workers must be positive")
    metadata = {}
    sidecars = []
    if args.from_split:
        if args.input.name != "gspo.jsonl" or args.chunk_ms != 1000 or args.timing_mode != "span-first":
            parser.error("--from-split requires Fourth gspo.jsonl, 1000 ms and span-first")
        sidecars = [args.input.with_name(name) for name in ("summary.json", "gspo.lines.txt")]
        try:
            metadata = json.loads(sidecars[0].read_text(encoding="utf-8"))
            if not isinstance(metadata["audio_root"], str) or type(metadata["gspo_rows"]) is not int:
                raise ValueError("invalid audio_root or gspo_rows")
            if not sidecars[1].is_file():
                raise FileNotFoundError(sidecars[1])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"请使用 split_sft_gspo.py 生成的原始分区和清单。{exc}")
    try:
        validate_chunk_ms(args.chunk_ms)
    except ValueError as exc:
        parser.error(str(exc))
    if args.max_turns < 2:
        parser.error("--max-turns must allow at least one audio turn and EOF")
    if args.timing_mode != "aligned" and args.tail_policy != "keep":
        parser.error(f"--timing-mode {args.timing_mode} requires --tail-policy keep")
    paths = [p.resolve() for p in (args.input, args.output, args.rejects, args.summary, *sidecars) if p is not None]
    if len(set(paths)) != len(paths):
        parser.error("Input, output and rejects must be distinct paths")
    audio_root = args.audio_root or Path(metadata.get("audio_root", args.input.parent))
    if args.from_split:
        for destination in (args.output, args.rejects, args.summary):
            if destination and destination.exists():
                parser.error(f"输出文件已存在，请换新目录。{destination}")
    print(f"[准备] {args.input}，音频根目录 {audio_root}，{args.workers} 进程，{args.timing_mode}", flush=True)
    counts = Counter()
    buckets, timing = Counter(), Counter()
    with args.input.open("rb") as source, ExitStack() as stack:
        line_map = stack.enter_context(sidecars[1].open("rb")) if args.from_split else None
        summary = stack.enter_context(staged_output(args.summary)) if args.summary else None
        target = stack.enter_context(staged_output(args.output, publish_empty=False))
        errors = stack.enter_context(staged_output(args.rejects)) if args.rejects else None
        # Keep the million-row identity index on disk, independently of the
        # growing prepared output. Its lifetime is limited to this run.
        scratch = stack.enter_context(tempfile.TemporaryDirectory(dir=args.output.parent))
        ids = stack.enter_context(closing(sqlite3.connect(str(Path(scratch) / "ids.sqlite"))))
        ids.execute("CREATE TABLE seen(id TEXT PRIMARY KEY) WITHOUT ROWID")
        rows = source_rows(source, line_map, metadata.get("gspo_rows"))
        for line, origin, result, error in converted_rows(rows, audio_root, args):
            if result is not None:
                identifier, bucket, encoded, stats = result
                if ids.execute("INSERT OR IGNORE INTO seen VALUES (?)", (identifier,)).rowcount != 1:
                    error = f"Duplicate task ID {identifier!r}"
            if error is not None:
                if not (args.skip_invalid or args.rejects):
                    raise SystemExit(f"{args.input}:{line}: {error}")
                failure = {"line": line, "error": error}
                if args.from_split:
                    failure["timestamp_line"] = origin
                print(json.dumps(failure, ensure_ascii=True), file=errors if errors is not None else sys.stderr)
                counts["rejected"] += 1
            else:
                target.write(encoded + "\n")
                counts["kept"] += 1
                buckets[bucket] += 1
                timing.update(stats)
            if line % 1000 == 0:
                print(f"rows={line} kept={counts['kept']} rejected={counts['rejected']}", file=sys.stderr, flush=True)
        if summary:
            report = dict(input=str(args.input.resolve()), audio_root=str(audio_root.resolve()),
                          timing_mode=args.timing_mode, chunk_ms=args.chunk_ms, max_turns=args.max_turns,
                          kept=counts["kept"], rejected=counts["rejected"], buckets=buckets,
                          timing=timing, split=metadata)
            print(json.dumps(report, ensure_ascii=False, indent=2), file=summary)
    print(f"kept={counts['kept']} rejected={counts['rejected']} output={args.output}", file=sys.stderr, flush=True)
    print(json.dumps({"buckets": buckets, "timing_rows": timing}), file=sys.stderr)
    if counts["rejected"] and args.rejects:
        print(f"[跳过] {counts['rejected']:,} 条，原因见 {args.rejects}", file=sys.stderr)
    if not counts["kept"]:
        raise SystemExit("No valid GSPO examples were prepared")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"[构建失败] {exc}") from exc
