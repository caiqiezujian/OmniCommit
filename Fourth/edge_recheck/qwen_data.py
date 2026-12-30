"""Join the pending evidence and timestamps by original line. No audio I/O."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import partial
from itertools import zip_longest
from pathlib import Path
from random import Random

import orjson

from bc_realign import resegment as shards
from data_studio.sources import audio_name, read_at

from .qwen_policy import classify, make_job
from .qwen_prompt import messages
from .qwen_report import publish
from .rejudge import _checked
from .review_input import _audio_root
from .screen import ordered


def _inputs(root):
    return [
        root / name
        for name in ("review.jsonl", "timestamps/review.jsonl", "summary.json")
    ]


def _identity(root):
    return [shards.fingerprint(p) for p in _inputs(root)]


def _source(root):
    evidence, stamps, _ = _inputs(root)
    audio_root = _audio_root(root.parent)
    pos, offset = 0, 0
    with evidence.open("rb") as a, stamps.open("rb") as b:
        for i, (raw, stamp) in enumerate(zip_longest(a, b), 1):
            if not raw or not stamp:
                raise ValueError(f"两份待复核清单行数不一致，第 {i} 条缺失")
            yield (raw, stamp, pos, offset, audio_root)
            pos += len(raw)
            offset += len(stamp)


def _prepare_batch(task):
    result = []
    for raw, stamp, pos, offset, base in task[0]:
        row = orjson.loads(raw)
        n = row["line"]
        original = orjson.loads(stamp)
        path = audio_name(original)
        meta = original["edge_triage"]
        if (
            row["action"] != "review"
            or "qwen" in row
            or "trim" in row
            or not row["rejudge"]["previous_reason"]
            or meta["bucket"] != "review"
            or meta["action"] != "review"
            or meta["source_line"] != n
            or meta["reason"] != row["reason"]
        ):
            raise ValueError(f"原始第 {n} 行待复核身份或原因错位")
        if path != row["audio"] and not (base and str(base / row["audio"]) == path):
            raise ValueError(f"原始第 {n} 行音频路径不符")
        job, blocked = make_job(row)
        compact = {
            "line": n,
            "pos": pos,
            "offset": offset,
            "digest": shards.sha(raw + stamp),
            "lang": row["rejudge"]["lang"],
            "reason": row["reason"],
        }
        if blocked:
            compact["blocked"] = blocked
        else:
            compact["job"] = job
        result.append(compact)
    return result


def _split(records, requested):
    # Equal coverage across (language, reason) for inspection. Not a prevalence estimate.
    rng = Random(42)
    bins = defaultdict(list)
    for r in records:
        bins[r["lang"], r["reason"]].append(r)
    queues = list(bins.values())
    for q in queues:
        rng.shuffle(q)
    pilot = []
    while queues and len(pilot) < requested:
        rng.shuffle(queues)
        for q in queues:
            pilot.append(q.pop())
            if len(pilot) >= requested:
                break
        queues = [q for q in queues if q]
    return pilot, [r for q in queues for r in q]


def prepare(args):
    root = args.input_dir.resolve()
    before = _identity(root)
    expected = shards.load(root / "summary.json")["counts"]["review"]
    if not expected or (args.expect_rows is not None and expected != args.expect_rows):
        raise ValueError(
            f"上轮剩余 {expected:,} 条，请核对 --input-dir 和 --expect-rows"
        )
    with shards.new_dir(args.work) as stage:
        (stage / "inputs").mkdir()
        (stage / "answers").mkdir()
        records = []
        preview = {}
        blocked = Counter()
        print(
            f"[准备] {root}，仅上轮待复核 {expected:,} 条，CPU {args.workers} 进程",
            flush=True,
        )
        last = 0
        for batch in ordered(
            _prepare_batch, shards.chunks(_source(root), 32), args.workers
        ):
            for r in batch:
                if type(r["line"]) is not int or r["line"] <= last:
                    raise ValueError(f"原始行号重复或乱序 {r['line']}")
                last = r["line"]
                records.append(r)
                if "blocked" in r:
                    blocked[r["blocked"]] += 1
                elif r["lang"] not in preview:
                    preview[r["lang"]] = messages(r["job"])
            if len(records) % 10000 < len(batch):
                print(f"[准备] 已核对 {len(records):,}/{expected:,}", flush=True)
        if len(records) != expected or before != _identity(root):
            raise ValueError("上轮清单有变动或总数不一致")
        pilot, rest = _split(records, args.pilot_rows)
        parts = []
        for items, size, is_pilot in ((pilot, 256, True), (rest, 1024, False)):
            items.sort(key=lambda x: (x["lang"], x["line"]))
            for (chunk,) in shards.chunks(items, size):
                name = f"{len(parts):06d}.jsonl"
                raw = b"".join(map(shards.dump, chunk))
                (stage / "inputs" / name).write_bytes(raw)
                parts.append(
                    {
                        "name": name,
                        "count": len(chunk),
                        "digest": shards.sha(raw),
                        "pilot": is_pilot,
                    }
                )
        manifest = {
            "input": str(root),
            "files": before,
            "total": expected,
            "blocked": blocked,
            "pilot_rows": len(pilot),
            "parts": parts,
        }
        (stage / "manifest.json").write_bytes(shards.dump(manifest))
        (stage / "prompt_preview.json").write_bytes(
            orjson.dumps(preview, option=orjson.OPT_INDENT_2)
        )
    print(
        f"[准备完成] 共 {expected:,}，需送模 {expected - sum(blocked.values()):,}，直接待复核 {sum(blocked.values()):,}，试跑 {len(pilot):,}，共 {len(parts)} 片。目录 {args.work}"
    )
    return manifest


def _joined(root, answers):
    evidence, stamps, _ = _inputs(root)
    with evidence.open("rb") as a, stamps.open("rb") as b:
        for n, descriptor in sorted(answers.items()):
            pos, offset, digest, answer = descriptor
            raw, stamp = read_at(a, pos), read_at(b, offset)
            if shards.sha(raw + stamp) != digest:
                raise ValueError(f"原始第 {n} 行两份来源与准备阶段不符")
            yield n, raw, stamp, answer


def _finish_batch(task, *, final=False):
    if final:
        from .qwen_accept import classify as decide
    else:
        decide = classify
    results = []
    for n, raw, stamp, answer in task[0]:
        row = orjson.loads(raw)
        if row["line"] != n:
            raise ValueError(f"原始第 {n} 行来源与断点错位")
        decision = decide(row, answer, 3000)
        results.append(_checked(decision, stamp, None, True))
    return results


def _results(root, answers, workers, *, final=False):
    total = 0
    tasks = shards.chunks(_joined(root, answers), 32)
    for batch in ordered(partial(_finish_batch, final=final), tasks, workers):
        yield from batch
        total += len(batch)
        if total % 5000 < len(batch) or total == len(answers):
            print(f"[复核] 已写 {total:,}/{len(answers):,}", flush=True)


def finish(args, manifest, answers, model):
    root = Path(manifest["input"])
    if _identity(root) != manifest["files"]:
        raise ValueError("上轮清单有变化，请重新准备")
    out = args.work / ("pilot" if args.pilot else "report")
    if args.final:
        base = root.parent.parent
        triage = (args.triage_dir or base / "triage").resolve()
        out = (args.output_dir or base / "timestamp_final").resolve()
        if not (triage / "summary.json").is_file():
            raise ValueError(f"缺少三分类清单 {triage}，请核对 --triage-dir")
    info = {
        "input": str(root),
        "pilot": args.pilot,
        "total": len(answers),
        "workers": args.workers,
        "model": model,
        "min_keep_ms": 3000,
        "policy": "qwen" if args.final else "strict",
    }
    with shards.new_dir(out) as stage:
        report = stage
        if args.final:
            report = stage / "qwen"
            report.mkdir()
        summary = publish(
            report, _results(root, answers, args.workers, final=args.final), info
        )
        if args.final:
            from .timestamp_final import merge

            print(
                f"[Qwen 重判] {dict(summary['counts'])}，开始合并三轮可用时间戳",
                flush=True,
            )
            summary = merge(triage, root, report, stage, paired_dir=args.paired_dir)
        if _identity(root) != manifest["files"]:
            raise ValueError("发布期间上轮清单有变化")
    if args.final:
        print(
            f"[最终清单] 共 {summary['counts']['usable']:,} 条，含去尾 {summary['counts']['trimmed']:,} 条。"
            f"{out / 'timestamped.jsonl'}，去尾索引 {out / 'trim_tail.jsonl'}，报告 {out / 'report.md'}"
        )
        return summary
    print(
        f"[完成] {summary['counts']}，报告 {out / 'report.md'}，抽样 {out / 'examples.md'}"
    )
    return summary
