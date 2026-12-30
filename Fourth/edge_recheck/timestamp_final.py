"""Publish three rounds of decisions, then optionally append newly aligned recordings."""

from __future__ import annotations

import heapq
from collections import Counter
from contextlib import ExitStack
from operator import itemgetter

import orjson

from data_studio.sources import audio_name, fingerprint, load
from data_studio.triage import BUCKETS
from data_studio.triage_export import retained_record
from fourth_asr.timestamped_source import parse_record

from .paired_batch import FILES as PAIRED_FILES
from .paired_batch import PairedBatch
from .rejudge_report import ACTIONS, _counts
from .review_input import _summary

_STAGE = {"triage": "首轮三分类", "rejudge": "数字规则重判", "qwen": "Qwen 最终复核"}
_BUCKET = {
    "keep": "usable",
    "trim_tail": "usable",
    "drop": "filtered",
    "review": "review",
}
_BUFFER = 4 << 20


def _snapshot(triage, rejudge, qwen, paired_dir):
    paths = [folder / "summary.json" for folder in (triage, rejudge, qwen)]
    paths.extend(triage / f"{key}.jsonl" for key in BUCKETS)
    paths.extend(
        folder / "timestamps" / f"{key}.jsonl"
        for folder in (rejudge, qwen)
        for key in ACTIONS
    )
    if paired_dir:
        paths.extend(paired_dir / name for name in PAIRED_FILES)
    return [fingerprint(path) for path in paths]


def _counts_for(root, expected, *, model=False):
    summary = load(root / "summary.json")
    counts = summary["counts"]
    if model and (summary.get("policy") != "qwen" or summary.get("pilot") is not False):
        raise ValueError("只允许本轮 Qwen 全量重判结果，禁止混入旧报告或试跑")
    if (
        set(counts) != set(ACTIONS)
        or any(type(x) is not int or x < 0 for x in counts.values())
        or sum(counts.values()) != expected
        or summary["total"] != expected
        or summary.get("pilot")
    ):
        raise ValueError(f"{root} 的分类数与上轮待复核总数 {expected:,} 不符")
    return counts


def _marked(stack, root, counts):
    # The exported subsets are ordered by the original line within each file.
    def rows(stream, name, expected):
        previous = seen = 0
        for raw in stream:
            seen += 1
            row = orjson.loads(raw)
            meta = row["edge_triage"]
            n, action = meta["source_line"], meta["action"]
            if (
                type(n) is not int
                or n <= previous
                or action not in _BUCKET
                or meta["bucket"] != _BUCKET[action]
                or action != ("drop" if name == "filtered" else name)
            ):
                raise ValueError(f"{stream.name} 第 {seen} 条原行号或分类错位")
            if action != "trim_tail" and any(
                k in meta for k in ("keep_blocks", "keep_audio_ms")
            ):
                raise ValueError(f"原始第 {n} 行非去尾记录带有去尾区间")
            previous = n
            yield n, action, row, raw
        if seen != expected:
            raise ValueError(f"{stream.name} 实有 {seen:,} 条，应有 {expected:,} 条")

    sources = []
    for name, count in counts.items():
        stream = stack.enter_context(
            (root / f"{name}.jsonl").open("rb", buffering=1 << 20)
        )
        sources.append(rows(stream, name, count))
    return heapq.merge(*sources, key=itemgetter(0))


def _base(stack, root, summary):
    # Ordinary usable rows have no source_line. The two excluded streams give
    # their exact complement. Repeated files are legal, so never key by path.
    counts = summary["counts"]
    usable = stack.enter_context((root / "usable.jsonl").open("rb", buffering=_BUFFER))
    excluded = _marked(stack, root, {k: counts[k] for k in ("filtered", "review")})
    pending = next(excluded, None)
    for n in range(1, summary["total"] + 1):
        if pending and pending[0] < n:
            raise ValueError(f"原始第 {pending[0]} 行同时进入多个三分类子集")
        if pending and pending[0] == n:
            yield pending
            pending = next(excluded, None)
            continue
        raw = usable.readline()
        if not raw:
            raise ValueError(f"三分类可用清单提前结束，缺少原始第 {n} 行")
        row = orjson.loads(raw)
        action = "keep"
        if "edge_triage" in row:
            meta = row["edge_triage"]
            action = meta["action"]
            if (
                type(meta["source_line"]) is not int
                or meta["source_line"] != n
                or meta["bucket"] != "usable"
                or action not in ("keep", "trim_tail")
                or (
                    action == "keep"
                    and ("keep_audio_ms" in meta or "keep_blocks" in meta)
                )
            ):
                raise ValueError(f"可用清单在原始第 {n} 行错位或分类无效")
        yield n, action, row, raw
    if pending or usable.readline():
        raise ValueError("三分类有原行号越界或多余记录")


def _advance(n, previous, source, stage):
    item = next(source, None)
    if not item or item[0] != n:
        raise ValueError(f"{_STAGE[stage]}未对应原始第 {n} 行，重复、缺失或乱序")
    _, action, row, raw = item
    if audio_name(previous) != audio_name(row):
        raise ValueError(f"原始第 {n} 行复核音频路径不符")
    # Only allow removal of the very last semantic block. Compare against a
    # reconstruction from the upstream copy, never trim the exported row twice.
    original = previous.copy()
    del original["edge_triage"]
    expected = original
    if action == "trim_tail":
        meta = row["edge_triage"]
        expected = retained_record(
            original, dict(meta, remove_block=meta["keep_blocks"] + 1)
        )
    actual = row.copy()
    del actual["edge_triage"]
    if actual != expected:
        raise ValueError(f"原始第 {n} 行复核标注与上轮来源不符")
    return action, row, raw


def _trimmed(n, final_line, row, stage):
    meta = row["edge_triage"]
    stamps = row["timestamps"]
    lo, hi = meta["keep_audio_ms"]
    kept = meta["keep_blocks"]
    if (
        type(lo) not in (int, float)
        or lo != 0
        or type(hi) not in (int, float)
        or hi <= 0
        or type(kept) is not int
        or not stamps
        or kept != len(stamps)
        or hi != max(s["end_ms"] for s in stamps)
    ):
        raise ValueError(f"原始第 {n} 行去尾块数、区间或末尾时间无效")
    parse_record(row, hi)
    meta.update(stage=stage, trimmed=True, remove_block=kept + 1)
    return {
        "source_line": n,
        "final_line": final_line,
        "audio": audio_name(row),
        "stage": stage,
        "remove_block": kept + 1,
        "keep_blocks": kept,
        "keep_audio_ms": [0, hi],
        "reason": meta.get("reason"),
    }


def _write(stack, triage, rejudge, qwen, output, summary, counts, paired):
    later = {
        stage: _marked(stack, root / "timestamps", counts[stage])
        for stage, root in (("rejudge", rejudge), ("qwen", qwen))
    }
    result = stack.enter_context(
        (output / "timestamped.jsonl").open("xb", buffering=_BUFFER)
    )
    index = stack.enter_context((output / "trim_tail.jsonl").open("xb"))
    totals = Counter(dict.fromkeys(("usable", "filtered", "review", "trimmed"), 0))
    total = summary["total"]
    for n, action, row, raw in _base(stack, triage, summary):
        stage = "triage"
        counts[stage][action] += 1
        for next_stage, stream in later.items():
            if action != "review":
                break
            stage = next_stage
            action, row, raw = _advance(n, row, stream, stage)
        bucket = _BUCKET[action]
        totals[bucket] += 1
        if bucket == "usable":
            if not row.get("timestamps"):
                raise ValueError(f"原始第 {n} 行缺少音频或时间戳")
            path = audio_name(row)
            if paired:
                paired.check_base(path, row, n)
            if action == "trim_tail":
                info = _trimmed(n, totals["usable"], row, stage)
                index.write(orjson.dumps(info, option=orjson.OPT_APPEND_NEWLINE))
                totals["trimmed"] += 1
                raw = orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE)
            result.write(raw if raw.endswith(b"\n") else raw + b"\n")
        if n % 50000 == 0 or n == total:
            print(
                f"[合并] {n:,}/{total:,}，可用 {totals['usable']:,}（去尾 {totals['trimmed']:,}），过滤 {totals['filtered']:,}，待复核 {totals['review']:,}",
                flush=True,
            )

    if any(next(stream, None) is not None for stream in later.values()):
        raise ValueError("重判或 Qwen 结果中存在多余记录")
    if (
        counts["triage"]["trim_tail"] != summary["trimmed"]
        or totals["usable"] != sum(c["keep"] + c["trim_tail"] for c in counts.values())
        or totals["trimmed"] != sum(c["trim_tail"] for c in counts.values())
        or totals["usable"] + totals["filtered"] + totals["review"] != total
    ):
        raise ValueError("最终总数或去尾数量不符")
    # Append only after the original counts and all trim index positions are final.
    if paired:
        paired.append(result, totals)
    return totals


def _report(output, summary):
    t = summary["counts"]
    lines = [
        "# 最终时间戳",
        "",
        f"源清单共 {summary['total']:,} 条。最终写入 {t['usable']:,} 条，其中完整保留 {t['usable'] - t['trimmed']:,} 条、去尾 {t['trimmed']:,} 条。过滤 {t['filtered']:,} 条，待复核 {t['review']:,} 条。过滤和待复核均未写入。",
        "",
        "| 决策阶段 | 完整保留 | 去尾后可用 | 过滤 | 本轮待复核 |",
        "|---|---:|---:|---:|---:|",
    ]
    for stage, c in summary["stages"].items():
        lines.append(
            f"| {_STAGE[stage]} | {c['keep']:,} | {c['trim_tail']:,} | {c['drop']:,} | {c['review']:,} |"
        )
    lines.extend(
        [
            "",
            "每一轮只处理上一轮的待复核录音，首轮完整保留包括未命中筛选条件的原始记录。最后一列仅末行是最终待复核总数。",
            "timestamped.jsonl 按原始行序写入。trim_tail.jsonl 是已包含在最终清单内的去尾索引，原始行号和最终行号均从 1 开始。",
            "去尾样本的 edge_triage.action 为 trim_tail。原 WAV 未裁切，训练需要遵守 edge_triage.keep_audio_ms 的毫秒区间，终点不包含在内。",
            "Qwen 仅复核文本，建议和样例见 qwen/report.md 和 qwen/examples.md。",
        ]
    )
    if batch := summary.get("paired_speech"):
        lines.extend(
            [
                "",
                "## 追加的单人中文录音",
                "",
                f"旧清单可用 {batch['first_line'] - 1:,} 条，去尾索引保持不变。新批次追加 {batch['added']:,} 条，在最终清单的第 {batch['first_line']:,}～{batch['last_line']:,} 行。",
                f"来源为 {batch['input']}。source_batch 为 {batch['source_batch']}，source_batch_line 是该文件从 1 开始的行号。",
                "本批对齐成功的录音按首尾 ASR 复核通过处理，全部整条保留，不再调用 ASR。标记为 edge_asr_direct_pass。",
                f"本批切分待复核和对齐待复核的录音另存于原工作目录，均未计入合并总数。其中对齐待复核 {batch['align_review']:,} 条。",
            ]
        )
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    (output / "summary.json").write_bytes(
        orjson.dumps(summary, option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE)
    )


def merge(triage, rejudge, qwen, output, *, paired_dir=None):
    """Write into the caller's private staging directory. Publish only after all checks."""
    before = _snapshot(triage, rejudge, qwen, paired_dir)
    try:
        base = _summary(triage, BUCKETS)
        rules = _counts_for(rejudge, base["counts"]["review"])
        model = _counts_for(qwen, rules["review"], model=True)
        counts = {"triage": _counts(), "rejudge": rules, "qwen": model}
        with ExitStack() as stack:
            paired = PairedBatch(paired_dir, stack, output) if paired_dir else None
            totals = _write(stack, triage, rejudge, qwen, output, base, counts, paired)
        if before != _snapshot(triage, rejudge, qwen, paired_dir):
            raise ValueError("合并期间有上游文件发生变动")
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"合并清单结构或去尾标记无效。{exc}") from exc
    summary = {
        "input": base["input"],
        "total": base["total"],
        "counts": totals,
        "stages": counts,
    }
    if paired:
        summary["paired_speech"] = paired.summary
        summary["total"] += paired.summary["added"]
    _report(output, summary)
    return summary
