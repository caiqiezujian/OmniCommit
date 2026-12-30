"""Publish three timestamp manifests. Never edit the source audio or reports."""

from __future__ import annotations

import os
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import orjson

from .sources import audio_name, sha


def retained_record(row, trim):
    """Keep a whole prefix of outer timestamp blocks and their exact attribution."""
    from build_sft import normalize_source_record

    from fourth_asr.timestamped_source import parse_record

    string_output = isinstance(row["output"], str)
    clean = normalize_source_record(row)
    stamps = clean["timestamps"]
    n = trim["keep_blocks"]
    if not 1 <= n == len(stamps) - 1 or trim["remove_block"] != n + 1:
        raise ValueError("去尾块数与原标注不一致")
    if any("index" in s for s in stamps):
        stamps = sorted(stamps, key=lambda s: s["index"])
    stamps = [dict(s, spans=None) if s.get("spans") == [] else s for s in stamps]
    start, end = trim["keep_audio_ms"]
    if (
        start != 0
        or not 0 < end == max(s["end_ms"] for s in stamps[:n]) <= stamps[-1]["start_ms"]
    ):
        raise ValueError("保留区间与去尾边界不一致或有交叠")
    units = parse_record(dict(clean, timestamps=stamps), stamps[-1]["end_ms"])
    # A semantic cut need not coincide with a header in the original message.
    # Recreate inherited language and speaker tags from the validated prefix.
    content = "".join(
        f"<{lang}><{spk}>{text}" for unit in units[:n] for lang, spk, text in unit.spans
    )
    messages = []
    for msg in clean["messages"]:
        if msg["role"] == "assistant":
            msg = dict(msg, content=content)
            if "content_original" in msg:
                msg["content_original"] = content
        messages.append(msg)
    annotation = clean["output"]
    if isinstance(annotation, str):
        annotation = orjson.loads(annotation)
    annotation = dict(annotation, segments=annotation["segments"][:n])
    if string_output:
        annotation = orjson.dumps(annotation).decode()
    result = dict(clean, timestamps=stamps[:n], messages=messages, output=annotation)
    parse_record(result, end)
    return result


def apply_decision(row, decision, line):
    if "edge_triage" in row:
        raise ValueError("输入已有 edge_triage，请使用最初的全量清单")
    if not decision:
        return row
    meta = {
        "source_line": line,
        "bucket": decision["bucket"],
        "action": decision["action"],
        "reason": decision["reason"],
        "explanation": decision["explanation"],
    }
    if decision.get("zero"):
        meta["zero"] = decision["zero"]
    if decision["action"] == "trim_tail":
        trim = decision["trim"]
        row = retained_record(row, trim)
        meta.update(
            keep_audio_ms=trim["keep_audio_ms"], keep_blocks=trim["keep_blocks"]
        )
    return dict(row, edge_triage=meta)


def _write(source, store, folder):
    counts = Counter(dict.fromkeys(store.status["counts"], 0))
    total = store.status["total"]
    trimmed = 0
    with ExitStack() as stack:
        inputs = stack.enter_context(source.path.open("rb", buffering=4 << 20))
        decisions = stack.enter_context(closing(store.decisions()))
        outputs = {
            k: stack.enter_context(
                (folder / (k + ".jsonl")).open("xb", buffering=4 << 20)
            )
            for k in counts
        }
        pending = next(decisions, None)
        for line, raw in enumerate(inputs, 1):
            decision = None
            if pending and line == pending[0]:
                decision = pending[1]
                pending = next(decisions, None)
            bucket = decision["bucket"] if decision else "usable"
            try:
                original = raw.removeprefix(b"\xef\xbb\xbf")
                row = orjson.loads(original)
                audio = audio_name(row)
                if decision and (
                    audio != decision["audio"]
                    or decision["source_sha256"]
                    and sha(raw) != decision["source_sha256"]
                ):
                    raise ValueError("复核与原始录音或标注不符")
                result = apply_decision(row, decision, line)
                if not os.path.isabs(audio):
                    absolute = str(source.audio_root / audio)
                    if "audios" in result:
                        result = dict(result, audios=[absolute])
                    if "audio" in result:
                        result = dict(result, audio=absolute)
                if result is row:
                    outputs[bucket].write(
                        original if original.endswith(b"\n") else original + b"\n"
                    )
                else:
                    outputs[bucket].write(
                        orjson.dumps(result, option=orjson.OPT_APPEND_NEWLINE)
                    )
            except (
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                IndexError,
                OverflowError,
            ) as exc:
                raise ValueError(f"时间戳第 {line} 行无法导出。{exc}") from exc
            counts[bucket] += 1
            if decision and decision["action"] == "trim_tail":
                trimmed += 1
            if line % 50000 == 0 or line == total:
                print(
                    f"[导出] {line:,}/{total:,}，可用 {counts['usable']:,}（去尾 {trimmed:,}），"
                    f"已过滤 {counts['filtered']:,}，待复核 {counts['review']:,}",
                    flush=True,
                )
    store.check()
    if (
        pending
        or counts != store.status["counts"]
        or sum(counts.values()) != total
        or trimmed != store.status["trimmed"]
    ):
        raise ValueError("导出数量与复核索引不一致，未发布清单")
    return {
        "input": str(source.path),
        "total": total,
        "counts": counts,
        "trimmed": trimmed,
    }


def export(source, store, destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise ValueError(f"输出目录已存在，请换用新目录 {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".triage-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        summary = _write(source, store, stage)
        (stage / "summary.json").write_bytes(
            orjson.dumps(summary, option=orjson.OPT_INDENT_2) + b"\n"
        )
        if destination.exists():
            raise ValueError(f"输出目录已存在 {destination}")
        stage.rename(destination)
    print(f"[导出完成] {destination}，原始 WAV 和标注保持不变", flush=True)
    return summary
