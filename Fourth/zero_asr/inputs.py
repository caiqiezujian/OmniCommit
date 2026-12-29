"""Join Data Studio zero-gap events to full, untruncated timestamp references."""
from __future__ import annotations

from itertools import islice
from pathlib import Path

import orjson

from data_studio.sources import audio_name, timed
from filter_multilingual import language


def _switches(phrases):
    # Data Studio's index counts *all* valid language changes, not just zero gaps.
    return [(a, b) for a, b in zip(phrases, phrases[1:])
            if a["lang"] and b["lang"] and a["lang"] != b["lang"]
            and 0 <= a["start"] < a["end"] and 0 <= b["start"] < b["end"]]


def _side(phrases, anchor, step):
    """Take whole phrases outward from the cut. Never pad a brief interjection."""
    i = anchor["id"] - 1
    lo = hi = i
    while phrases[hi]["end"] - phrases[lo]["start"] < 3000:
        j = i + step
        if not 0 <= j < len(phrases):
            break
        adjacent = phrases[j]
        if (adjacent["lang"] != anchor["lang"] or adjacent["speaker"] != anchor["speaker"]
                or not 0 <= adjacent["start"] < adjacent["end"]):
            break
        gap = phrases[max(i, j)]["start"] - phrases[min(i, j)]["end"]
        start, end = min(lo, j), max(hi, j)
        if not 0 <= gap <= 1000 or phrases[end]["end"] - phrases[start]["start"] > 6000:
            break
        lo, hi, i = start, end, j
    return dict(first=lo + 1, last=hi + 1, lang=anchor["lang"], speaker=anchor["speaker"],
                start_ms=phrases[lo]["start"], end_ms=phrases[hi]["end"],
                ref="".join(p["text"] for p in phrases[lo:hi + 1]))


def _job(event, path, phrases, switches):
    index = event["index"]
    if index > len(switches):
        raise ValueError("切换点 index 不存在")
    a, b = switches[index - 1]
    if a["end"] != b["start"]:
        raise ValueError("时间戳中该切换点的间隔不为 0 ms")
    expected = dict(audio=path, left=a["id"], right=b["id"], from_lang=a["lang"],
                    to_lang=b["lang"], end_ms=a["end"], start_ms=b["start"], gap_ms=0)
    for k, value in expected.items():
        if event.get(k) != value or isinstance(event[k], bool):
            raise ValueError(f"{k} 缺失或与时间戳不匹配")
    extra = dict(kind="switch", left_speaker=a["speaker"], right_speaker=b["speaker"],
                 left_start_ms=a["start"], left_text=a["text"][-120:], right_text=b["text"][:120])
    for k, value in extra.items():
        if k in event and event[k] != value:
            raise ValueError(f"{k} 与切换点不匹配")
    if "keys" in event and "zero" not in event["keys"]:
        raise ValueError("审听点缺少 zero 标记")
    clean = event.get("clean_audio")
    if clean is not None and (not isinstance(clean, str) or not clean.strip()):
        raise ValueError("干声路径无效")
    left, right = _side(phrases, a, -1), _side(phrases, b, 1)
    job = dict(line=event["line"], index=index, event=event, audio=path,
               clean_audio=clean, left=left, right=right)
    if any(side["end_ms"] - side["start_ms"] > 12000 for side in (left, right)):
        job["error"] = "紧邻切换的单个短语超过 12 秒，保留完整参考待复核"
    elif any(side["end_ms"] - side["start_ms"] < 80 for side in (left, right)):
        job["error"] = "一侧短于 80 ms，保留待复核"
    elif any(not side["ref"].strip() for side in (left, right)):
        job["error"] = "切换点一侧缺少正文"
    elif (any(p["end"] > a["end"] for p in phrases[:a["id"] - 1])
          or any(p["start"] < b["start"] for p in phrases[b["id"]:])):
        job["error"] = "另有短语跨越此切换点，不能分离两侧语音"
    return job


def iter_jobs(events: Path, timestamps: Path):
    """One job per (line, index), with physical 1-based line numbers and no WAV I/O."""
    summary = events.with_name("summary.json")
    expected = None
    if summary.is_file():
        info = orjson.loads(summary.read_bytes())
        if info.get("exports", {}).get("zero") == events.name:
            expected = info["points"]["zero"]
    previous = (0, 0)
    count = 0
    with events.open("rb") as points, timestamps.open("rb", buffering=4 << 20) as source:
        for count, raw in enumerate(points, 1):
            try:
                event = orjson.loads(raw.removeprefix(b"\xef\xbb\xbf"))
                line, index = event["line"], event["index"]
                if type(line) is not int or type(index) is not int or min(line, index) < 1:
                    raise ValueError("line 和 index 必须是正整数")
                if (line, index) <= previous:
                    raise ValueError(f"切换点重复或乱序 {(line, index)}")
                if line != previous[0]:
                    # Skip untouched rows without parsing them or loading the entire manifest.
                    data = next(islice(source, line - previous[0] - 1, None), None)
                    if data is None:
                        raise ValueError(f"时间戳文件不足 {line} 行")
                    offset = source.tell() - len(data)
                    row = orjson.loads(data.removeprefix(b"\xef\xbb\xbf"))
                    path, phrases = audio_name(row), timed(row)
                    for phrase in phrases:
                        phrase["lang"] = language(phrase["lang"])
                    switches = _switches(phrases)
                job = _job(event, path, phrases, switches)
                job["offset"] = offset
                previous = line, index
            except (ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
                raise ValueError(f"{events.name} 第 {count} 行无法关联时间戳，{exc}") from exc
            yield job
    if expected is not None and count != expected:
        raise ValueError(f"{events.name} 应有 {expected} 个切换点，实际 {count} 个")
