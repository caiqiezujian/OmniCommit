"""Read a second, longer tail crop. Original audio and labels stay untouched."""

from __future__ import annotations

from itertools import groupby
from pathlib import Path

import numpy as np
import soundfile as sf

from data_studio.sources import audio_name, timed
from edge_asr.windows import _range
from zero_asr.audio import MIN_MS, _side


def _window(row, duration, context_ms):
    # data_studio.sources adds Fourth/Data-Scripts to the import path.
    from filter_multilingual import language

    stamps = row["timestamps"]
    if not stamps:
        raise ValueError("无时间戳")
    if all(type(t.get("index")) is int for t in stamps):
        stamps = sorted(stamps, key=lambda t: t["index"])
    bounds = [_range(t) for t in stamps]
    phrases = timed(row)
    if not phrases or any(p["start"] >= p["end"] for p in phrases):
        raise ValueError("末尾复核时间戳无效")

    def identity(p):
        return language(p["lang"]) or p["lang"], p["speaker"]

    # A deletion would remove one outer timestamp, never one inner span.
    # For a mixed outer timestamp, listen to just its final speaker/language
    # and disclose that this is insufficient evidence for an automatic trim.
    lang, speaker = identity(phrases[-1])
    groups = [list(g) for _, g in groupby(phrases, key=lambda p: p["parent"])]
    if len(groups) != len(bounds):
        raise ValueError("外层时间戳与内部短语数量不匹配")
    first = len(groups) - 1
    suffix = len(groups[-1]) - 1
    while suffix and identity(groups[-1][suffix - 1]) == (lang, speaker):
        suffix -= 1
    mixed_last = suffix > 0
    lo, anchor = bounds[-1]
    if mixed_last:
        lo = groups[-1][suffix]["start"]
    if lo >= duration or not lo < anchor:
        raise ValueError("末段与音频没有有效交集")

    # Anchor to the timestamp rather than the last N seconds of the file.
    # A small allowance lets an almost-complete last block stay intact.
    focus_end = min(duration, anchor)
    partial = anchor > duration + 1 or lo < 0
    if focus_end - lo > context_ms + 1000:
        lo = focus_end - context_ms
        partial = True
    while first and not (mixed_last or partial):
        a, b = bounds[first - 1]
        if (
            a < max(0, focus_end - context_ms)
            or b > lo
            or any(identity(p) != (lang, speaker) for p in groups[first - 1])
        ):
            break
        first -= 1
        lo = a

    offset = groups[first][suffix]["id"] - 1
    selected = phrases[offset:]
    # A stale parent can stop before the last child. Both must be checked
    # before borrowing any padding or claiming the included blocks are whole.
    previous_end = max(
        max((end for _, end in bounds[:first]), default=0), max((p["end"] for p in phrases[:offset]), default=0)
    )
    overlap = previous_end > lo or any(a["end"] > b["start"] for a, b in zip(selected, selected[1:]))
    # Do not push the left boundary into the target when two turns overlap.
    # The caller can still transcribe, but must not silently trim this case.
    start = max(0, lo - min(160, max(0, lo - previous_end)))
    end = min(duration, anchor + 1000)
    if end - start < MIN_MS or focus_end <= start:
        raise ValueError("末尾复核区间过短")
    partial |= selected[0]["start"] < start - 1 or selected[-1]["end"] > end + 1
    blocks = ["".join(p["text"] for p in group) for _, group in groupby(selected, key=lambda p: p["parent"])]
    return {
        "start_ms": start,
        "end_ms": end,
        "duration_ms": duration,
        "lang": lang,
        "speaker": speaker,
        "blocks": blocks,
        "first_block": first + 1,
        "has_previous": len(blocks) > 1 and not partial,
        "partial_ref": partial,
        "overlap": overlap,
        "mixed_last": mixed_last,
    }


def _read(stream, window):
    rate = stream.samplerate
    a = round(window["start_ms"] * rate / 1000)
    b = min(stream.frames, round(window["end_ms"] * rate / 1000))
    if b <= a or (b - a) * stream.channels > 8_000_000:
        raise ValueError("复核窗口采样数异常")
    stream.seek(a)
    data = stream.read(b - a, always_2d=True, dtype="float32")
    if len(data) != b - a:
        raise ValueError("复核窗口采样不足")
    mono = data[:, 0] if stream.channels == 1 else data.mean(axis=1)
    if not np.any(mono):
        raise ValueError("复核窗口为全零信号")
    return _side(window, mono, a, b, rate)


def prepare(row: dict, entry: dict | None, root: Path, context_ms: int = 8000) -> dict:
    """Use the original clock and an already verified provenance entry."""
    if type(context_ms) is not int or context_ms <= 0:
        raise ValueError("复核上下文时长必须为正整数")
    path = audio_name(row)
    clean = (entry or {}).get("clean_audio")
    separate = clean and clean != path
    with sf.SoundFile(str(root / path), mode="r") as main:
        if main.frames <= 0 or main.samplerate <= 0:
            raise ValueError("主音轨为空")
        window = _window(row, main.frames * 1000 / main.samplerate, context_ms)
        warning = ""
        if separate:
            try:
                with sf.SoundFile(str(root / clean), mode="r") as dry:
                    delta = abs(dry.frames * main.samplerate - main.frames * dry.samplerate)
                    if dry.frames <= 0 or 1000 * delta > main.samplerate * dry.samplerate:
                        raise ValueError("干声与主音频时长不符")
                    return dict(_read(dry, window), track="clean", warning="")
            except (RuntimeError, OSError, ValueError, OverflowError) as exc:
                warning = f"干声不可用，使用混音。{exc}"[:240]
        return dict(_read(main, window), track="mix" if separate else "source", warning=warning)
