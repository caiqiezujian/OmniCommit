"""Two local checks per recording. The outer timestamp anchors the supervised edge."""
from __future__ import annotations

from math import isfinite
from pathlib import Path

import numpy as np
import soundfile as sf

from data_studio.sources import audio_name, timed, verify_origin
from filter_multilingual import language
from zero_asr.audio import _side
from .compare import compare

PAD_SCAN_MS = 5000
BAD_AUDIO = (ValueError, RuntimeError, OSError, OverflowError)
BAD_ROW = (ValueError, TypeError, AttributeError, IndexError, KeyError, OverflowError)


def failed(side, message, **fields):
    return dict(side=side, category="error", reason=str(message)[:320], **fields)


def _range(stamp):
    start, end = stamp["start_ms"], stamp["end_ms"]
    if not all(type(t) in (int, float) and isfinite(t) for t in (start, end)) or end <= start:
        raise ValueError("外层时间戳无效")
    return start, end


def _span_window(side, stamps, phrases, duration, context, pad):
    head = side == "head"
    start, end = _range(stamps[0] if head else stamps[-1])
    if start >= duration or end <= 0:
        raise ValueError("首段或末段与录音无交集")
    anchor = start if head else end
    # The supervised edge has outward margin. Only the inward edge may cut text.
    if head:
        lo, hi = max(0, start-pad), min(duration, max(0, start)+context)
    else:
        lo, hi = max(0, min(end, duration)-context), min(duration, end+pad)
    # Very short single runs use an identical crop for both decisions.
    if stamps[0]["start_ms"] >= 0 and stamps[-1]["end_ms"] - stamps[0]["start_ms"] <= context:
        lo = max(0, stamps[0]["start_ms"]-pad)
        hi = min(duration, stamps[-1]["end_ms"]+pad)
    boundary = phrases[0] if head else phrases[-1]
    code = language(boundary["lang"])
    speaker = boundary["speaker"]
    selected = []
    for p in (phrases if head else reversed(phrases)):
        a, b = p["start"], p["end"]
        if (a >= hi if head else b <= lo):
            break
        if a >= b or (b <= lo if head else a >= hi):
            raise ValueError("外层切点与首尾短语区间不匹配")
        if (language(p["lang"]) != code or p["speaker"] != speaker or
                (not code and p["lang"] != boundary["lang"])):
            # Never borrow context from another speaker/language.
            if head:
                hi = min(hi, a)
            else:
                lo = max(lo, b)
            break
        # Prefer a complete inner phrase boundary once enough context is available.
        if selected and head and b > hi and a-start >= min(1500, context*.6):
            hi = a
            break
        if selected and not head and a < lo and end-b >= min(1500, context*.6):
            lo = b
            break
        selected.append(p)
    if not selected or hi-lo < 80 or (boundary["end"] <= lo or boundary["start"] >= hi):
        raise ValueError("首尾可用语音窗口不足或与相邻说话段交叠")
    inner = selected[-1]
    if not head:
        selected.reverse()
    return dict(side=side, lang=code or boundary["lang"], speaker=speaker, anchor_ms=anchor,
                gap_ms=round(start if head else duration-end, 4), start_ms=lo, end_ms=hi,
                first=selected[0]["id"], last=selected[-1]["id"],
                partial_ref=inner["end"] > hi if head else inner["start"] < lo,
                ref="".join(x["text"] for x in selected))


def _energy(audio, rate):
    """Maximum short-term multichannel power in the unannotated margin. No VAD claim."""
    if not len(audio):
        return {}
    step = max(1, round(rate*.020))
    power = (audio*audio).mean(axis=1)
    starts = np.arange(0, len(audio), step)
    mean = np.add.reduceat(power, starts) / np.diff(starts, append=len(audio))
    return dict(pad_observed_ms=round(len(audio)*1000/rate, 3),
                pad_peak_dbfs=round(float(10*np.log10(max(1e-12, mean.max()))), 2))


def _read(f, edges):
    rate = f.samplerate
    def frame(t):
        return min(f.frames, max(0, round(t*rate/1000)))

    # Read the margin together with the short ASR window in a single seek.
    cache = {}
    for e in edges:
        if e.get("category"):
            continue
        a, b = frame(e["start_ms"]), frame(e["end_ms"])
        pivot = frame(e["anchor_ms"])
        outside = round(PAD_SCAN_MS*rate/1000)
        head = e["side"] == "head"
        lo = min(a, max(0, pivot-outside)) if head else a
        hi = b if head else max(b, min(f.frames, pivot+outside))
        if b <= a or (hi-lo)*f.channels > 8_000_000:
            raise ValueError("音频窗口采样数异常")
        if (lo, hi) not in cache:
            f.seek(lo)
            x = f.read(hi-lo, always_2d=True, dtype="float32")
            if len(x) != hi-lo or not np.isfinite(x).all():
                raise ValueError("音频采样不足或包含非有限数值")
            cache[lo, hi] = x
        x = cache[lo, hi]
        e.update(_energy(x[:pivot-lo] if head else x[pivot-lo:], rate))
        clip = x[a-lo:b-lo]
        mono = clip[:, 0] if f.channels == 1 else clip.mean(axis=1)
        if not np.any(mono):
            e.update(category="uncertain", reason="窗口为全零信号，未送模")
        else:
            e.update(_side({}, mono, a, b, rate))
    return edges


def _windows(stream, stamps, phrases, context, pad):
    duration = stream.frames*1000/stream.samplerate
    edges = []
    for side in ("head", "tail"):
        try:
            edges.append(_span_window(side, stamps, phrases, duration, context, pad))
        except BAD_ROW as exc:
            edges.append(failed(side, exc))
    return _read(stream, edges)


def prepare(n, row, entry, root: Path, context, pad):
    path = audio_name(row)
    if entry is not None:
        verify_origin(entry, n, row)
    info = entry or {}
    clean = info.get("clean_audio")
    separate = bool(clean and clean != path)
    item = dict(line=n, audio=path, grade=info.get("grade"), original_line=info.get("original_line"))
    try:
        stamps = row["timestamps"]
        if all(type(t.get("index")) is int for t in stamps):
            stamps = sorted(stamps, key=lambda x: x["index"])
        phrases = timed(row)
        if not phrases:
            raise ValueError("无时间戳")
        track, warning = ("mix" if separate else "source"), ""
        edges = None
        with sf.SoundFile(str(root / path), mode="r") as main:
            if main.frames <= 0 or main.samplerate <= 0:
                raise ValueError("无效主音轨")
            if separate:
                try:
                    with sf.SoundFile(str(root / clean), mode="r") as dry:
                        delta = abs(dry.frames*main.samplerate - main.frames*dry.samplerate)
                        if dry.frames <= 0 or delta*1000 > dry.samplerate*main.samplerate:
                            raise ValueError("干声与主音轨时长不匹配")
                        edges = _windows(dry, stamps, phrases, context, pad)
                        track = "clean"
                except BAD_AUDIO as exc:
                    warning = f"回退混音，{exc}"[:240]
            if edges is None:
                edges = _windows(main, stamps, phrases, context, pad)
        for e in edges:
            e.update(track=track, warning=warning)
        item.update(edges=edges)
    except (RuntimeError, OSError, *BAD_ROW) as exc:
        item["edges"] = [failed(k, exc) for k in ("head", "tail")]
    return item


def evaluate(model, items):
    """Scatter each blind transcript back to its reference, sharing identical crops."""
    wavs, groups = [], []
    for row in items:
        slots = {}
        for e in row["edges"]:
            if "wav" not in e:
                continue
            wav = e.pop("wav")
            key = e["start_ms"], e["end_ms"]
            if key not in slots:
                slots[key] = []
                groups.append(slots[key])
                wavs.append(wav)
            slots[key].append(e)
        row["clips"] = len(slots)
    results = model.transcribe(wavs) if wavs else []
    for group, answer in zip(groups, results, strict=True):
        for edge in group:
            if isinstance(answer, Exception):
                edge.update(category="error", reason=f"ASR 失败，{answer}"[:300])
                continue
            lang, text = answer
            edge.update(language=lang, text=text)
            edge.update(compare(edge["side"], edge["ref"], text, edge["lang"], lang,
                                edge["end_ms"]-edge["start_ms"]))
    return items
