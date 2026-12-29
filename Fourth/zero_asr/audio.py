"""Read one adjacent pair and optional boundary probes without writing audio."""
from __future__ import annotations

from math import gcd, isfinite
from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 16000
MIN_MS = 80
PROBE_MIN_MS = 240


def _side(ref, data, start, end, rate):
    # Resample AFTER the split. Resampling the joined window would leak samples
    # through the filter across the very boundary that we want to test.
    if rate != RATE:
        from scipy.signal import resample_poly
        g = gcd(rate, RATE)
        data = resample_poly(data, RATE // g, rate // g)
    if not np.isfinite(data).all():
        raise ValueError("音频含非有限采样值")
    return dict(ref, start_ms=start * 1000 / rate, end_ms=end * 1000 / rate,
                wav=np.ascontiguousarray(data, dtype=np.float32))


def _pairs(stream, left, right, shift):
    rate = stream.samplerate
    lo, pivot, hi = left["start_ms"], left["end_ms"], right["end_ms"]
    first = round(lo * rate / 1000)
    last = min(stream.frames, round(hi * rate / 1000))
    if hi > stream.frames * 1000 / rate + 1 or first >= last:
        raise ValueError("复核窗口超出音频范围")
    if (last - first) * stream.channels > 16_000_000:
        raise ValueError("复核窗口采样数异常")
    stream.seek(first)
    block = stream.read(last - first, dtype="float32", always_2d=True)
    if len(block) != last - first:
        raise ValueError("复核窗口采样不足")
    mono = block[:, 0] if stream.channels == 1 else block.mean(axis=1)
    pairs = {}
    for offset in ((0, -shift, shift) if shift else (0,)):
        cut = round((pivot + offset) * rate / 1000)
        shorter = min(cut - first, last - cut)
        if offset and shorter * 1000 < PROBE_MIN_MS * rate:
            continue
        if shorter * 1000 < MIN_MS * rate:
            raise ValueError(f"至少一侧短于 {MIN_MS} ms")
        pairs[str(offset)] = [
            _side(left, mono[:cut-first], first, cut, rate),
            _side(right, mono[cut-first:], cut, last, rate),
        ]
    return pairs


def read_pair(job: dict, audio_root: Path, *, shift_ms: int = 320) -> dict:
    """Use the audited main track as clock, preferring its time-matched dry copy."""
    if type(shift_ms) is not int or shift_ms < 0:
        raise ValueError("shift_ms 必须是非负整数")
    left, right = job["left"], job["right"]
    a, t, b = left["start_ms"], left["end_ms"], right["end_ms"]
    if (not all(isfinite(x) for x in (a, t, b)) or not 0 <= a < t < b or
            t != right["start_ms"]):
        raise ValueError("复核窗口必须在同一个 0 ms 切换点相接")
    path = audio_root / job["audio"]
    clean = job.get("clean_audio")
    separate = bool(clean and clean != job["audio"])
    duration = job["event"].get("duration_ms")
    try:
        try:
            primary = sf.SoundFile(str(path), mode="r")
        except (OSError, RuntimeError, ValueError):
            # A container may have only the clean tree mounted. In this case
            # the original audit must supply a clock to validate the dry copy.
            if not separate or duration is None or duration <= 0:
                raise
            dry_path = audio_root / clean
            with sf.SoundFile(str(dry_path), mode="r") as dry:
                if dry.frames <= 0 or abs(dry.frames * 1000 / dry.samplerate - duration) > 1:
                    raise ValueError("主音轨不可用，干声与审听时长不符")
                return dict(track="clean", path=str(dry_path), warning="主音轨不可用，按审听时长校验干声",
                            pairs=_pairs(dry, left, right, shift_ms))
        with primary as main:
            if main.frames <= 0 or main.samplerate <= 0:
                raise ValueError("主音频为空")
            if duration is not None and abs(main.frames * 1000 / main.samplerate - duration) > 1:
                raise ValueError("主音频时长与原审计结果不符")
            warning = ""
            if separate:
                dry_path = audio_root / clean
                try:
                    with sf.SoundFile(str(dry_path), mode="r") as dry:
                        # Same 1 ms tolerance as data_studio.listen_signal.measure.
                        delta = abs(dry.frames * main.samplerate - main.frames * dry.samplerate)
                        if dry.frames <= 0 or 1000 * delta > main.samplerate * dry.samplerate:
                            raise ValueError("干声与主音频时长不符")
                        return dict(track="clean", path=str(dry_path), warning="",
                                    pairs=_pairs(dry, left, right, shift_ms))
                except (RuntimeError, OSError, ValueError) as exc:
                    warning = f"干声不可用，使用混音。{exc}"[:200]
            return dict(track="mix" if separate else "source", path=str(path),
                        warning=warning, pairs=_pairs(main, left, right, shift_ms))
    except RuntimeError as exc:
        raise ValueError(f"读取音频失败 {path}，{exc}") from exc
