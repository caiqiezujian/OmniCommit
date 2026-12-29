"""Short, read-only audio probes for listening review. Energy is not a VAD label."""
from __future__ import annotations

from math import log10
from pathlib import Path

_AUDIO_ERRORS = (RuntimeError, ValueError, OSError, TypeError, OverflowError)


def _cue(audio, anchor: int, *, tail: bool) -> dict:
    """Read at most 800 ms, with 20 ms bins anchored at the point under review."""
    import numpy as np

    rate = audio.samplerate
    hop = max(1, round(rate / 50))
    start = max(0, anchor - (40 if tail else 20) * hop)
    end = anchor if tail else min(audio.frames, anchor + 20 * hop)
    if (end - start) * audio.channels > 2_000_000:
        raise ValueError("采样率或声道数异常")
    audio.seek(start)
    data = audio.read(end - start, dtype="float64", always_2d=True)
    if len(data) != end - start or not np.isfinite(data).all():
        raise ValueError("采样不足或包含非有限值")
    # Average power across channels, avoiding cancellation of opposite phases.
    np.square(data, out=data)
    power = data[:, 0] if audio.channels == 1 else data.mean(axis=1)
    mid = anchor - start
    near = power[max(0, mid - (4 if tail else 2) * hop):mid + 2 * hop]
    # At the beginning/end of a clip retain partial bins, never zero-pad them.
    starts = np.arange(mid % hop, len(power), hop)
    if mid % hop:
        starts = np.insert(starts, 0, 0)
    widths = np.diff(starts, append=len(power))
    bins = np.add.reduceat(power, starts) / widths
    peak = float(bins.max())
    threshold = max(10 ** -5.5, peak * 0.01)
    cut = int(starts.searchsorted(mid))
    low = high = cut
    while low and bins[low - 1] <= threshold:
        low -= 1
    while high < len(bins) and bins[high] <= threshold:
        high += 1
    quiet = int(widths[low:high].sum())
    db = 10 * log10(max(1e-12, float(near.mean())))
    relative = db - 10 * log10(max(1e-12, peak))
    return dict(rms_dbfs=round(db, 1), relative_db=round(relative, 1),
                quiet_ms=round(quiet * 1000 / rate))


def _read_cues(audio, positions):
    duration = audio.frames * 1000 / audio.samplerate
    cues = []
    for left, right in positions:
        if not (0 <= left <= duration and 0 <= right <= duration):
            cues.append({})
            continue
        center = round((left + right) * audio.samplerate / 2000)
        cues.append(_cue(audio, center, tail=False))
    cues.append(_cue(audio, audio.frames, tail=True))
    return cues


def measure(root: Path, path: str, clean: str | None, positions: list[tuple[float, float]],
            *, signal: bool) -> dict:
    """Use the training track's header as the time base, even when probing a dry copy.

    Each switch uses its midpoint ±400 ms. At EOF use the last 800 ms. Compare
    the central/final 80 ms against the loudest bin. Count contiguous quiet
    bins touching the anchor (≤−55 dBFS or ≥20 dB below peak RMS).
    """
    import soundfile as sf

    result = dict(frames=0, rate=0, error="", track="", warning="",
                  cues=[{} for _ in range(len(positions) + 1)])
    separate = bool(clean and clean != path)
    try:
        with sf.SoundFile(str(root / path), mode="r") as main:
            if main.frames <= 0 or main.samplerate <= 0:
                raise ValueError("主音频为空")
            result.update(frames=main.frames, rate=main.samplerate, track="mix" if separate else "source")
            if not signal:
                return result
            if separate:
                try:
                    with sf.SoundFile(str(root / clean), mode="r") as dry:
                        delta = abs(dry.frames * main.samplerate - main.frames * dry.samplerate)
                        if (dry.frames <= 0 or dry.samplerate <= 0 or
                                1000 * delta > main.samplerate * dry.samplerate):
                            raise ValueError("干声与主音频时长不符")
                        result.update(cues=_read_cues(dry, positions), track="clean")
                        return result
                except _AUDIO_ERRORS as exc:
                    result["warning"] = f"干声不可用，使用混音。{exc}"[:180]
            try:
                result["cues"] = _read_cues(main, positions)
            except _AUDIO_ERRORS as exc:
                result["warning"] += f" 能量读取失败。{exc}"[:180]
    except _AUDIO_ERRORS as exc:
        result["error"] = str(exc)[:180] or type(exc).__name__
    return result
