"""Find unverified activity between adjacent language runs on the 16 kHz clock.

Energy selects extra ASR requests. It cannot identify a word or its speaker.
The original search windows can be coarse, so movement alone is not a veto.
"""
from __future__ import annotations

import numpy as np

LOCAL_PAD_MS = 80
FRAME_MS = 20
SAMPLES_MS = 16
CONTEXT_MS = 500
MAX_PROBE_MS = 10000
OVERLAP_MS = 320
SHRINK_MS = 240
MIN_RMS = 1e-4
_FRAME = FRAME_MS * SAMPLES_MS
_RAMP = np.arange(_FRAME, dtype=np.float32) - (_FRAME - 1) / 2
_SCALE = float(np.dot(_RAMP, _RAMP))


def _levels(samples):
    """20 ms RMS with per-frame offsets and linear drift removed."""
    size = len(samples) // _FRAME * _FRAME
    if not size:
        return np.empty(0, dtype=np.float32)
    frames = samples[:size].reshape(-1, _FRAME)
    residual = frames - frames.mean(axis=1, keepdims=True)
    slope = np.einsum("ij,j->i", residual, _RAMP) / _SCALE
    residual -= slope[:, None] * _RAMP
    return np.sqrt(np.einsum("ij,ij->i", residual, residual) / _FRAME)


def _probes(start, end):
    """Cover the gap, including short overlaps with each existing local check."""
    width = end - start
    if width <= MAX_PROBE_MS:
        return [[start, end]]
    # Balance the calls. Avoid a tiny last window that clips the final word.
    stride = MAX_PROBE_MS - OVERLAP_MS
    body = width - OVERLAP_MS
    count = (body + stride - 1) // stride
    return [[start + body*i//count, start + body*(i+1)//count + OVERLAP_MS]
            for i in range(count)]


def _reference(audio, start, end):
    levels = _levels(audio[start*SAMPLES_MS:end*SAMPLES_MS])
    if not levels.size:
        return 0.
    k = levels.size * 3 // 4
    return float(np.partition(levels, k)[k])


def _inspect(left, right, number):
    left_begin, a = left.bounds()
    b, right_end = right.bounds()
    gap = b - a
    uncovered = max(0, gap - 2*LOCAL_PAD_MS)
    shrink_l = max(0, left.units[-1]["end_ms"] - a)
    shrink_r = max(0, b - right.units[0]["start_ms"])
    info = dict(left_run=number, right_run=number+1, gap_ms=gap, uncovered_ms=uncovered,
                left_shrink_ms=shrink_l, right_shrink_ms=shrink_r,
                risk=False, strong=False, reasons=[], probe_ms=[a, b], probe_chunks_ms=[])
    if not uncovered:
        return info

    audio = left.audio
    levels = _levels(audio[a*SAMPLES_MS:b*SAMPLES_MS])
    # Include the frame crossing the end of the uncovered region, even when
    # the remaining span is shorter than one full frame.
    pad = LOCAL_PAD_MS // FRAME_MS
    core = levels[pad:pad+(uncovered+FRAME_MS-1)//FRAME_MS]
    if not core.size or core.max() < MIN_RMS:
        return info

    # Compare the uncovered part with its own quiet frames and nearby speech.
    # Use the quieter active side so a loud first speaker cannot mask the next.
    refs = (_reference(audio, max(left_begin, a-CONTEXT_MS), a),
            _reference(audio, b, min(right_end, b+CONTEXT_MS)))
    reference = min((r for r in refs if r >= MIN_RMS), default=0.)
    k = levels.size // 10
    floor = float(np.partition(levels, k)[k])
    lower = max(MIN_RMS, reference * 0.05)
    threshold = max(lower, floor * 1.8)
    # If an interruption fills the entire gap, the local quiet percentile
    # rises with it. A sustained step above BOTH sides warrants a probe,
    # even though it is not sufficient to label the interruption as speech.
    if floor >= max(4*MIN_RMS, 2*max(refs)):
        threshold = max(lower, floor)
    # A receding edge warrants a more sensitive check over exactly the region
    # the old label used to cover. Avoid interpreting steady noise as speech.
    active = core >= threshold
    for side, drift in (("left", shrink_l), ("right", shrink_r)):
        if drift < SHRINK_MS:
            continue
        length = (drift - LOCAL_PAD_MS + FRAME_MS - 1) // FRAME_MS
        region = slice(None, length) if side == "left" else slice(-length, None)
        suspected = core[region] >= max(lower, floor * 1.35)
        if np.count_nonzero(suspected) >= 2:
            active[region] |= suspected
            info["reasons"].append(side + "_shrink")

    if not active.any():
        return info
    edges = np.flatnonzero(np.diff(active, prepend=False, append=False))
    lengths = edges[1::2] - edges[::2]
    longest = int(lengths.max()) * FRAME_MS
    if longest < 2*FRAME_MS:  # A single click is weak evidence of missed speech.
        info["reasons"].clear()
        return info
    peak = float(core.max())
    info["reasons"].append("uncovered_activity")
    info.update(risk=True, active_ms=min(uncovered, int(active.sum())*FRAME_MS),
                peak_rms=round(peak, 6), floor_rms=round(floor, 6),
                reference_rms=round(reference, 6))
    # Reserve strong for sustained activity with marked modulation, never for
    # an old timestamp shift on its own or a uniformly noisy background.
    loud = core >= max(4*floor, 0.20*reference, 4*MIN_RMS)
    info["strong"] = (longest >= 120 and np.count_nonzero(loud) >= 3
                      and (longest >= 240 or len(info["reasons"]) > 1))
    info["probe_chunks_ms"] = _probes(a, b)
    return info


def inspect_switches(runs):
    """One audit entry per aligned, non-overlapping language switch, in order.

    The caller already handles alignment failures and overlapping neighbors.
    Never bridge a failed run by comparing its two non-adjacent neighbors.
    """
    return [_inspect(left, right, i)
            for i, (left, right) in enumerate(zip(runs, runs[1:]), 1)
            if left.lang != right.lang and left.parts and right.parts
            and not left.problem and not right.problem and left.bounds()[1] <= right.bounds()[0]]
