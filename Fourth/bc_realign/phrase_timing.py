"""Bounded Qwen timestamp correction for already segmented B/C recordings.

All times are in milliseconds on the recording clock. Never spread text
uniformly over audio or borrow timestamps across a speaker/language change.
"""
from __future__ import annotations

POLICY = "qwen_phrase_v2"
BOUNDED = "qwen_bounded_v3"
NATIVE = "qwen_native_v1"
SWITCH = "qwen_switch_v1"
MAX_MOVE_MS = 160
MAX_JOIN_MS = 160
MAX_BOUNDARY_OVERLAP_MS = 80
MAX_ZERO_CHAIN = 2
MAX_SHARED_MS = 1000


def is_native(policy):
    return policy in (NATIVE, SWITCH)


class Rejected(ValueError):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


def _join_zero(words):
    """Keep zero-length letters with a neighbouring timed word of the same phrase."""
    groups = []
    i = 0
    while i < len(words):
        word = words[i]
        if word["start_ms"] < word["end_ms"]:
            groups.append(word)
            i += 1
            continue
        j = i + 1
        while j < len(words) and words[j]["start_ms"] == words[j]["end_ms"]:
            j += 1
        if j - i > MAX_ZERO_CHAIN:
            raise Rejected("zero_chain", f"{j-i} consecutive untimed words")
        left = words[j-1]["end_ms"] - groups[-1]["end_ms"] if groups else float("inf")
        right = words[j]["start_ms"] - word["start_ms"] if j < len(words) else float("inf")
        if min(left, right) > MAX_JOIN_MS:
            raise Rejected("zero_isolated", "no close timed neighbour inside phrase")
        text = "".join(t["text"] for t in words[i:j])
        if left <= right:
            prev = groups[-1]
            groups[-1] = dict(prev, text=prev["text"] + text, end_ms=words[j-1]["end_ms"])
        else:
            following = words[j]
            groups.append(dict(following, text=text + following["text"], start_ms=word["start_ms"]))
            j += 1
        i = j
    return groups


def _correct(words, previous, fix):
    import numpy as np

    start = max(previous, words[0]["start_ms"])
    end = words[-1]["end_ms"]
    if start - words[0]["start_ms"] > MAX_BOUNDARY_OVERLAP_MS:
        raise Rejected("phrase_overlap", f"overlap with previous phrase {previous} ms")
    if start >= end or not any(w["start_ms"] < w["end_ms"] for w in words):
        raise Rejected("no_anchor", "phrase lacks positive acoustic bounds")

    raw = [x for w in words for x in (w["start_ms"], w["end_ms"])]
    high = start
    for t in raw:
        if high - t > MAX_MOVE_MS:
            raise Rejected("large_reversal", f"timestamp moved backwards {high} -> {t} ms")
        high = max(high, t)

    # Use the installed Qwen processor on this phrase only. The entire
    # recording was inferred once. The official CPU step needs no GPU retry.
    proposed = fix(np.asarray(raw, dtype=np.int64))
    if len(proposed) != len(raw) or any(type(t) is not int for t in proposed):
        raise Rejected("bad_fix", "unexpected Qwen timestamp correction result")
    # Preserve the first onset of the run and every phrase's release time.
    # At a small intra-run boundary overlap only the next onset may advance.
    times = [start, *(min(end, max(start, t)) for t in proposed[1:-1]), end]
    if any(b < a for a, b in zip(times, times[1:])):
        raise Rejected("bad_fix", "Qwen timestamps still run backwards")
    if any(abs(t-x) > MAX_MOVE_MS for t, x in zip(times, raw)):
        raise Rejected("large_move", "correction exceeds permitted displacement")
    # Qwen can interpolate a long chain. Such invented word boundaries are
    # unsuitable as evidence of when a streaming commit became possible.
    anchors = set(raw) | {start}
    if any(t not in anchors for t in times):
        raise Rejected("interpolation", "correction requires interpolated word boundaries")
    fixed = [dict(w, start_ms=times[2*i], end_ms=times[2*i+1]) for i, w in enumerate(words)]
    return _join_zero(fixed)


def _shared_intervals(words):
    """Join an overlapping pair with ordered onsets AND ordered offsets.

    Preserve its observed outer interval. Never infer the internal cut, join
    across a phrase boundary, hide a backward onset, or conceal a held word.
    The latter is checked by screen_sft on the first word's commit turn.
    """
    out = []
    i = 0
    while i < len(words):
        w = words[i]
        if i + 1 < len(words):
            n = words[i+1]
            a, b = w["start_ms"], w["end_ms"]
            c, d = n["start_ms"], n["end_ms"]
            if (a <= c < b < d and b-c > MAX_MOVE_MS and d-a <= MAX_SHARED_MS
                    and (i == 0 or words[i-1]["end_ms"] <= a)
                    and (i+2 == len(words) or d <= words[i+2]["start_ms"])
                    and (i > 0 or (words[-1]["end_ms"]+999)//1000 - (b+999)//1000 < 2)):
                out.append(dict(w, text=w["text"] + n["text"], end_ms=d))
                i += 2
                continue
        out.append(w)
        i += 1
    return out


def reconcile(groups, left, right, fix, trace, *, bounded=False):
    """Apply a local repair only to affected phrases. Retain original values for audit."""
    previous = left
    result = []
    for index, words in enumerate(groups, 1):
        if not words:
            raise ValueError("empty lexical content")
        flags = set()
        prior = previous
        for w in words:
            a, b = w["start_ms"], w["end_ms"]
            if not (left <= a <= right and left <= b <= right):
                flags.add("out_of_range")
            if a < prior:
                flags.add("overlap")
            if a >= b:
                flags.add("zero" if a == b else "reversed")
            prior = b
        if flags:
            entry = dict(unit=index, flags=sorted(flags), previous_ms=previous,
                         raw=[[w["text"], w["start_ms"], w["end_ms"]] for w in words])
            trace.append(entry)
            try:
                if "out_of_range" in flags:
                    raise Rejected("out_of_range", f"outside search window {left}..{right} ms")
                candidates = _shared_intervals(words) if bounded else words
                fixed = _correct(candidates, previous, fix)
                if len(candidates) != len(words):
                    entry["shared_pairs"] = len(words) - len(candidates)
                cursor = previous
                for w in fixed:
                    if not cursor <= w["start_ms"] < w["end_ms"] <= right:
                        raise Rejected("bad_fix", "invalid final word interval")
                    cursor = w["end_ms"]
                if (cursor != words[-1]["end_ms"] or
                        "".join(w["text"] for w in fixed) != "".join(w["text"] for w in words)):
                    raise Rejected("bad_fix", "phrase text or end changed")
            except Rejected as exc:
                entry["rejected"] = exc.kind
                raise ValueError(f"phrase {index}: {exc}") from exc
            entry["applied_ms"] = [[w["start_ms"], w["end_ms"]] for w in fixed]
            entry["joined"] = len(words) - len(fixed)
            words = fixed
        previous = words[-1]["end_ms"]
        result.append(words)
    return result
