"""Plan independent language windows on the current, possibly shortened, clean recording."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import groupby
from math import gcd
from pathlib import Path

import numpy as np

from . import acoustic, native_align, precut, records, switch_source
from .batching import RATE

PAD_MS = 400


@dataclass
class Region:
    first: int
    units: list
    chars: tuple
    hint: tuple | None
    clip: tuple | None = None
    sample_range: tuple | None = None
    donor: object = None
    overlap: bool = False  # At the boundary immediately before this region.
    notes: list = field(default_factory=list)
    options: list = field(default_factory=list)
    attempts: list = field(default_factory=list)

    @property
    def lang(self):
        return self.units[0]["lang"]

    @property
    def anchor(self):
        return self.clip or self.hint


def _hint(units, duration):
    # _targets projected the intersecting timed spans, or the original parent
    # if the span was unavailable. Never trust the default whole-row sentinel.
    spans = [u.get("search_ms") for u in units]
    if not all(s and 0 <= s[0] < s[1] <= duration+1 for s in spans):
        return None
    return round(min(s[0] for s in spans)), min(duration, round(max(s[1] for s in spans)))


def _groups(job, units, duration):
    if duration > native_align.MAX_MS:
        yield from acoustic.ranges(units)
        return
    split_speaker = job.get("overlap") or job.get("suspected_overlap")
    key = (lambda u: (u["lang"], u["block"])) if split_speaker else (lambda u: u["lang"])
    first = 0
    for _, group in groupby(units, key=key):
        part = list(group)
        yield first, part
        first += len(part)


def _clips(row, parts, frames, rate):
    """Only current synthesis coordinates. original_synthesis may predate shortening."""
    data = row.get("synthesis")
    clips = data.get("clips") if isinstance(data, dict) else None
    if not isinstance(clips, list) or not clips or data.get("sample_rate") != rate:
        return None
    if data.get("total_frames", frames) != frames:
        return None
    route = data.get("languages")
    previous = 0
    checked = []
    for i, clip in enumerate(clips):
        if not isinstance(clip, dict):
            return None
        a, b = clip.get("start_frame"), clip.get("end_frame")
        if type(a) is not int or type(b) is not int or not previous <= a < b <= frames:
            return None
        previous = a
        lang = clip.get("language")
        if isinstance(route, list) and len(route) == len(clips):
            lang = lang or route[i]
            if (not isinstance(route[i], str) or not isinstance(lang, str)
                    or records.normalized_language(route[i]) != records.normalized_language(lang)):
                return None
        if not isinstance(lang, str) or not records.normalized_language(lang):
            return None
        checked.append((records.normalized_language(lang), clip))
    # A shortened file may have consecutive pieces of the same language.
    # Combine only consecutive pieces and never combine separate A -> B -> A runs.
    if len(checked) == len(parts):
        groups = [(lang, [clip]) for lang, clip in checked]
    else:
        groups = [(lang, [c for _, c in g]) for lang, g in groupby(checked, key=lambda t: t[0])]
    if [g[0] for g in groups] != [part.lang for part in parts]:
        return None
    return [g[1] for g in groups]


def _donor(clip, root, rate):
    # Use the same crop and resampling phase as shorten_codeswitch_gaps.py.
    from shorten_codeswitch_gaps import read_donor

    if (not isinstance(clip.get("audio"), str) or not clip["audio"]
            or not all(type(clip.get(k)) is int for k in ("source_start_frame", "source_end_frame", "source_rate"))
            or not 0 <= clip["source_start_frame"] < clip["source_end_frame"] or clip["source_rate"] <= 0):
        raise ValueError("missing source frame mapping")
    audio = read_donor(dict(clip), Path(root), rate)
    if len(audio) != clip["end_frame"] - clip["start_frame"] or not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError("invalid donor audio")
    if rate != RATE:
        from scipy.signal import resample_poly
        factor = gcd(rate, RATE)
        audio = resample_poly(audio, RATE // factor, rate // factor)
    return audio


def _recover_hints(parts, row, job, recording_ms):
    # A positive but out-of-file child clock may have hidden a usable parent
    # at segmentation time. Parent boundaries must still cover the exact text.
    missing = [p for p in parts if not p.anchor]
    if missing:
        try:
            mapping = switch_source.original_map(row, job["units"])
            for p in missing:
                old = switch_source.old_region(row, mapping, *p.chars, recording_ms, parents=True)
                if old:
                    p.hint = _hint([u for u, _ in old], int(recording_ms))
                    p.notes.append("parent_anchor")
        except switch_source.BAD_SOURCE:
            pass
    # A shared parent containing several languages is not an independent
    # acoustic anchor for any of them. Do not feed the same window N times.
    shared = set()
    for i, (a, b) in enumerate(zip(parts, parts[1:])):
        if not a.clip and not b.clip and a.hint and a.hint == b.hint:
            shared.update([i, i+1])
    for i in shared:
        parts[i].hint = None
        parts[i].notes.append("shared_hint")


def regions(job, row, duration, frames, rate, root):
    units = precut.acoustic_units(job, duration, native=True)
    if not units:
        raise ValueError("no accepted phrases")
    parts = []
    cursor = 0
    for first, group in _groups(job, units, duration):
        end = cursor + sum(len(u["text"]) for u in group)
        parts.append(Region(first, group, (cursor, end), _hint(group, duration)))
        cursor = end
    if len(parts) == 1 and duration <= native_align.MAX_MS:
        return parts
    clips = _clips(row, parts, frames, rate)
    if clips:
        for part, group in zip(parts, clips):
            start, end = group[0]["start_frame"], max(c["end_frame"] for c in group)
            a = round(start*1000/rate)
            b = min(duration, round(end*1000/rate))
            if 40 <= b-a <= native_align.MAX_MS:
                part.clip = (a, b)
                # Do not quantize a physical edit to ms when slicing audio.
                part.sample_range = (round(start*RATE/rate), round(end*RATE/rate))
    elif row.get("synthesis") or row.get("original_synthesis"):
        parts[0].notes.append("unmatched_clips")

    _recover_hints(parts, row, job, frames*1000/rate)
    for i in range(1, len(parts)):
        left, right = parts[i-1:i+1]
        # A folder match for the recording is not evidence at every boundary.
        if left.clip and right.clip:
            cross = left.clip[1] > right.clip[0]
        elif left.hint and right.hint:
            cross = left.hint[1] > right.hint[0] and left.hint != right.hint
        else:
            cross = job.get("overlap", False) and len(parts) == 2
        right.overlap = bool(cross and left.units[-1]["speaker"] != right.units[0]["speaker"])
    if clips:
        for i, (part, group) in enumerate(zip(parts, clips)):
            if not part.clip or len(group) != 1:
                continue
            if part.overlap or (i+1 < len(parts) and parts[i+1].overlap):
                try:
                    part.donor = _donor(group[0], root, rate)
                except (OSError, RuntimeError, ValueError, TypeError, KeyError, ImportError, AttributeError, OverflowError):
                    part.notes.append("donor_unavailable")
    return parts


def window(parts, i, duration, *, retry=False):
    """Return (mode, left, right). An unknown start can depend on a previous prediction."""
    part = parts[i]
    if len(parts) == 1 and duration <= native_align.MAX_MS:
        return "whole", 0, duration
    if part.clip:
        return ("donor" if part.donor is not None else "clip"), *part.clip
    if part.hint:
        start, end = part.hint
        a, b = max(0, start-PAD_MS), min(duration, end+PAD_MS)
        if retry:
            # Repeat the inference up to a known opposing edge, never move or
            # truncate a predicted word and never divide a real overlap in two.
            if i and (prev := parts[i-1].anchor) and prev[1] <= start:
                a = max(a, (prev[1]+start)//2)
            if i+1 < len(parts) and (nxt := parts[i+1].anchor) and end <= nxt[0]:
                b = min(b, (end+nxt[0])//2)
        return ("bounded" if retry else "hint"), a, b
    if part.overlap:
        return None  # A serial prior can hide a simultaneous speaker.
    start = 0
    if i:
        prev = parts[i-1]
        if prev.options:
            start = prev.options[0].times[-1][1]
        elif prev.anchor:
            start = prev.anchor[1]
        else:
            return None
    stop = next((p.anchor[0] for p in parts[i+1:] if p.anchor), duration)
    return "sequential", max(0, start-PAD_MS), min(duration, stop+PAD_MS)
