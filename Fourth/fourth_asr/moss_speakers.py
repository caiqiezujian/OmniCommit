"""Experimental meeting IDs from a joint MOSS decode of reference clips and new audio."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np


_RATE = 16_000
_SILENCE = np.zeros(_RATE // 2, dtype=np.float32)


@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    label: str | None

    def intersects(self, start, end):
        return self.start < end and self.end > start


def _spans(rows, total):
    # Combine duplicate/overlapping reports for one local speaker before measuring coverage.
    by_label = defaultdict(list)
    for row in rows:
        begin, finish = float(row["start"]), float(row["end"])
        if not (math.isfinite(begin) and math.isfinite(finish)):
            raise ValueError("Non-finite MOSS segment timestamp")
        start, end = round(begin * _RATE), round(finish * _RATE)
        label = row["speaker"]
        if not isinstance(label, str) or not label.strip() or start < 0 or end > total + _RATE // 10:
            label = None
        start, end = max(0, start), min(total, end)
        if start < end:
            by_label[label].append((start, end))

    spans = []
    for label, intervals in by_label.items():
        merged = []
        for start, end in sorted(intervals):
            if merged and start < merged[-1].end:
                merged[-1] = _Span(merged[-1].start, max(end, merged[-1].end), label)
            else:
                merged.append(_Span(start, end, label))
        spans.extend(merged)
    return sorted(spans, key=lambda s: (s.start, s.end))


def _match_anchors(anchors, spans):
    # A label touching multiple reference speakers cannot reliably identify either.
    touched = defaultdict(set)
    verified = {}
    for speaker_id, (start, end) in enumerate(anchors, 1):
        hits = [s for s in spans if s.intersects(start, end)]
        labels = {s.label for s in hits}
        for label in labels:
            touched[label].add(speaker_id)
        if len(labels) != 1 or None in labels:
            continue
        if any(s.start < start - len(_SILENCE) // 2 or s.end > end + len(_SILENCE) // 2 for s in hits):
            continue
        covered = sum(min(s.end, end) - max(s.start, start) for s in hits)
        if covered >= .65 * (end - start):
            verified[speaker_id] = hits[0].label
    return {label: speaker_id for speaker_id, label in verified.items() if len(touched[label]) == 1}


class MossSpeakerGallery:
    """One meeting, one caller at a time. IDs are local to this gallery's lifetime.

    MOSS labels only have meaning within one inference. Replay a bounded example
    of each known speaker in that same inference to map the current labels.
    """

    def __init__(self, max_speakers=8):
        if type(max_speakers) is not int or not 1 <= max_speakers <= 8:
            raise ValueError("max_speakers must be between 1 and 8")
        self._anchors = []
        self._limit = max_speakers

    def identify(self, pcm, infer):
        pcm = np.asarray(pcm, dtype=np.float32)
        if pcm.ndim != 1 or not np.isfinite(pcm).all():
            raise ValueError("Expected finite mono 16 kHz audio")
        if not pcm.size or not np.any(pcm):
            return []

        parts, bounds = [], []
        offset = 0
        for clip in self._anchors:
            bounds.append((offset, offset + clip.size))
            parts.extend((clip, _SILENCE))
            offset += clip.size + _SILENCE.size
        joined = np.concatenate([*parts, pcm]) if parts else pcm
        spans = _spans(infer(joined), joined.size)
        assigned = _match_anchors(bounds, spans)
        # An unaccounted reference might be the apparent 'new' voice.
        can_enroll = len(assigned) == len(bounds)
        current = [s for s in spans if s.end > offset]
        usable = []
        for s in current:
            overlaps = any(t.label != s.label and t.intersects(max(s.start, offset), s.end) for t in current)
            if s.label and s.start >= offset and not overlaps and s.end - s.start >= _RATE:
                if np.any(pcm[s.start - offset:s.end - offset]):
                    usable.append(s)

        if can_enroll:
            for s in usable:
                if len(self._anchors) == self._limit:
                    break
                if s.label in assigned or s.end - s.start < 1.5 * _RATE:
                    continue
                length = min(s.end - s.start, 5 * _RATE // 2)
                begin = (s.start + s.end - length) // 2 - offset
                clip = pcm[begin:begin + length]
                if np.any(clip):
                    self._anchors.append(clip.copy())
                    assigned[s.label] = len(self._anchors)

        usable = set(usable)
        return [{"start": (max(s.start, offset) - offset) / _RATE, "end": (s.end - offset) / _RATE,
                 "speaker_id": assigned.get(s.label) if s in usable else None}
                for s in current]
