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


@dataclass
class _Reference:
    pcm: np.ndarray
    source_start: int | None = None


def _seconds(start, end):
    return [start / _RATE, end / _RATE]


def _spans(rows, total, *, pcm_ranges=(), padding_changes=None):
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
        if start >= end:
            continue
        if pcm_ranges:
            # MOSS times a whole synthetic recording. A segment may begin or
            # end in our exact zero padding, where no source speaker exists.
            # Clip individual reports *before* merging same-label intervals:
            # two reports for a returning voice may overlap in silence alone.
            hits = [(lo, hi) for lo, hi in pcm_ranges if lo < end and start < hi]
            if not hits:
                if padding_changes is not None:
                    padding_changes.append({"标签": label, "报告_s": _seconds(start, end),
                                            "有效音频_s": [], "原因": "完全位于拼接间隔"})
                continue
            if len(hits) == 1:
                clipped = max(start, hits[0][0]), min(end, hits[0][1])
                if clipped != (start, end) and padding_changes is not None:
                    padding_changes.append({"标签": label, "报告_s": _seconds(start, end),
                                            "有效音频_s": _seconds(*clipped), "原因": "端点落在拼接间隔"})
                start, end = clipped
            # A report spanning actual PCM from multiple clips stays intact.
            # Only an independently verified last-reference match may use it.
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


def _match_anchors(anchors, spans, audit=None, *, first_id=1, minimum_samples=0):
    # A label touching multiple reference speakers cannot reliably identify either.
    touched = defaultdict(set)
    verified = {}
    for index, (start, end) in enumerate(anchors):
        speaker_id = first_id + index
        hits = [s for s in spans if s.intersects(start, end)]
        labels = {s.label for s in hits}
        for label in labels:
            touched[label].add(speaker_id)
        if audit is not None:
            audit[index]["命中局部标签"] = sorted(str(label) for label in labels)
        if len(labels) != 1 or None in labels:
            if audit is not None:
                audit[index]["结果"] = "参考区间内没有唯一有效标签"
            continue
        if any(s.start < start - len(_SILENCE) // 2 or s.end > end + len(_SILENCE) // 2 for s in hits):
            if audit is not None:
                audit[index]["结果"] = "参考标签越过参考音频边界"
            continue
        covered = sum(min(s.end, end) - max(s.start, start) for s in hits)
        if audit is not None:
            audit[index]["覆盖率"] = round(covered / (end - start), 4)
            audit[index]["结果"] = "参考覆盖不足"
        if covered >= max(minimum_samples, .65 * (end - start)):
            verified[speaker_id] = hits[0].label
    if audit is not None:
        for speaker_id, label in verified.items():
            audit[speaker_id - first_id]["结果"] = "已匹配" if len(touched[label]) == 1 else "同一标签出现在多位参考中"
    return {label: speaker_id for speaker_id, label in verified.items() if len(touched[label]) == 1}


def _known_speaker_bridge(spans, bounds, offset, total):
    """Recognize a single MOSS report continuing from the last reference into the query."""
    if len(bounds) < 2:
        # At the first change a single report over the entire input gives
        # no independent evidence that MOSS separated the voices at all.
        return None
    lo, hi = bounds[-1]
    hits = [s for s in spans if s.intersects(lo, hi) or s.intersects(offset, total)]
    bridges = [s for s in hits if s.intersects(lo, hi) and s.intersects(offset, total)]
    if len(bridges) != 1:
        return None
    bridge = bridges[0]
    if not bridge.label or any(s.label != bridge.label for s in hits):
        return None
    if any(s.label == bridge.label and s.intersects(a, b) for a, b in bounds[:-1] for s in spans):
        return None
    ref = _Span(max(lo, bridge.start), hi, bridge.label)
    query = _Span(offset, min(total, bridge.end), bridge.label)
    if (ref.end - ref.start < max(.6 * _RATE, .65 * (hi - lo)) or
            query.end - query.start < max(.6 * _RATE, .65 * (total - offset))):
        return None
    return bridge, ref, query


def _query_speech(spans, offset):
    """Partition the query at model boundaries. None denotes overlap/unattributed speech."""
    changes = defaultdict(list)
    for span in spans:
        if span.end <= offset:
            continue
        label = span.label if span.start >= offset else None
        changes[max(span.start, offset)].append((label, 1))
        changes[span.end].append((label, -1))

    active = defaultdict(int)
    parts = []
    previous = offset
    for point, events in sorted(changes.items()):
        if previous < point and active:
            label = next(iter(active)) if len(active) == 1 else None
            if parts and parts[-1].end == previous and parts[-1].label == label:
                parts[-1] = _Span(parts[-1].start, point, label)
            else:
                parts.append(_Span(previous, point, label))
        for label, delta in events:
            active[label] += delta
            if active[label] == 0:
                del active[label]
        previous = point
    return parts


class MossSpeakerGallery:
    """One meeting, one caller at a time. IDs are local to this gallery's lifetime.

    MOSS labels only have meaning within one inference. Replay a bounded example
    of each known speaker in that same inference to map the current labels.
    """

    def __init__(self, max_speakers=8):
        if type(max_speakers) is not int or not 1 <= max_speakers <= 8:
            raise ValueError("max_speakers must be between 1 and 8")
        self._anchors = []
        self._first_reference_id = 1
        self._limit = max_speakers

    def _input(self, pcm):
        parts, bounds = [], []
        offset = 0
        for reference in self._anchors:
            clip = reference.pcm
            bounds.append((offset, offset + clip.size))
            parts.extend((clip, _SILENCE))
            offset += clip.size + _SILENCE.size
        joined = np.concatenate([*parts, pcm]) if parts else pcm
        return joined, bounds, offset

    def identify_turn(self, pcm, infer, *, start_sample, target="whole", segment_number=None):
        """Compare one Web turn with known voices in a single joint MOSS call."""
        pcm = np.asarray(pcm, dtype=np.float32)
        if pcm.ndim != 1 or not np.isfinite(pcm).all() or start_sample < 0:
            raise ValueError("Expected finite mono 16 kHz meeting audio and a nonnegative start")
        if target not in ("whole", "tail"):
            raise ValueError("MOSS turn target must be whole or tail")
        if segment_number is not None and (type(segment_number) is not int or segment_number <= 0):
            raise ValueError("Meeting speaker segment number must be a positive integer")
        first_id = self._first_reference_id
        joined, bounds, offset = self._input(pcm)
        refs = []
        for i, ((lo, hi), ref) in enumerate(zip(bounds, self._anchors), first_id):
            origin = ref.source_start
            refs.append({"会议编号": i, "拼接输入_s": _seconds(lo, hi),
                         "原音频_s": None if origin is None else _seconds(origin, origin + hi - lo)})
        details = {"取样方式": target, "参考音频": refs, "参考间隔_s": _SILENCE.size / _RATE,
                   "本轮原音频_s": _seconds(start_sample, start_sample + pcm.size),
                   "本轮拼接输入_s": _seconds(offset, offset + pcm.size)}
        if segment_number is not None:
            details["说话段序号"] = segment_number

        def outcome(reason, decision="pending", speaker_id=None, evidence=()):
            return {"speaker_id": speaker_id, "decision": decision, "reason": reason,
                    "segments": [{"start_sample": start_sample + s.start - offset,
                                  "end_sample": start_sample + s.end - offset, "speaker_id": speaker_id}
                                 for s in evidence], "diagnostics": details}

        if not np.any(pcm):
            return outcome("查询区间为空或全零")
        if callable(getattr(infer, "with_diagnostics", None)):
            result = infer.with_diagnostics(joined)
            rows = result["segments"]
            if "raw_text" in result:
                details["MOSS原始输出"] = result["raw_text"]
            if "parse_error" in result:
                details["MOSS解析错误"] = result["parse_error"]
                details["MOSS返回分段"] = rows
                return outcome("MOSS输出未通过时间分段校验")
        else:
            rows = infer(joined)
        details["MOSS返回分段"] = rows
        padding_changes = []
        spans = _spans(rows, joined.size, pcm_ranges=[*bounds, (offset, joined.size)] if bounds else (),
                       padding_changes=padding_changes)
        if padding_changes:
            details["人工静音边界校正"] = padding_changes
        bridge = _known_speaker_bridge(spans, bounds, offset, joined.size) if target == "whole" else None
        if bridge:
            original, ref, query = bridge
            spans = [s for s in spans if s != original] + [ref, query]
            details["跨间隔同声核对"] = {"局部标签": original.label, "报告_s": _seconds(original.start, original.end),
                                       "已登记会议编号": first_id + len(bounds) - 1,
                                       "参考有效_s": _seconds(ref.start, ref.end),
                                       "查询有效_s": _seconds(query.start, query.end)}
        mapped = _match_anchors(bounds, spans, refs, first_id=first_id, minimum_samples=.6 * _RATE)
        if bridge and (len(mapped) != len(bounds) or mapped.get(original.label) != first_id + len(bounds) - 1):
            return outcome("同一标签跨过拼接间隔，但已有参考未全部辨清")
        parts = _query_speech(spans, offset)
        details["查询区间分段"] = [
            {"局部标签": s.label, "原音频_s": _seconds(start_sample + s.start - offset,
                                                     start_sample + s.end - offset)}
            for s in parts]
        if not parts:
            return outcome("MOSS没有标出查询区间的人声")

        durations = defaultdict(int)
        for s in parts:
            durations[s.label] += s.end - s.start
        if target == "tail":
            label = parts[-1].label
            if label is None:
                return outcome("换人后尾段有重叠或缺少标签")
            if not any(other is not None and other != label for other in durations):
                return outcome("混合轮只辨出一种声音，无法定位换人后的尾段")
            last_other = max(i for i, s in enumerate(parts) if s.label != label)
            selected = parts[last_other + 1:]
        else:
            label = max(durations, key=durations.get)
            if not bounds and segment_number in (1, 2) and len(durations) != 1:
                return outcome("登记开场声音时查询区间有多个标签或重叠，等待单人语音")
            if label is None or durations[label] < 2 * sum(durations.values()) / 3:
                return outcome("查询区间存在多声或重叠，缺少占主导的单人标签")
            selected = [s for s in parts if s.label == label]
        selected = [s for s in selected if np.any(pcm[s.start - offset:s.end - offset])]
        clean = sum(s.end - s.start for s in selected)
        details.update({"目标局部标签": label, "可用单人语音_s": clean / _RATE})
        if clean < .6 * _RATE:
            return outcome("可用单人语音不足0.6秒")
        if label in mapped:
            if bridge:
                return outcome("MOSS将末个参考和当前语音标成同一段，扣除拼接静音后两侧均匹配",
                               "known", mapped[label], selected)
            return outcome("与参考音频在同一次MOSS推理中获得相同标签", "known", mapped[label], selected)
        if len(mapped) != len(bounds):
            return outcome("已有参考未被唯一识别，无法确认是新人")
        best = max(selected, key=lambda s: s.end - s.start)
        opening = segment_number == 1 and not bounds
        minimum = .6 * _RATE if opening else 1.5 * _RATE
        if best.end - best.start < minimum:
            if opening:
                return outcome("登记开场1号需要至少0.6秒连续单人语音")
            return outcome("登记新编号需要至少1.5秒连续单人语音")
        # Omni's first boundary separates the second speaking span from the
        # first even when A never produced a usable reference. A third span
        # with a different label could still be A, so do not invent #3.
        order_only = segment_number == 2 and not bounds
        if first_id == 2 or (not bounds and segment_number is not None and segment_number > 2):
            return outcome("缺少开场1号参考，当前声音可能是1号或新人")
        new_id = 2 if order_only else first_id + len(bounds)
        if new_id > self._limit:
            return outcome("已达到本场会议的说话人数上限")
        length = min(best.end - best.start, 5 * _RATE // 2)
        lo = (best.start + best.end - length) // 2 - offset
        self._anchors.append(_Reference(pcm[lo:lo + length].copy(), start_sample + lo))
        details["新增参考原音频_s"] = _seconds(start_sample + lo, start_sample + lo + length)
        if order_only:
            self._first_reference_id = new_id
            return outcome("开场1号缺少声学参考，本段有单人语音，按首次换人顺序登记2号",
                           "opening_order", new_id, selected)
        if opening:
            return outcome("MOSS在开场说话段识别到单人语音，登记为1号", "new", new_id, selected)
        return outcome("已核对全部参考，目标局部标签首次出现", "new", new_id, selected)

    def identify(self, pcm, infer):
        pcm = np.asarray(pcm, dtype=np.float32)
        if pcm.ndim != 1 or not np.isfinite(pcm).all():
            raise ValueError("Expected finite mono 16 kHz audio")
        if not pcm.size or not np.any(pcm):
            return []

        joined, bounds, offset = self._input(pcm)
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
                    self._anchors.append(_Reference(clip.copy()))
                    assigned[s.label] = len(self._anchors)

        usable = set(usable)
        return [{"start": (max(s.start, offset) - offset) / _RATE, "end": (s.end - offset) / _RATE,
                 "speaker_id": assigned.get(s.label) if s in usable else None}
                for s in current]
