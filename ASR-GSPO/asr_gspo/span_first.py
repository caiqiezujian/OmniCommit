"""Read the original timestamped GSPO partition with Fourth's SFT timing rules."""
from __future__ import annotations

from pathlib import Path
import sys

from fourth_asr.semantic_preparation import prepare_units
from fourth_asr.timestamped_source import TAG, reference_spans

# Import the exact data builders used by Fourth/run_sft_1s.sh. They live in
# Data-Scripts, outside the fourth_asr package, and import one another by name.
_scripts = str(Path(__file__).resolve().parents[2] / "Fourth" / "Data-Scripts")
if _scripts not in sys.path:
    sys.path.insert(0, _scripts)
from build_sft import normalize_source_record
from recast_1s import span_units


def _interval(item, context):
    if not isinstance(item, dict):
        raise ValueError(f"{context} must be an object")
    if item.get("trusted", True) is not True:
        raise ValueError(f"{context} timing is not trusted")
    if "start_ms" in item or "end_ms" in item:
        if "start_ms" not in item or "end_ms" not in item:
            raise ValueError(f"{context} requires both start_ms and end_ms")
        return dict(item)
    if any(type(item.get(k)) not in (float, int) for k in ("start", "end")):
        raise ValueError(f"{context} requires start_ms/end_ms or start/end in seconds")
    # Leave range, finiteness, order and parent/child validation to Fourth.
    return dict(item, start_ms=round(item["start"] * 1000, 9), end_ms=round(item["end"] * 1000, 9))


def _segment_text(stamp, index):
    """Reconstruct missing output.segments only from explicit timestamp text."""
    for key in ("source_text", "text", "text_plain"):
        if isinstance(stamp.get(key), str):
            return stamp[key]
    if stamp.get("spans"):
        parts = []
        for child in stamp["spans"]:
            text = child.get("text_plain", child.get("text"))
            if not isinstance(text, str):
                raise ValueError(f"segment {index} span requires text or text_plain")
            parts.append(TAG.sub("", text))
        return "".join(parts)
    raise ValueError(f"segment {index} lacks text and output.segments is unavailable")


def _source(row):
    stamps = row.get("timestamps")
    if not isinstance(stamps, list) or not stamps:
        raise ValueError("span-first requires nonempty timestamps with segment intervals")
    normalized = []
    for i, item in enumerate(stamps, 1):
        stamp = _interval(item, f"timestamp {i}")
        children = stamp.get("spans")
        if children is not None:
            if not isinstance(children, list):
                raise ValueError(f"timestamp {i}.spans must be an array or null")
            # Exactly as in recast_1s: absent, null or [] means use the parent.
            # Invalid nonempty spans are never silently replaced by coarse timing.
            stamp["spans"] = [_interval(child, f"timestamp {i} span {j}")
                              for j, child in enumerate(children, 1)] or None
        normalized.append(stamp)
    source = dict(row, timestamps=normalized)
    if row.get("output") is None:
        if any("index" in t for t in normalized):
            if not all(type(t.get("index")) is int for t in normalized):
                raise ValueError("Invalid timestamp index")
            normalized.sort(key=lambda t: t["index"])
        source["output"] = dict(segments=[dict(source_text=_segment_text(t, i))
                                          for i, t in enumerate(normalized, 1)])
    return normalize_source_record(source)


def prepare_spans(row, duration_ms, chunk_ms):
    """Return marked reference parts and gap-free character offsets for scoring only."""
    source = _source(row)
    parents, stats = prepare_units(source, duration_ms, chunk_ms=chunk_ms,
                                   short_ms=0, release_on="source-segment")
    units = span_units(parents, stats)
    parts = list(reference_spans(source))
    reference = "".join(text for _, _, text in parts)
    alignment = []
    start = 0
    for unit in units:
        text = unit.text
        end = start + len(text)
        if not text.strip() or text != reference[start:end]:
            raise ValueError(f"span-first text differs at reference offset {start}")
        alignment.append(dict(text=text, start_ms=unit.start_ms, end_ms=unit.end_ms,
                              char_start=start, char_end=end))
        start = end
    if not alignment or start != len(reference):
        raise ValueError("span-first requires timed coverage of the entire reference")
    counts = {key: stats[key] for key in ("segments_with_spans", "fallback_segments", "timed_spans")}
    return parts, alignment, counts
