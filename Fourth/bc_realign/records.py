"""Bridge restored B/C rows and the single-attribution alignment jobs.

The assistant and semantic segments remain authoritative. New phrases replace
only the timed children within each segment, even when the speaker switches.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

from fourth_asr.timestamped_source import LANGUAGE, parse_record

# These readers are also used by classify_timestamps_abc. They only need the
# standard library (recast_1s imports soundfile inside its WAV reader).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Data-Scripts"))
from build_sft import normalize_source_record
from filter_multilingual import language as normalized_language
from recast_1s import span_units
from recast_terms_1s import align_parts, compact


def _term_source(row):
    """Construct the same temporary reference as recast_terms_1s for both batches."""
    term, sentence = ((row.get("术语"), row.get("句子")) if "句子" in row
                      else (row.get("term"), row.get("text")))
    if not all(isinstance(v, str) and v.strip() for v in (row.get("audio"), term, sentence)):
        raise ValueError("expected annotated Fourth record or single-speaker TTS term")
    if "<" in sentence or ">" in sentence:
        raise ValueError("unexpected attribution in single-speaker TTS")
    for key in ("text", "split_text"):
        if key in row and (not isinstance(row[key], str) or compact(row[key]) != compact(sentence)):
            raise ValueError(f"TTS {key} differs from reference")
    # A language supplied only on a timestamp is still authoritative. Use
    # recast_terms_1s's zh/spk1 default only for the known term schemas.
    items = [row, *row["timestamps"]]
    for stamp in row["timestamps"]:
        if isinstance(stamp.get("spans"), list):
            items.extend(s for s in stamp["spans"] if isinstance(s, dict))
    codes = [s[k] for s in items for k in ("language", "lang") if k in s]
    lang = codes[0] if codes else "zh"
    if (not isinstance(lang, str) or not re.fullmatch(LANGUAGE, lang)
            or any(code != lang for code in codes) or row.get("speaker", "spk1") != "spk1"):
        raise ValueError("invalid TTS language or speaker")
    stamps = align_parts(row["timestamps"], sentence, lang)
    return dict(audios=[row["audio"]], timestamps=stamps,
                messages=[dict(role="assistant", content=f"<{lang}><spk1>{sentence}")],
                output=dict(segments=[dict(source_text=t["text"]) for t in stamps]))


def _read(row):
    if not isinstance(row, dict):
        raise ValueError("expected B/C object")
    stamps = row.get("timestamps")
    if not isinstance(stamps, list) or not stamps or any(not isinstance(t, dict) for t in stamps):
        raise ValueError("missing or invalid timestamps")
    ends = [t.get("end_ms") for t in stamps]
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in ends):
        raise ValueError("invalid timestamp end_ms")
    bound = max(ends)
    for key, scale in (("duration_ms", 1), ("duration_s", 1000)):
        if key in row:
            d = row[key]
            if type(d) not in (float, int) or not math.isfinite(d) or d <= 0 or bound > scale * d + 1:
                raise ValueError(f"timestamp exceeds {key}")

    if "messages" not in row and "output" not in row:
        source = _term_source(row)
    else:
        # Match recast_1s's empty-span fallback. Never discard malformed children.
        source = dict(row, timestamps=[dict(t, spans=None) if t.get("spans") == [] else t
                                       for t in stamps])
    try:
        parents = parse_record(source, bound)
    except ValueError:
        # Some source copies wrap lines differently. Keep the original messages
        # in the output and use Fourth's checked training view for these rows.
        normalized = normalize_source_record(source)
        if normalized is source:
            raise
        parents = parse_record(normalized, bound)
    if "index" in stamps[0]:
        stamps = sorted(stamps, key=lambda t: t["index"])
    return stamps, parents


def _parts(row):
    stamps, parents = _read(row)
    previous = 0
    for stamp, parent in zip(stamps, parents):
        # Fourth allows a scalar on a mixed parent. It cannot describe every
        # child, but an unrelated language or speaker is still a conflict.
        for index, field in enumerate(("language", "speaker")):
            if stamp.get(field) is not None and not any(p[index] == stamp[field] for p in parent.spans):
                raise ValueError(f"conflicting {field} on parent timestamp")
        # Merge pure separator children exactly as the 1s builder does, without
        # moving a word or an attribution marker across a semantic boundary.
        original = parent.children or (parent,)
        if original[0].start_ms < previous:
            raise ValueError("timed spans out of chronological order")
        previous = original[-1].start_ms
        timed = span_units([parent], Counter())
        raw = [s for s, u in zip(stamp.get("spans") or [stamp], original) if u.text.strip()]
        if not timed or len(timed) != len(raw) or "".join(u.text for u in timed) != parent.text:
            raise ValueError("cannot assign separator to adjacent timed text")
        parts = []
        for child, item in zip(timed, raw):
            if len(child.spans) != 1:
                raise ValueError("mixed language or speaker without separate timed spans")
            lang, speaker, text = child.spans[0]
            start, end = round(child.start_ms), round(child.end_ms)
            if start >= end:
                raise ValueError("interval collapses at millisecond precision")
            unit = dict(text=text, lang=normalized_language(lang) or lang, speaker=speaker,
                        start_ms=start, end_ms=end)
            reading = item.get("alignment_text")
            if reading is None and len(timed) == 1:
                reading = stamp.get("alignment_text")
            if reading is not None:
                if not isinstance(reading, str) or not reading.strip():
                    raise ValueError("invalid alignment_text")
                unit["alignment_text"] = reading
            parts.append((unit, lang, item if parent.children else {}))
        yield stamp, parent, parts


def extract(row: dict) -> list[dict]:
    """Return exact display text, optional spoken reading and rough timing hints."""
    return [unit for _, _, parts in _parts(row) for unit, _, _ in parts]


def untimed_source(row: dict, duration_ms: int) -> dict:
    """Search a short, single-attribution recording when only the old timing fails.

    The returned copy is an alignment input only. Pass it to rebuild with
    measured phrases on success, and retain the original row on failure.
    """
    if type(duration_ms) not in (int, float) or not 0 < duration_ms <= 90000:
        raise ValueError("whole-recording search requires positive audio up to 90 s")
    stamps = row.get("timestamps") if isinstance(row, dict) else None
    if not isinstance(stamps, list) or not stamps or any(not isinstance(t, dict) for t in stamps):
        raise ValueError("missing or invalid timestamps")

    # Give every existing unit the same search window. No proportional cuts,
    # timing-based sorting or fabrication of missing semantic units.
    windows = []
    for stamp in stamps:
        updated = dict(stamp, start_ms=0, end_ms=duration_ms)
        children = stamp.get("spans")
        if children is not None:
            if not isinstance(children, list) or any(not isinstance(s, dict) or s.get("spans") for s in children):
                raise ValueError("invalid timed spans")
            updated["spans"] = [dict(s, start_ms=0, end_ms=duration_ms) for s in children]
        windows.append(updated)
    source = dict(row, timestamps=windows)

    # Run the same validation as extract, including index order, every text
    # copy and all attribution tags. Check full language tags before shortening.
    states = {(lang, speaker) for _, parent, _ in _parts(source) for lang, speaker, _ in parent.spans}
    if len(states) != 1:
        raise ValueError("whole-recording search requires a single language and speaker")
    try:
        extract(row)
    except (ValueError, OverflowError):
        return source
    # Without duration metadata a well-formed interval can still exceed the WAV.
    if any(t["end_ms"] > duration_ms for t in stamps):
        return source
    raise ValueError("source already has valid timing")


def _retime(item, start, end):
    # Word/character and merge-origin timings belong to the old alignment.
    out = dict(item, start_ms=start, end_ms=end)
    for key in ("merge_source_units", "words", "chars", "word_timestamps", "char_timestamps"):
        out.pop(key, None)
    if "duration_ms" in out:
        out["duration_ms"] = end - start
    if "duration_s" in out:
        out["duration_s"] = (end - start) / 1000
    return out


def _phrases(unit, lang, item, group):
    if not isinstance(group, list) or not group:
        raise ValueError("expected nonempty phrase group")
    spans = []
    for phrase in group:
        if not isinstance(phrase, dict):
            raise ValueError("invalid phrase")
        text, start, end = (phrase.get(k) for k in ("text", "start_ms", "end_ms"))
        if (not isinstance(text, str) or not text.strip() or type(start) is not int
                or type(end) is not int or not 0 <= start < end):
            raise ValueError("invalid phrase text or interval")
        if spans and start < spans[-1]["end_ms"]:
            raise ValueError("overlapping phrases within one aligned unit")
        # Preserve extra child metadata only when its scope has not changed.
        span = _retime(item if len(group) == 1 else {}, start, end)
        span.pop("index", None)
        span.update(text=text, text_plain=text, language=lang, speaker=unit["speaker"])
        if "source_text" in span:
            span["source_text"] = text
        if "alignment_text" in phrase:
            span["alignment_text"] = phrase["alignment_text"]
        elif len(group) == 1 and "alignment_text" in unit:
            span["alignment_text"] = unit["alignment_text"]
        spans.append(span)
    if "".join(s["text_plain"] for s in spans) != unit["text"]:
        raise ValueError("phrases differ from original display text")
    return spans


def rebuild(row: dict, units: list[dict], groups: list[list[dict]]) -> dict:
    """Project one phrase group per extracted unit back to its original parent."""
    if not isinstance(groups, list) or not isinstance(units, list) or len(groups) != len(units):
        raise ValueError("expected one phrase group per extracted unit")
    times, pos = [], 0
    for stamp, parent, parts in _parts(row):
        children = []
        for unit, lang, item in parts:
            if pos >= len(units) or units[pos] != unit:
                raise ValueError("units differ from source record")
            children.extend(_phrases(unit, lang, item, groups[pos]))
            pos += 1
        updated = _retime(stamp, children[0]["start_ms"], max(c["end_ms"] for c in children))
        updated.update(spans=children, text_plain=parent.text)
        if len(parts) == 1 and len(children) > 1 and "alignment_text" in units[pos - 1]:
            # A reading for the whole phrase cannot be sliced at display-text
            # offsets (e.g. 23 vs 二十三). Preserve it at its original scope.
            updated.setdefault("alignment_text", units[pos - 1]["alignment_text"])
        for field in ("language", "speaker"):
            values = list(dict.fromkeys(child[field] for child in children))
            updated[field + "s"] = values
            if len(values) == 1:
                updated[field] = values[0]
            else:
                updated.pop(field, None)
        times.append(updated)
    if pos != len(units):
        raise ValueError("extra units for source record")
    result = dict(row, timestamps=times)
    encoded = isinstance(row.get("output"), str)
    annotation = json.loads(row["output"]) if encoded else row.get("output")
    if annotation:
        segments = []
        for segment, stamp in zip(annotation["segments"], times):
            if "start_ms" in segment or "end_ms" in segment:
                segment = _retime(segment, stamp["start_ms"], stamp["end_ms"])
            if "spans" in segment:
                segment = dict(segment, spans=stamp["spans"])
            segments.append(segment)
        if segments != annotation["segments"]:
            updated = dict(annotation, segments=segments)
            result["output"] = json.dumps(updated, ensure_ascii=False) if encoded else updated
    # Validate all new intervals, coverage and attribution with Fourth itself.
    if len(extract(result)) != sum(map(len, groups)):
        raise ValueError("rebuilt timed spans do not match the phrase count")
    return result
