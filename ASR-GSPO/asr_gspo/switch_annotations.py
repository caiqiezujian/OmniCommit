"""Validate language/speaker switch-onset annotations used by the GSPO scorer."""

import math
import re

from fourth_asr.timestamped_source import LANGUAGE, SPEAKER, TAG

MARKER = re.compile(r"\[(\d+(?:\.\d+)?)ms\]")


def _tagged_spans(text):
    """Keep exact body text, plus original header locations for audit checks."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Assistant transcription must be nonempty text")
    result, pending, pending_space = [], [], ""
    language = speaker = None
    position = 0

    def append_body(body):
        nonlocal pending, pending_space
        if not body:
            return
        if "<" in body or ">" in body:
            raise ValueError("Malformed tag or literal angle bracket in reference text")
        if not body.strip():
            if pending or not result:
                pending_space += body
            else:
                result[-1]["text"] += body
            return
        if language is None or speaker is None:
            raise ValueError("Initial transcription requires language and speaker headers")
        body = pending_space + body
        if result and (result[-1]["language"], result[-1]["speaker"]) == (language, speaker):
            result[-1]["text"] += body
        else:
            result.append({"language": language, "speaker": speaker, "text": body,
                           "_headers": list(pending)})
        pending, pending_space = [], ""

    for match in TAG.finditer(text):
        append_body(text[position:match.start()])
        tag = match.group(1)
        if re.fullmatch(SPEAKER, tag):
            kind, speaker = "speaker", tag
        elif tag == tag.lower() and re.fullmatch(LANGUAGE, tag):
            kind, language = "language", tag
        else:
            raise ValueError("Unknown reference tag: " + tag)
        if any(header["kind"] == kind for header in pending):
            raise ValueError("Consecutive " + kind + " headers without speech text")
        pending.append({"kind": kind, "char_start": match.start(),
                        "char_end": match.end(), "tag": match.group(0)})
        position = match.end()
    append_body(text[position:])
    if pending:
        raise ValueError("Reference ends with attributes but no speech text")
    if pending_space:
        if not result:
            raise ValueError("Reference contains no speech text")
        result[-1]["text"] += pending_space
    if not result:
        raise ValueError("Reference contains no speech text")
    offset = 0
    for span in result:
        span["char_start"] = offset
        offset += len(span["text"])
    return result


def _remove_markers(content):
    """Return de-marked text and each marker's position in that original text."""
    markers, removed = [], 0
    for match in MARKER.finditer(content):
        markers.append({"time_ms": float(match.group(1)), "position": match.start() - removed})
        removed += len(match.group(0))
    return MARKER.sub("", content), markers


def switch_onsets(record, reference, duration_ms):
    """Validate times against the recording and header positions against the unmarked transcript."""
    timestamps = record.get("timestamps", [])
    if not isinstance(timestamps, list) or not all(isinstance(s, dict) for s in timestamps):
        raise ValueError("timestamps must be a list of objects")
    if not any("time_ms" in s for s in timestamps):
        return []
    messages = record.get("messages")
    if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
        raise ValueError("messages must be an array of objects")
    assistants = [(i, message) for i, message in enumerate(messages) if message.get("role") == "assistant"]
    if len(assistants) != 1:
        raise ValueError("Source requires exactly one assistant transcription")
    message_index, message = assistants[0]
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("Assistant content must be text")
    original, markers = _remove_markers(content)
    supplied_original = message.get("content_original")
    if supplied_original is not None and supplied_original != original:
        raise ValueError("content_original differs from content after removing inline timestamp markers")
    spans = _tagged_spans(original)
    if "".join(span["text"] for span in spans) != reference:
        raise ValueError("Switch annotations disagree with the reference text")
    if len(timestamps) != len(spans) - 1:
        raise ValueError("Every real language/speaker change needs exactly one timestamp; repeated headers do not")
    events = []
    previous_time = 0.0
    for before, after, raw in zip(spans, spans[1:], timestamps):
        changed = [key for key in ("language", "speaker") if before[key] != after[key]]
        if "message_index" in raw and (type(raw["message_index"]) is not int or raw["message_index"] != message_index):
            raise ValueError("Timestamp message_index does not identify the assistant transcription")
        if "changed" in raw:
            supplied = raw["changed"]
            if not isinstance(supplied, list) or len(supplied) != len(set(supplied)) or set(supplied) != set(changed):
                raise ValueError("Timestamp changed fields disagree with actual attribution change")
        for key in ("language", "speaker"):
            if key in raw and raw[key] != after[key]:
                raise ValueError("Timestamp " + key + " disagrees with reference text")
            if "previous_" + key in raw and raw["previous_" + key] != before[key]:
                raise ValueError("Timestamp previous_" + key + " disagrees with reference text")
        if "text" in raw and raw["text"] != after["text"]:
            raise ValueError("Timestamp text differs from the complete attributed span")
        time_ms = raw.get("time_ms")
        if type(time_ms) not in (float, int) or not math.isfinite(time_ms):
            raise ValueError("time_ms must be a finite number")
        if not previous_time < time_ms < duration_ms:
            raise ValueError("Switch times must strictly increase inside the current audio duration")
        previous_time = time_ms
        positions = raw.get("tag_positions", [])
        if not isinstance(positions, list) or any(not isinstance(p, dict) for p in positions):
            raise ValueError("tag_positions must be an array of objects")
        seen_positions = set()
        for supplied in positions:
            kind = supplied.get("kind")
            if kind not in changed or kind in seen_positions:
                raise ValueError("tag_positions must identify each supplied changed attribute once")
            seen_positions.add(kind)
            if "message_index" in supplied and (type(supplied["message_index"]) is not int or supplied["message_index"] != message_index):
                raise ValueError("tag_positions message_index is inconsistent")
            expected = next((p for p in after["_headers"] if p["kind"] == kind), None)
            if expected is None or any(supplied.get(key) != expected[key] for key in ("tag", "char_start", "char_end")):
                raise ValueError("tag_positions offsets must refer to the actual switch header in content_original")
            if type(supplied.get("char_start")) is not int or type(supplied.get("char_end")) is not int:
                raise ValueError("tag_positions offsets must be integer character positions")
        events.append(dict(char_start=after["char_start"], time_ms=float(time_ms),
                           lang=after["language"], speaker=after["speaker"]))

    # Positions refer to the text before inline time markers were inserted.
    marker_events = set()
    for marker in markers:
        matches = [i for i, (event, span) in enumerate(zip(events, spans[1:]))
                   if abs(event["time_ms"] - marker["time_ms"]) < 1e-6
                   and any(marker["position"] == h["char_start"] for h in span["_headers"])]
        if len(matches) != 1 or matches[0] in marker_events:
            raise ValueError("Inline timestamp marker must match one switch time and its original header position")
        marker_events.add(matches[0])
    return events
