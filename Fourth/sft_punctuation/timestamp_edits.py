"""把已核实的换语种句号同步到标注各层，保留原时间、标签和排版。"""

import orjson
from switch_rules import normalize_source_record, reference_spans

# switch_rules adds Fourth/Data-Scripts to the import path.
# isort: split
from build_sft import MARKED_PART, _nonlayout_text, _timed_text_fields

from fourth_asr.timestamped_source import HEADER_TIME, parse_record


def _render(text, offset, edits, *, headers=False):
    """Map transcript positions to raw string indices, ignoring tags and layout."""
    masked = HEADER_TIME.sub(lambda m: " " * len(m[0]), text) if headers else text
    changes = []
    for part in MARKED_PART.finditer(masked):
        if part.lastgroup != "body":
            continue
        end = offset + len(part[0])
        for pos, point in edits.items():
            if offset <= pos < end:
                i = part.start() + pos - offset
                if text[i] != point["original"]:
                    raise ValueError("标注副本中的目标字符不是原句号")
                changes.append((i, point["replacement"]))
        offset = end
    for i, replacement in sorted(changes, reverse=True):
        text = text[:i] + replacement + text[i + 1 :]
    return text


def apply_edits(row, points):
    """Edit a private row in place. A deletion must not empty a timed fragment."""
    ref = reference_spans(normalize_source_record(row))
    bases = []
    cursor = 0
    for _, _, body in ref:
        bases.append(cursor)
        cursor += len(_nonlayout_text(body))
    edits = {}
    for point in points:
        i, k = point["run"], point["offset"]
        body = ref[i][2]
        if body[k] != point["original"]:
            raise ValueError("参考转录中的目标字符不是原句号")
        edits[bases[i] + len(_nonlayout_text(body[:k]))] = point

    answer = next(
        m
        for m in row["messages"]
        if isinstance(m, dict) and m.get("role") == "assistant"
    )
    encoded = isinstance(row["output"], str)
    output = orjson.loads(row["output"]) if encoded else row["output"]
    # Freeze original offsets before deleting any characters, even when one
    # semantic block contains multiple languages.
    fields = list(_timed_text_fields(output["segments"], row["timestamps"]))
    segment_ids = {id(segment) for segment in output["segments"]}
    for item, key, start in fields.copy():
        if id(item) in segment_ids:
            for extra in ("text", "text_plain"):
                if isinstance(item.get(extra), str) and _nonlayout_text(
                    item[extra]
                ) == _nonlayout_text(item[key]):
                    fields.append((item, extra, start))
    skipped = []
    for item, key, start in fields:
        point = edits.get(start)
        if (
            point
            and not point["replacement"]
            and _nonlayout_text(item[key]) == point["original"]
        ):
            skipped.append(edits.pop(start))
    if not edits:
        return skipped

    expected = list(ref)
    for point in edits.values():
        i, k = point["run"], point["offset"]
        lang, speaker, body = ref[i]
        expected[i] = lang, speaker, body[:k] + point["replacement"] + body[k + 1 :]
    for key in ("content", "content_original"):
        if answer.get(key) is not None:
            answer[key] = _render(answer[key], 0, edits, headers=key == "content")
    for item, key, start in fields:
        text = item[key]
        if not any(start <= pos < start + len(text) for pos in edits):
            continue
        revised = _render(text, start, edits)
        if revised == text:
            continue
        # A distinct pronunciation expansion is evidence from the aligner.
        # Only update literal copies of the transcript.
        if item.get("alignment_text") == text:
            item["alignment_text"] = revised
        item[key] = revised
    if encoded:
        row["output"] = orjson.dumps(output).decode()

    view = normalize_source_record(row)
    if reference_spans(view) != tuple(expected):
        raise ValueError("变更后正文或语种、说话人归属发生意外变化")
    times = [
        dict(t, spans=None) if t.get("spans") == [] else t for t in view["timestamps"]
    ]
    parse_record(
        dict(view, timestamps=times),
        max(t["end_ms"] for t in times),
        release_on="timed-span",
    )
    return skipped
