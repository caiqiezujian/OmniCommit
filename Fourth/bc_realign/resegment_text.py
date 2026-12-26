"""Lossless B/C text projection. All offsets are Python code points, zero-based, end-exclusive."""
from __future__ import annotations

import json
import re
from itertools import accumulate
import unicodedata

from bc_realign import partition, records, text_screen as screen
from fourth_asr import timestamped_source as source


def _reference(row):
    if "messages" in row:
        return source.reference_spans(row)
    if "术语" in row or ("term" in row and "text" in row):
        return source.reference_spans(records._term_source(row))
    # Simple timestamp-only rows have no independent marked transcript.
    units, _ = partition.read_phrases(row)
    runs = []
    for _, _, parts, _ in units:
        for lang, speaker, text in parts:
            state = lang or row.get("language"), speaker or row.get("speaker")
            if not re.fullmatch(source.LANGUAGE, state[0] or "") or not re.fullmatch(
                    source.SPEAKER, state[1] or ""):
                raise ValueError("缺少明确语种或说话人")
            if runs and runs[-1][:2] == state:
                runs[-1] = (*state, runs[-1][2] + text)
            else:
                runs.append((*state, text))
    return runs


def _source_map(row, runs):
    """Map old parents and children without treating their times or line breaks as cuts.

    Old text copies can omit layout whitespace. A boundary in that case goes
    immediately after the last non-space character on the left. The old reading
    belongs to its entire interval, never to a guessed substring of a number.
    """
    chars = [(lang, spk, ch) for lang, spk, text in runs for ch in text]
    visible = [entry for entry in chars if not entry[2].isspace()]
    ends = [0] + [i + 1 for i, entry in enumerate(chars) if not entry[2].isspace()]
    # If a newline/trailing space belongs to the previous speaker, honor
    # the marked transcript rather than assigning it to the next speaker.
    offset = count = 0
    for _, _, value in runs:
        count += len("".join(value.split()))
        offset += len(value)
        ends[count] = offset
    stamps = list(enumerate(row.get("timestamps", [])))
    if any("index" in t for _, t in stamps):
        stamps.sort(key=lambda pair: pair[1]["index"])
        if len({t["index"] for _, t in stamps}) != len(stamps):
            raise ValueError("重复的时间戳 index")

    annotation = row.get("output")
    if isinstance(annotation, str):
        annotation = json.loads(annotation)
    segments = annotation.get("segments") if isinstance(annotation, dict) else None
    if segments is not None and (not isinstance(segments, list) or len(segments) != len(stamps)):
        raise ValueError("output.segments 与旧时间戳数量不同")

    def locate(item, start, context, fallback=None):
        copies = {key: "".join(item[key].split()) for key in ("text_plain", "text", "source_text")
                  if key in item}
        if copies:
            length = len(source.TAG.sub("", next(iter(copies.values()))))
            end = start + length
            if end > len(visible):
                raise ValueError(context + " 超出原文")
            if length:
                source._check_metadata(dict(item, **copies), visible[start:end], context)
            elif any(source.TAG.sub("", part) for part in copies.values()):
                raise ValueError(context + " 空白标注不一致")
        elif fallback is not None:
            end = fallback
            if end > start:
                source._check_metadata(item, visible[start:end], context)
        else:
            raise ValueError(context + " 缺少正文")
        span = dict(start=ends[start], end=ends[end])
        if item.get("alignment_text"):
            span["alignment_text"] = item["alignment_text"]
        return span, end

    switches = {i for i in range(1, len(chars)) if chars[i-1][:2] != chars[i][:2]}

    def exact(items, refs, lo, hi):
        # Restore exact intra-block whitespace, even a pure-space child, when
        # the laid-out annotation is identical. Never move a hard boundary.
        parts = [source.TAG.sub("", item.get("text_plain", item.get("text", item.get("source_text", ""))))
                 for item in items]
        if "".join(parts) != "".join(c for _, _, c in chars[lo:hi]):
            return
        if any(ref["end"] in switches and ref["end"] != lo + length
               for ref, length in zip(refs, accumulate(map(len, parts)))):
            return
        for part, ref in zip(parts, refs):
            ref.update(start=lo, end=lo + len(part))
            lo += len(part)

    cursor, refs, parents = 0, [], []
    for ordinal, (pos, parent) in enumerate(stamps):
        context = f"timestamps[{pos}]"
        child_end, children = cursor, []
        for j, child in enumerate(parent.get("spans") or []):
            part, child_end = locate(child, child_end, f"{context}.spans[{j}]")
            children.append(part)
        if segments is not None:
            # Some timestamps carry only the interval; the display text lives
            # in output.segments. Check both when both are present.
            old = segments[ordinal]["source_text"]
            _, old_end = locate({"text": old}, cursor, context + ".output")
            parent = dict(parent)
            parent.setdefault("source_text", old)
        ref, cursor = locate(parent, cursor, context, child_end if children else None)
        if segments is not None and cursor != old_end:
            raise ValueError(context + " 与 output 覆盖不一致")
        ref["position"] = pos
        if "index" in parent:
            ref["index"] = parent["index"]
        if children:
            if cursor != child_end:
                raise ValueError(context + " 与子段覆盖不一致")
            ref["spans"] = children
        refs.append(ref)
        parents.append(parent)
    if stamps and cursor != len(visible):
        raise ValueError("旧标注未覆盖完整原文")
    exact(parents, refs, 0, len(chars))
    for parent, ref in zip(parents, refs):
        if "spans" in ref:
            children = ref["spans"]
            # Exact whitespace in the parent may differ from the compact child
            # projection. Clamp a leading/trailing blank child to the parent.
            for child in children:
                for key in ("start", "end"):
                    child[key] = min(ref["end"], max(ref["start"], child[key]))
            children[0]["start"], children[-1]["end"] = ref["start"], ref["end"]
            exact(parent["spans"], children, ref["start"], ref["end"])
    return refs


def build(row):
    """Return a model-safe request and a separate private provenance map."""
    if "_abc_error" in row:
        raise ValueError(str(row["_abc_error"]))
    audio = partition.mapping.audio(row)
    if not audio or not audio.strip():
        raise ValueError("无法确定唯一音频")
    runs = _reference(row)
    if not runs:
        raise ValueError("原文为空")
    blocks, inputs, cursor = [], [], 0
    for lang, speaker, text in runs:
        if not text.strip() or "<|" in text:
            raise ValueError("原文块为空或含模型控制符")
        previous = blocks[-1] if blocks else {}
        changes = [key for key, value in (("language", lang), ("speaker", speaker))
                   if previous and previous[key] != value]
        blocks.append(dict(language=lang, speaker=speaker, change=changes,
                           start=cursor, end=cursor + len(text)))
        inputs.append(dict(language=lang, text=text))
        cursor += len(text)
    terms = [term for term in screen.terms_for(row) if any(term in b["text"] for b in inputs)]
    provenance = dict(audio=audio, text="".join(b["text"] for b in inputs),
                      blocks=blocks, source_units=_source_map(row, runs))
    marker = partition.mapping.MARKER
    if marker in row:
        provenance[marker] = row[marker]
    return dict(blocks=inputs, terms=terms), provenance


# Never use normalized offsets to slice original text. CJK, Hangul and Thai
# allow word boundaries without spaces. Protect alphabetic words in mixed text.
WORD = re.compile(r"[a-zA-ZÀ-ÖØ-öø-ÿĀ-ɏΑ-ωЀ-ԯء-يٮ-ۓ0-9٠-٩]+"
                  r"(?:['’ʼ‐‑-][a-zA-ZÀ-ÖØ-öø-ÿĀ-ɏΑ-ωЀ-ԯء-يٮ-ۓ0-9٠-٩]+)*")
NUMBER = re.compile(r"\d+(?:[.,:٫٬]\d+)*(?:[%％٪]|毫克|千克|克|公斤|毫升|公里|小时(?:\d+分)?|"
                    r"分钟|分|天|次|摄氏度|美元|年|月|日|号)?")
MONTH = re.compile(r"\b(Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.(?=\s+\d)", re.I)
EXTENSION = re.compile(r"(?<!\w)\.(?:so|net|dll|exe|jsonl?|pdf|wav|mp3|py|txt|csv|zip)\b", re.I)
CLOSE = "。，、？！：；….,!?:;،؛؟。)]}》」』】）”»"
OPEN = "([{（《「『【“«¿¡"
MAX_LENGTH = {"zh": 12, "ja": 15, "ko": 14, "th": 44, "words": 8}


def _protected(text, terms):
    spans = [m.span() for pattern in (WORD, NUMBER, screen.ATOMIC, screen.INITIALS, EXTENSION)
             for m in pattern.finditer(text)]
    spans.extend(screen.literals(text, terms))
    if any(unicodedata.category(c).startswith("M") for c in text):
        base = [i for i, c in enumerate(text) if not unicodedata.category(c).startswith("M")]
        spans.extend((base[m.start()], base[m.end()-1]+1)
                     for m in WORD.finditer("".join(text[i] for i in base)))
    forbidden = {i for a, b in spans for i in range(a + 1, b)}
    # An explicit model name followed immediately by a Chinese quantity can
    # look like one longer model code. Only relax this cut for a supplied hint.
    for term in terms:
        if term[-1:].isascii() and term[-1:].isdigit() and re.search("[a-zA-Z]", term):
            for match in re.finditer(re.escape(term) + r"(?=\d+(?:次|台|个|部|款|件|套|辆))", text):
                boundary = match.end()
                if not any(a < boundary < b for a, b in screen.literals(text, terms)):
                    forbidden.discard(boundary)
    return forbidden


def _check(block, terms, ends, number):
    text = block["text"]
    if not isinstance(ends, list) or not ends or ends[-1] != len(text):
        raise ValueError(f"第{number}块末尾缺字")
    forbidden = _protected(text, terms)
    start, fragments = 0, 0
    for end in ends:
        if type(end) is not int or not start < end <= len(text):
            raise ValueError(f"第{number}块切点非法")
        original = text[start:end]
        piece = original.strip()
        hint = f"第{number}块第{start + 1}字符附近"
        if not piece or not any(c.isalnum() for c in piece):
            raise ValueError(hint + "存在空片或孤立标点")
        if start and ((piece[0] in CLOSE and not EXTENSION.match(piece))
                      or unicodedata.category(piece[0]).startswith("M")
                      or piece[0] in "\u200dะาำๅ" or text[start - 1] in "\u200dเแโใไ"):
            raise ValueError(hint + "标点、附标或元音归属错误")
        if end < len(text) and (end in forbidden or original[-1].isspace() or piece[-1] in OPEN):
            raise ValueError(hint + "切断单词、数字、术语或开引号")
        check = MONTH.sub(r"\1", EXTENSION.sub("X", piece))
        feat = screen.features(dict(language=block["language"], text=check), terms)
        if feat["length"] > MAX_LENGTH[feat["metric"]] or "multi_sentence" in feat["reasons"]:
            raise ValueError(hint + "短语过长或跨句，请细分")
        if "orphan_word" in feat["reasons"] and len(ends) > 1 and not feat["ended"]:
            raise ValueError(hint + "有孤立虚词，请与相邻词成组")
        fragments = fragments + 1 if feat["short"] and not feat["ended"] and feat["length"] <= 1 else 0
        if fragments >= 4:
            raise ValueError(hint + "连续单字或单词过碎，请合成意群")
        start = end


def validate(job, raw):
    """Only accept boundaries in the original. Tolerate lost whitespace at a cut."""
    try:
        groups = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("必须只输出合法 JSON 二维数组") from exc
    if not isinstance(groups, list) or len(groups) != len(job["blocks"]):
        raise ValueError(f"应有 {len(job['blocks'])} 个独立的块，不可跨块或漏块")
    cuts = []
    for n, (block, pieces) in enumerate(zip(job["blocks"], groups), 1):
        text = block["text"]
        if not isinstance(pieces, list) or not pieces:
            raise ValueError(f"第{n}块需要非空短语数组")
        cursor, ends = 0, []
        for piece in pieces:
            if not isinstance(piece, str) or not piece.strip():
                raise ValueError(f"第{n}块含空片或非字符串")
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            phrase = piece.strip()
            if not text.startswith(phrase, cursor):
                raise ValueError(f"第{n}块第{cursor + 1}字符起与原文不一致，禁止增删或改写")
            cursor += len(phrase)
            ends.append(cursor)
        if text[cursor:].strip():
            raise ValueError(f"第{n}块第{cursor + 1}字符起有遗漏")
        ends[-1] = len(text)
        _check(block, job.get("terms", []), ends, n)
        cuts.append(ends)
    return cuts


def project(job, mapping, cuts):
    """Rebuild solely from source slices, never from an LLM-generated transcript."""
    if not isinstance(cuts, list) or len(cuts) != len(job["blocks"]):
        raise ValueError("切分与原文块数不一致")
    segments = []
    for i, (block, bounds, ends) in enumerate(zip(job["blocks"], mapping["blocks"], cuts)):
        _check(block, job["terms"], ends, i + 1)
        start = bounds["start"]
        for end in ends:
            right = bounds["start"] + end
            segments.append(dict(block=i, start=start, end=right, text=mapping["text"][start:right],
                                 language=bounds["language"], speaker=bounds["speaker"]))
            start = right
    if "".join(s["text"] for s in segments) != mapping["text"]:
        raise ValueError("片段未还原完整原文")
    return dict(mapping, segments=segments)
