"""Select phrases to resegment before acoustic realignment. No audio or timing features."""
from __future__ import annotations

from bisect import bisect_right
from itertools import groupby
import json
import re
import unicodedata

from fourth_asr.semantic_preparation import STANDALONE, TRAILING
from bc_realign.records import normalized_language as language_code


# Strictly greater than the maximum. These are screening limits, not forced cut points.
LIMITS = {"zh": 8, "ja": 10, "ko": 9, "th": 30, "words": 5}
HAN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u30fc]")
HANGUL = re.compile(r"[\uac00-\ud7a3]")
THAI = re.compile(r"[\u0e01-\u0e2e\u0e30\u0e32\u0e40-\u0e45]")
CYRILLIC = re.compile(r"[\u0400-\u052f]")
ARABIC = re.compile(r"[\u0620-\u064a\u066e-\u06d3]")
# Remove combining marks for measurement only (e.g. Arabic vowels). Keep apostrophes
# and hyphens inside words. Never use normalized string offsets to edit the source.
WORD = re.compile(r"[^\W_]+(?:['’ʼ‐‑-][^\W_]+)*")
HARD = re.compile(r"[。!?;؛؟۔।॥]+|(?<!\.)\.(?!\.)")
SOFT = re.compile(r"[,、،:]+")
ENDS = frozenset(".。!?;؛؟۔।॥")
ABBREVIATION = re.compile(
    r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|etc|vs|no|fig|st|mme|mlle|sra)|\b[a-z](?:\.[a-z])*)\.$", re.I)
INDEPENDENT = STANDALONE | {"没问题", "知道了", "明白", "谢谢", "好吧", "行", "对的", "是的", "再见",
                             "明白了", "谢谢你", "可以了", "okay", "thanks", "sure", "hello", "hi", "bye"}
LINKS = {
    "zh": frozenset("的了着把被将和与及在从给靠加到"),
    "en": frozenset("a an the of and to for with or".split()),
    "ja": frozenset("はがをにとのへで"),
    "ko": frozenset("은는이가을를"),
}
# Product codes, decimals, grouped numbers and units can span old labels. Look for
# them in the exact joined text, strictly inside one language and speaker.
ATOMIC = re.compile(
    r"(?<![a-z0-9])(?:[0-9]+(?:[.,:٫٬][0-9]+)*\s*"
    r"(?:kg|mg|km|cm|mm|m|ghz|mhz|hz|gb|mb|tb|kw|ma|ms|kbps|mbps|°c|%|％|٪|"
    r"公斤|千克|公里|千米|厘米|毫米|分钟|小时|摄氏度|毫秒|千瓦|兆赫|平方米|米|秒|元)(?![a-z])"
    r"|[0-9]+(?:[.,:٫٬][0-9]+)+"
    r"|(?:[a-z]\.){2,}"
    r"|(?=[a-z0-9._+#-]*\d)[a-z0-9]+(?:[._+#-][a-z0-9]+)+"
    r"|[a-z]+(?:[_+#-][a-z]+)+"
    r"|[a-z]+[0-9][a-z0-9]*|[0-9]+[a-z][a-z0-9]*)", re.I | re.ASCII)
MODEL = re.compile(r"\b[A-Z][A-Za-z]{1,20} +(?:[A-Z]{1,4}\d+[A-Za-z]*|\d+ +(?:Pro|Max|Ultra|Plus))\b",
                   re.ASCII)
INITIALS = re.compile(r"\b(?:[a-z]\.){2,}", re.I | re.ASCII)
HINT = re.compile(r"Entity Reference:\s*(?:\*\*)?\s*(\[.*?\])", re.I)
DIGIT_SEP = re.compile(r"(?<=\d)[.,:٫٬](?=\d)")


def terms_for(row):
    """Only use literal terms present in the source. Never add reference text."""
    values = [row.get(k) for k in ("术语", "term", "terms", "entities")]
    for msg in row.get("messages", []):
        if isinstance(msg, dict) and msg.get("role") == "user":
            match = HINT.search(str(msg.get("content", "")))
            if match:
                try:
                    values.append(json.loads(match[1]))
                except ValueError:
                    pass
    terms = set()
    for value in values:
        for term in value if isinstance(value, list) else (value,):
            if isinstance(term, str) and term.strip():
                terms.add(term.strip())
    return sorted(terms, key=lambda s: (-len(s), s))


def language(label, text):
    explicit = language_code(label)
    if explicit:
        return explicit
    for pattern, code in ((KANA, "ja"), (HANGUL, "ko"), (THAI, "th"), (HAN, "zh"),
                          (CYRILLIC, "ru"), (ARABIC, "ar")):
        if pattern.search(text):
            return code
    return "und"


def measure(text, code):
    if code == "zh":
        return len(HAN.findall(text))
    if code == "ja":
        return len(KANA.findall(text)) + len(HAN.findall(text))
    if code == "ko":
        return len(HANGUL.findall(text)) + len(HAN.findall(text))
    if code == "th":
        return len(THAI.findall(text))
    return len(WORD.findall(text))


def internal_stop(text):
    for mark in HARD.finditer(text):
        left, right = text[:mark.start()], text[mark.end():]
        if mark[0] == ".":
            if ABBREVIATION.search(text[:mark.end()]):
                continue
            if (left and right and left[-1].isascii() and left[-1].isalnum()
                    and right[0].isascii() and right[0].isalnum()):
                continue
        if any(c.isalnum() for c in left) and any(c.isalnum() for c in right):
            return True
    return False


def literals(text, terms):
    """Ignore short hint strings embedded in another Latin word or model name."""
    for term in terms:
        start = text.find(term)
        while start >= 0:
            end = start + len(term)
            before = text[start-1] if start else ""
            after = text[end:end+1]
            if not ((term[0].isascii() and before.isascii() and before.isalnum())
                    or (term[-1].isascii() and after.isascii() and after.isalnum())):
                yield start, end
            start = text.find(term, end)


def features(unit, terms):
    raw = unit["text"]
    if terms:
        pieces, cursor = [], 0
        for start, end in sorted(literals(raw, terms), key=lambda r: (r[0], -r[1])):
            if start >= cursor:
                pieces.extend((raw[cursor:start], " X "))
                cursor = end
        if cursor:
            raw = "".join(pieces) + raw[cursor:]
    text = unicodedata.normalize("NFKC", raw).strip()
    code = language(unit["language"], unicodedata.normalize("NFKC", unit["text"]))
    rule = code if code in LIMITS else "words"
    if rule == "words":
        text = "".join(c for c in text if unicodedata.category(c) != "Mn")
        text = INITIALS.sub("X", text)
    text = DIGIT_SEP.sub("", text)
    length = measure(text, code)
    reasons = set()
    if length > LIMITS[rule]:
        reasons.add("long_text")
    if internal_stop(text):
        reasons.add("multi_sentence")
    minimum = {"zh": 3, "ja": 3, "ko": 3, "th": 5}.get(code, 2)
    for mark in SOFT.finditer(text):
        if (measure(text[:mark.start()], code) >= minimum
                and measure(text[mark.end():], code) >= minimum):
            reasons.add("inner_pause")
            break
    tail = text.rstrip(TRAILING).rstrip()
    ended = bool(tail) and tail[-1] in ENDS
    body = tail.rstrip(".,、،:。!?;؛؟۔।॥").strip().casefold()
    if body in LINKS.get(code, ()) and body not in INDEPENDENT:
        reasons.add("orphan_word")
    short = (body not in INDEPENDENT and raw == unit["text"]
             and 0 < length <= {"zh": 3, "ja": 3, "ko": 2, "th": 0}.get(code, 1))
    return dict(metric=rule, length=length, short=short, ended=ended, reasons=reasons)


def broken_terms(group, terms):
    """Map exact character positions to the original, consecutive unit numbers."""
    if len(group) < 2:
        return
    text = "".join(u["text"] for u in group)
    cuts, offset = [], 0
    for unit in group[:-1]:
        offset += len(unit["text"])
        cuts.append(offset)
    ranges = [match.span() for pattern in (ATOMIC, MODEL) for match in pattern.finditer(text)]
    ranges.extend(literals(text, terms))
    for start, end in ranges:
        left = bisect_right(cuts, start)
        right = bisect_right(cuts, end - 1)
        if right > left:
            yield left, right


def boundary(unit):
    return unit["language"] or language("", unit["text"]), unit["speaker"]


def screen(units, row):
    """Return affected units and non-overlapping ranges for later context-aware splitting."""
    terms = terms_for(row)
    targets, groups = [], []
    # Even two variants of one language label cannot be merged across an explicit change.
    for _, items in groupby(units, key=boundary):
        group = list(items)
        info = [features(unit, terms) for unit in group]
        start = 0
        for i, f in enumerate(info):
            if not f["short"]:
                start = i + 1
            elif i - start + 1 >= 3:
                for member in info[i-2:i+1]:
                    member["reasons"].add("fragment_run")
            if f["ended"]:
                start = i + 1
        for first, last in broken_terms(group, terms):
            for f in info[first:last+1]:
                f["reasons"].add("broken_term")
        current = None
        for i, (unit, f) in enumerate(zip(group, info)):
            if not f["reasons"]:
                current = None
                continue
            if current is None:
                current = dict(first_unit=unit["unit"], language=unit["language"], speaker=unit["speaker"])
                groups.append(current)
            current["last_unit"] = unit["unit"]
            # Supply local read-only context, in particular for isolated 的 / 把 / the.
            # Only units with a reason are targets. Never pull in a different voice.
            if "orphan_word" in f["reasons"]:
                if i and not info[i-1]["ended"] and not info[i-1]["reasons"]:
                    current.setdefault("left_context", group[i-1]["unit"])
                if i+1 < len(group) and not f["ended"] and not info[i+1]["reasons"]:
                    current["right_context"] = group[i+1]["unit"]
            targets.append(dict(unit, reasons=sorted(f["reasons"]), group=len(groups),
                                metric=f["metric"], length=f["length"]))
            if f["ended"] and "broken_term" not in f["reasons"]:
                current = None
    return targets, groups
