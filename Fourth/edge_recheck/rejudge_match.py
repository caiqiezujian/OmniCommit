"""Comparison-only ITN and anchored matching of one saved recognition window."""

from __future__ import annotations

import re
import unicodedata as ud
from difflib import SequenceMatcher
from itertools import takewhile

from zero_asr.compare import _NAMES

from . import itn, itn_east, itn_west
from .match import _mismatch, _numbers, _strong

_EAST = {"zh", "yue", "ja", "ko"}
_CODES = {name: code for code, name in _NAMES.items()}
_TRANS = str.maketrans("−٫٬٪⁄", "-.,%/")
_MAX_CHARS = 4096
_MAX_TOKENS = 256
# Permit only small, internal function-word edits. Do not ignore negations,
# quantities, identifiers, currency, or arbitrary character substitutions.
_WEAK = {
    "zh": "的 地 得 了 啊 呀 呢 是 吗 嘛 嗯 呃",
    "yue": "嘅 啊 呀 啦",
    "en": "a an the um uh",
    "ko": "은 는 이 가 을 를 의 요",
    "ja": "の を は が ね よ",
    "fr": "le la les des euh",
    "de": "der die das äh",
    "es": "el la los las eh",
    "pt": "o a os as",
    "it": "il lo la gli le",
    "ru": "ну э",
    "ar": "آه",
}
_WEAK = {k: frozenset(v.split()) for k, v in _WEAK.items()}
# Signs, currencies and percentages are usually fused to a numeric token.
# The remaining symbols must survive tokenization and must not be cut away.
_SYMBOLS = frozenset("+-:/%‰$¥£€₩乘至根号")
_EXTRA = frozenset("°℃℉±∓÷=≠≈≤≥<>^∑∞⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉")
_NEGATION = frozenset("不没沒无無非別别未莫勿否")
_UNIT = frozenset(
    [
        "kg",
        "km",
        "g",
        "cm",
        "mm",
        "ml",
        "hz",
        "gb",
        "mb",
        "tb",
        "m",
        "kmh",
        "mph",
        "am",
        "pm",
        "st",
        "nd",
        "rd",
        "th",
        "usd",
        "eur",
        "gbp",
        "jpy",
        "krw",
        "meter",
        "meters",
        "miles",
        "hours",
        "minutes",
        "seconds",
        "dollars",
        "percent",
        "kilogram",
        "kilograms",
    ]
)
_CJK_UNIT = frozenset(
    "年月日号时分秒点天元块美圆斤米克升度倍折位瓶个次万亿千百第年月日時円년월일시분초만원억개번명살"
)


def code(lang):
    lang = re.split(r"[-_]", (lang or "").lower())[0]
    return _CODES.get(lang, lang)


def _extra_symbol(ch):
    # NFKC turns 5² into 52. Generic punctuation handling also drops ± and ₽.
    return ch in _EXTRA or (
        len(ch) == 1 and ud.category(ch) == "Sc" and ud.normalize("NFKC", ch) not in _SYMBOLS
    )


def tokens(text, lang):
    """Keep block spaces as annotated. Never use the result as training text."""
    lang = code(lang)
    result = []
    start = 0
    for i, ch in enumerate(text):
        if _extra_symbol(ch):
            if start < i:
                result.extend(_phrase(text[start:i], lang))
            result.append(ch)
            start = i + 1
    if start < len(text):
        result.extend(_phrase(text[start:], lang))
    return result


def _phrase(text, lang):
    s = ud.normalize("NFKC", text).translate(_TRANS)
    # Preserve spaced model prefixes (BMW 320) as letters just like BMW320.
    s = re.sub(
        r"(?<![A-Za-z])[A-Z]{2,5}(?=\s+\d)",
        lambda m: m[0] if m[0].lower() in _UNIT else " ".join(m[0]),
        s,
    ).casefold()
    s = "".join(str(ud.decimal(ch)) if ch.isdecimal() else ch for ch in s)
    s = itn_east.prepare(s, lang) if lang in _EAST else itn_west.prepare(s, lang)
    # Preserve a binary range separator separately from a negative sign.
    # Leave calendar dates for the original year normalizer.
    s = re.sub(r"(?<![\d-])(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)", r"\1/\2/\3", s)
    s = re.sub(r"(?<=\d)\s*[-–—~]\s*(?=\d)", " 至 ", s)
    s = s.replace("×", " 乘 ").replace("√", " 根号 ")

    # Short alphabetic IDs adjacent to digits can be spelled letter by letter.
    # Keep ordinary words and measured units intact.
    def spell(m):
        word = m[0]
        return word if word in _UNIT else " ".join(word)

    s = re.sub(r"(?<![a-z])[a-z]{2,5}(?=\d)", spell, s)
    result = itn.normalize(s, lang)
    return itn_east.restore(result) if lang in _EAST else result


def _starts(a, b):
    return len(list(takewhile(lambda p: p[0] == p[1], zip(a, b))))


def _clip(a, b, head):
    """Only discard the inner unobserved annotation on a marked partial window."""
    if not head:
        a, b = a[::-1], b[::-1]
    return a[: len(b)] == b and len(a) > len(b) and _strong(b)


def _benign(a, b, lang):
    """Check a very small edit with both neighbours present and trusted."""
    weak = _WEAK.get(lang, ())
    changes = 0
    for op, i, j, p, q in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if not i or not p or j == len(a) or q == len(b):
            return False
        changes += max(j - i, q - p)
        if changes > 2 or op == "replace":
            return False
        delta = a[i:j] or b[p:q]
        if any(token not in weak for token in delta):
            return False
        if lang in {"zh", "yue"} and (a[i - 1] in _NEGATION or a[j] in _NEGATION):
            return False
        # A suffix, measurement or a model letter is not a filler.
        if any(any(c.isdecimal() for c in t) for t in (a[i - 1], a[j])):
            return False
    return changes > 0


def _score(a, b, lang, head, partial):
    """Orient the actual endpoint first. Interior tolerance never shifts that endpoint."""
    x, y = (a, b) if head else (a[::-1], b[::-1])
    edge = _starts(x, y)
    matches = sum(m.size for m in SequenceMatcher(None, x, y, autojunk=False).get_matching_blocks())
    similarity = 2 * matches / (len(x) + len(y))
    data = {"matched_edge": edge, "similarity": round(similarity, 4)}

    def result(state, reason, **more):
        return dict(data, state=state, reason=reason, **more)

    if a == b:
        if len("".join(a)) < 2:
            return result("review", "short")
        return result("exact", "same_text")
    if partial and _clip(a, b, head):
        return result("partial", "covered_edge")
    if _numbers(a) != _numbers(b):
        return result("review", "numeric")
    if not _strong(x[:edge]):
        # A clean deletion requires an intact, unique remainder. Never infer
        # a cut from low similarity, a replacement or just a number.
        size = len(x) - len(y)
        if 0 < size <= 10 and size <= len(y) and x[size:] == y and _strong(y):
            lost = x[:size]
            if any(t in _SYMBOLS or _extra_symbol(t) or t in _UNIT or t in _CJK_UNIT for t in lost):
                return result("review", "protected")
            if edge or any(x[k : k + size] == lost for k in range(1, min(size, len(y)) + 1)):
                return result("review", "repeated")
            if _numbers(y[:1]) and any(t.isascii() and len(t) == 1 for t in lost):
                return result("review", "protected")
            return result(
                "missing",
                "edge_missing",
                missing=lost if head else lost[::-1],
                anchor=y[:3] if head else y[:3][::-1],
            )
        return result("review", "unstable_edge")
    if similarity >= 0.90 and not partial and _benign(a, b, lang):
        return result("fuzzy", "interior")
    return result("review", "context")


def compare(window, *, head=False):
    """Return evidence for this window alone, not a decision on the full audio."""

    def fail(reason):
        return {"state": "review", "reason": reason}

    lang = code(window.get("lang"))
    if window.get("error") or window.get("category") == "error":
        return fail("failed")
    if lang not in _NAMES or window.get("language_mismatch") or _mismatch(lang, window.get("language")):
        return fail("language")
    if window.get("side") not in (None, "head" if head else "tail"):
        return fail("failed")
    blocks = window.get("blocks", [window.get("ref")])
    text = window.get("text")
    if (
        not isinstance(blocks, list)
        or not blocks
        or not all(isinstance(b, str) and b.strip() for b in blocks)
    ):
        return fail("empty")
    if not isinstance(text, str) or not text.strip():
        return fail("empty")
    if sum(map(len, blocks)) > _MAX_CHARS or len(text) > _MAX_CHARS:
        return fail("too_long")
    if "start_ms" in window and "end_ms" in window and window["end_ms"] - window["start_ms"] < 400:
        return fail("short")
    ref = "".join(blocks)
    a, b = tokens(ref, lang), tokens(text, lang)
    if not a or not b:
        return fail("empty")
    if max(len(a), len(b)) > _MAX_TOKENS:
        return fail("too_long")
    before = _numbers([t for block in blocks for t in itn.normalize(block, lang)])
    raw_asr = _numbers(itn.normalize(text, lang))
    assessment = _score(a, b, lang, head, window.get("partial_ref", False))
    left, right = _numbers(a), _numbers(b)
    assessment.update(
        ref_numbers=left,
        asr_numbers=right,
        itn_resolved=before != raw_asr and left == right and not window.get("partial_ref"),
    )
    return assessment
