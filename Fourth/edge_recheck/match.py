"""Conservative endpoint decisions on two blind transcriptions of one tail."""

from __future__ import annotations

import re

from zero_asr.compare import _NAMES

from .itn import normalize

REASONS = {
    "same_text": "复跑正文归一化后完全匹配",
    "stable_tail": "中间存在差异，末尾连续匹配",
    "asr_extra": "复跑末尾多出少量文字，未见标注多字",
    "last_only": "两次在同一位置缺字，仅影响末块",
    "multiple_blocks": "两次一致缺失，跨越多个语义块",
    "empty": "缺少有效标注块或转录正文",
    "too_long": "短窗文本异常长，无法可靠比较",
    "language": "转录语种与末段标注不符",
    "weak_anchor": "末尾缺少可靠的连续匹配",
    "poor_context": "末尾之前的正文差异过大",
    "unstable_previous": "拟保留的上一语义块末尾未对上",
    "numeric": "归一化后数字仍有差异",
    "repeated": "存在重复或多个同等可信的匹配位置",
    "replacement": "末尾双方都有未匹配文字，可能为替换",
    "extra_long": "转录多出较长尾段",
    "disagree": "首轮和复跑无法确认同一截断位置",
}


def _mismatch(lang, language):
    code = re.split("[-_]", lang.lower())[0]
    heard = set(re.findall("[a-z]+", (language or "").lower()))
    return code in _NAMES and bool(heard) and not {code, _NAMES[code]} & heard


def _align(a, b):
    """Local token alignment. Keep unmatched ends instead of averaging them away.

    Each cell stores score, number of matches and final exact run. An insertion,
    deletion or substitution costs one, a match earns two. The local start lets
    the short first pass begin inside a reference phrase.
    """
    blank = (0, 0, 0)
    prev = [blank] * (len(b) + 1)
    best = i = j = streak = matches = 0
    tied = False
    for r, token in enumerate(a, 1):
        row = [blank]
        for s, observed in enumerate(b, 1):
            score, count, run = prev[s - 1]
            if token == observed:
                cell = score + 2, count + 1, run + 1
                if cell[0] >= best:
                    tied = cell[0] == best
                    best, matches, streak = cell
                    i, j = r, s
            else:
                # A mismatch ends the uninterrupted run, including when it is a gap.
                score, count, _ = max(prev[s - 1], prev[s], row[-1])
                cell = (score - 1, count, 0) if score > 1 else blank
            row.append(cell)
        prev = row
    return i, j, streak, matches, tied


def _strong(anchor):
    text = "".join(anchor)
    return len(anchor) >= 2 and len(text) >= 3 and any(c.isalpha() for c in text)


def _numbers(tokens):
    return [t for t in tokens if any(c.isdecimal() for c in t)]


def _repeated(a, i):
    # A missing copy of "再来" in "再来，再来" cannot localize a cut.
    return any(a[i - k : i] == a[i : i + k] for k in range(1, min(i, len(a) - i) + 1))


def decide(blocks: list[str], lang: str, answer: str, first: dict, language: str = "") -> dict:
    """Return a proposed action only. The caller enforces time and overlap guards."""
    evidence = {}

    def result(reason, action="review"):
        return dict(action=action, reason=reason, **evidence)

    if not blocks or not answer:
        return result("empty")
    if len(answer) > 4096 or sum(map(len, blocks)) > 4096:
        return result("too_long")
    chunks = [normalize(t, lang) for t in blocks]
    ref = [token for chunk in chunks for token in chunk]
    heard = normalize(answer, lang)
    evidence.update(ref_tokens=len(ref), asr_tokens=len(heard))
    if not all(chunks) or not heard:
        return result("empty")
    if _mismatch(lang, language):
        return result("language")
    if len(heard) > 256 or len(ref) > 256:
        return result("too_long")
    if ref == heard and len("".join(ref)) >= 2:
        return result("same_text", "keep")
    i, j, run, matches, tied = _align(ref, heard)
    missing, extra = ref[i:], heard[j:]
    evidence.update(anchor_tokens=run, matched_tokens=matches, missing=missing, extra=extra)
    if _numbers(ref) != _numbers(heard):
        return result("numeric")
    if tied or _repeated(ref, i):
        return result("repeated")
    if missing and extra:
        return result("replacement")
    if not _strong(ref[i - run : i]):
        return result("weak_anchor")
    # Do not accept a common closing formula over an unrelated transcript.
    if matches < 0.70 * max(i, j) or len(missing) > matches:
        return result("poor_context")
    if not missing:
        if len(extra) > 2 or len("".join(extra)) > 12:
            return result("extra_long")
        return result("asr_extra" if extra else "stable_tail", "keep")

    # Check both observations independently. Never trust the first-pass
    # category alone or compare its raw, pre-ITN missing string to normalized text.
    if first.get("language_mismatch") or _mismatch(lang, first.get("language")):
        return result("language")
    a = normalize((first.get("ref") or "")[-4096:], lang)[-256:]
    b = normalize((first.get("text") or "")[-4096:], lang)[-256:]
    k, l, n, _, tied = _align(a, b)
    evidence["first_missing"] = a[k:]
    if tied or _repeated(a, k):
        return result("repeated")
    if a[k:] != missing or l != len(b) or not _strong(a[k - n : k]) or ref[i - 2 : i] != a[k - 2 : k]:
        return result("disagree")
    affected = 0
    end = len(ref)
    for chunk in reversed(chunks):
        if end <= i:
            break
        affected += 1
        end -= len(chunk)
    evidence["affected_blocks"] = affected
    if affected > 1:
        return result("multiple_blocks", "drop")
    # A good match inside the final block can hide a bad ending in the
    # preceding one. Do not turn that ending into a new supervised endpoint.
    if end and i - run > max(0, end - 2):
        p, q, n, count, tied = _align(ref[:end], heard[:j])
        if tied or p != end or n < min(2, end) or count < 0.70 * max(end, q) or abs((j - q) - (i - end)) > 2:
            return result("unstable_previous")
    return result("last_only", "trim_tail")
