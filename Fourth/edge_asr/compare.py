"""Compare the annotated OUTER edge of a short audio window to a blind ASR result."""
from __future__ import annotations

from itertools import accumulate
import re

from zero_asr.compare import _NAMES, _tokens


def _window(text, tail):
    # Bound work even for malformed timestamps covering a whole conversation.
    text = text or ""
    words = _tokens(text[-512:] if tail else text[:512])
    flat = "".join(words)
    if tail:
        words.reverse()
        flat = flat[::-1]
    boundaries = {end: i for i, end in enumerate(accumulate(map(len, words), initial=0))}
    return flat, boundaries, words


def _anchor(a, b, ends_a, ends_b):
    """Search near the outer edge. Word boundaries must agree at both ends
    of the matching text, but spacing within it can differ."""
    best = (0, 0, 0)
    for i, n in ends_a.items():
        if n > 4 or i > 24 or i == len(a):
            break
        for j, m in ends_b.items():
            if m > 4 or j > 24 or j == len(b):
                break
            if a[i] != b[j]:
                continue
            k = 1
            while i+k < len(a) and j+k < len(b) and a[i+k] == b[j+k]:
                k += 1
            while k and (i+k not in ends_a or j+k not in ends_b):
                k -= 1
            if not i and not j and k >= 3:
                return i, j, k
            x, y, length = best
            if k > length or (k == length and i+j < x+y):
                best = i, j, k
    return best


def _display(words, tail):
    # A Thai character may carry several combining marks.
    sep = "" if all(not w.isascii() and sum(c.isalnum() for c in w) == 1 for w in words) else " "
    return sep.join(reversed(words) if tail else words)


def compare(side: str, ref: str, text: str, lang: str, language: str, duration_ms: float):
    """Missing means present in the reference but absent in the ASR transcript.
    The inner end can be cut mid-phrase and has no length penalty.
    """
    if side not in ("head", "tail"):
        raise ValueError("需要 head 或 tail")
    tail = side == "tail"
    a, ends_a, words_a = _window(ref, tail)
    b, ends_b, words_b = _window(text, tail)
    i, j, k = _anchor(a, b, ends_a, ends_b)
    missing = _display(words_a[:ends_a[i]], tail)
    extra = _display(words_b[:ends_b[j]], tail)
    code = re.split("[-_]", (lang or "").lower())[0]
    heard = set(re.findall("[a-z]+", (language or "").lower()))
    mismatch = code in _NAMES and bool(heard) and not {code, _NAMES[code]} & heard

    def result(category, reason):
        return dict(category=category, missing=missing, extra=extra, reason=reason,
                    anchor_chars=k, language_mismatch=mismatch)

    if not a or not b:
        return result("uncertain", "标注缺少有效文字" if not a else "未识别到有效文字")
    if duration_ms < 400 or min(len(a), len(b)) < 2:
        return result("uncertain", "窗口过短或有效正文仅有一个字符")
    if mismatch:
        return result("uncertain", "识别语种与标注不一致")
    if i == j == 0 and (k >= 3 or k == len(a) == len(b)):
        return result("consistent", "边缘文字一致")
    if any(c.isdecimal() for c in missing + extra):
        return result("uncertain", "差异涉及数字，需核对读法或格式")
    if k < 3 or min(ends_a[i+k]-ends_a[i], ends_b[j+k]-ends_b[j]) < 2:
        return result("uncertain", "缺少足够连续的相同字词")
    if i and j:
        return result("review", "边缘字词不同，可能是识别替换")
    if j:
        return result("review", "识别结果在边缘多出字词")
    if i > k or a[:i] == a[i:2*i] or not any(c.isalpha() for c in a[i:i+k]):
        return result("review", "差异较长、内容重复或仅有数字可供比对")
    return result("suspect", "标注末尾疑似多字" if tail else "标注开头疑似多字")
