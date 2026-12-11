"""Find repeated lexical units at the end of an in-progress ASR completion."""
import re
import unicodedata

from .protocol import DIRECT, EOS, SPK_CHANGE, WAIT

DEFAULT_REPEAT_EARLY_STOP_COUNT = 10

# Bound work for callers that configure a large token budget. Phrases of up to
# 64 written words (or Han/kana characters) include ordinary meeting sentences.
_MAX_CHARS = 4096
_MAX_UNITS = 64
_TERMINATORS = (WAIT, EOS, "<|im_end|>", "<|endoftext|>")
_END_MARKERS = re.compile(r"(?:(?:" + "|".join(map(re.escape, _TERMINATORS)) + r")\s*)+$")
_WORD_JOINS = "'’‐‑-"
_JOIN_KEY = str.maketrans({"’": "'", "‐": "-", "‑": "-"})


def _unspaced(char):
    # Han and kana can form an unspaced phrase. Thai normally has no word
    # separators either; keep combining marks attached to their base below.
    n = ord(char)
    return (0x3040 <= n <= 0x30FF or 0x3400 <= n <= 0x9FFF or 0xF900 <= n <= 0xFAFF
            or 0x20000 <= n <= 0x323AF or 0x0E01 <= n <= 0x0E4E)


def _units(text):
    keys, starts, ends = [], [], []
    i = 0
    while i < len(text):
        start = i
        char = text[i]
        i += 1
        if not char.isalnum():
            continue
        if _unspaced(char):
            while i < len(text) and unicodedata.category(text[i]).startswith("M"):
                i += 1
        else:
            # Match complete words in scripts that use word separators.
            while i < len(text):
                char = text[i]
                if char in _WORD_JOINS and i + 1 < len(text) and text[i + 1].isalpha() and not _unspaced(text[i + 1]):
                    i += 1
                elif _unspaced(char) or not (char.isalnum() or unicodedata.category(char).startswith("M")):
                    break
                else:
                    i += 1
        keys.append(unicodedata.normalize("NFKC", text[start:i]).casefold().translate(_JOIN_KEY))
        starts.append(start)
        ends.append(i)
    return keys, starts, ends


def repeated_tail(text, threshold, *, final=False):
    """Return (verbatim unit, consecutive copies) or None; only inspect the last speaker."""
    if not text or threshold < 2:
        return None
    clipped = len(text) > _MAX_CHARS
    text = text[-_MAX_CHARS:]
    if DIRECT in text or SPK_CHANGE in text:
        text = text.rsplit(DIRECT, 1)[-1].rsplit(SPK_CHANGE, 1)[-1]
        clipped = False
    ending = _END_MARKERS.search(text)
    if ending:
        text = text[:ending.start()]
        final = True
    # A partial special token or a new protocol section is not speech.
    if "<" in text or ">" in text:
        return None
    keys, starts, ends = _units(text)
    if clipped and starts and starts[0] == 0:
        # The left edge may cut a word. Never count the fragment as evidence.
        keys, starts, ends = keys[1:], starts[1:], ends[1:]
    if len(keys) < threshold:
        return None
    if not final:
        # A streamed Latin word can still change: "go go go" -> "go go goal".
        # Wait for the word boundary (or for the generator's final output).
        if ends[-1] == len(text) and not _unspaced(text[starts[-1]]):
            return None
        if ends[-1] + 1 == len(text) and text[-1] in _WORD_JOINS:
            return None
    for width in range(1, min(len(keys) // threshold, _MAX_UNITS) + 1):
        unit = keys[-width:]
        if keys[-width * threshold:] != unit * threshold:
            continue
        literal = text[starts[-width]:ends[-1]]
        if not any(char.isalpha() for char in literal):
            continue
        count = threshold
        while (count + 1) * width <= len(keys) and keys[-(count + 1) * width:-count * width] == unit:
            count += 1
        return literal, count
    return None
