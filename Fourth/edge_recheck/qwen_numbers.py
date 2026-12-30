"""Independent vetoes for short, verbatim number pairs marked equivalent by Qwen.

False means no contradiction found. It cannot validate an arbitrary transcript
or an audio boundary. The caller also checks the words outside each pair.
"""

from __future__ import annotations

import re
import unicodedata as ud

from . import itn_east
from .itn import _NUMBERS
from .rejudge_match import code, tokens

_MEASURES = {
    "kg": "kilogram kilograms kilos 公斤 千克",
    "g": "gram grams 克",
    "mg": "milligram milligrams 毫克",
    "km": "kilometer kilometers kilometre kilometres 公里 千米",
    "m": "meter meters metre metres 米",
    "cm": "centimeter centimeters centimetre centimetres 厘米",
    "mm": "millimeter millimeters millimetre millimetres 毫米",
    "l": "liter liters litre litres 升",
    "ml": "milliliter milliliters millilitre millilitres 毫升",
    "hz": "hertz 赫兹",
    "gb": "gigabyte gigabytes",
    "mb": "megabyte megabytes",
    "h": "hour hours hr hrs 小时 小時",
    "min": "minute minutes mins 分钟 分鐘",
    "s": "second seconds sec secs 秒",
}
_UNITS = {w: unit for unit, words in _MEASURES.items() for w in words.split()}
_CHINESE_UNITS = re.compile(
    "|".join(sorted((w for w in _UNITS if not w.isascii()), key=len, reverse=True))
)
_KO_NATIVE = re.compile(
    r"("
    + "|".join(sorted(itn_east._NATIVE, key=len, reverse=True))
    + r")\s*(?=배|번|명|시간|개)"
)
_KO_NUMBER = re.compile(
    r"^([영공일이삼사오육칠팔구십백천만억]+)(?=\s*(?:$|배|개|명|시간|달러|분$|원))"
)
_JAPANESE = dict(
    zip(
        ["ひと", "ふた", "みっ", "よっ", "いつ", "むっ", "なな", "やっ", "ここの"],
        "123456789",
    )
)
_PROTECTED = re.compile(
    r"[+%‰$€£¥₩:/±×÷百千万亿-]|usd|cny|jpy|eur|gbp|krw|(?<![a-z])(?:am|pm|hundred|thousand|million|billion|trillion)\b"
)


def _prepare(s, lang):
    s = re.sub(r"(?<=%)\s*[-–—~]\s*(?=\d)", " 至 ", s)
    if lang in ("zh", "yue"):
        if s == "幺":
            return "1"
        # Protect 千克 and 千米 from being interpreted as a numeric multiplier.
        s = _CHINESE_UNITS.sub(lambda m: " " + _UNITS[m[0]] + " ", s)
        s = s.replace("到", "至").replace("一个", "1个")
        s = re.sub(r"^([百千]?[万亿]|[百千])(?=$|元)", r"一\1", s)
    elif lang == "ko":
        s = _KO_NATIVE.sub(lambda m: str(itn_east._NATIVE[m[1]]), s)
        s = _KO_NUMBER.sub(lambda m: itn_east._value(m[1]) or m[1], s)
        s = s.replace("달러", " usd ")
    elif lang == "ja":
        s = re.sub(r"^(.+?)つ$", lambda m: _JAPANESE.get(m[1], m[1]) + "つ", s)
    elif lang in ("it", "de"):
        # The bare stem and the scale must both be present. Do not infer a
        # multiplier from an incomplete word at the edge of the recording.
        scale = "mila" if lang == "it" else "tausend"
        match = re.match(rf"^([a-z]+){scale}\b", s)
        if match:
            stem = match[1]
            value = 1 if lang == "de" and stem == "ein" else _NUMBERS[lang].get(stem)
            if value and value > (1 if lang == "it" else 0):
                s = str(value * 1000) + s[match.end() :]
    elif lang == "es":
        s = re.sub(r"\b(?:un|una)\b", "uno", s)
    elif lang == "pt":
        s = re.sub(r"\bduas\b", "dois", re.sub(r"\buma\b", "um", s))
    elif lang == "en":
        s = re.sub(r"\bto\b", " 至 ", s)
        # Only an explicit currency disambiguates K/M from a model or a unit.
        s = re.sub(
            r"([$€£])(\d{1,9})([km])\b",
            lambda m: m[1] + m[2] + ("000" if m[3] == "k" else "000000"),
            s,
        )
        # The general tokenizer reads "second" as ordinal even after a quantity.
        s = re.sub(r"(?<=\d)\s*second\b", " seconds", s)
    return s


def _form(s, lang, clock):
    parts = tokens(_prepare(s, lang), lang)
    if lang == "ko" and len(parts) >= 2 and parts[-1] == "원" and parts[-2].isdecimal():
        parts[-2:] = [parts[-2] + "krw"]
    if lang == "en":
        # e.g. twenty-five hundred dollars. Multiplying is only safe for
        # complete tens+ones, never a general rule for serial numbers.
        if (
            len(parts) >= 2
            and re.fullmatch("[1-9][0-9]", parts[0])
            and parts[1] == "hundred"
        ):
            parts = tokens(parts[0] + "00 " + " ".join(parts[2:]), lang)
        # Keep digit-by-digit readings distinct from enumerations and ranges.
        if not re.search(r"[\d,;]", s):
            parts = ["0" if w == "oh" else w for w in parts]
            if clock and len(parts) in (2, 3) and all(w.isdecimal() for w in parts):
                minutes = "".join(parts[1:])
                if len(minutes) == 2 and int(minutes) < 60:
                    parts = [parts[0], ":", minutes]
            if not clock:
                parts = re.sub(
                    r"(?<!\S)(\d) (?=\d(?!\S))", r"\1", " ".join(parts)
                ).split()
    if clock and len(parts) >= 3 and parts[1] == ":" and parts[0].isdecimal():
        parts[0] = str(int(parts[0]))
    # Merge runs of spelled letters, preserving their position relative to
    # each value. Never collapse adjacent numbers, a fraction, or a range.
    out = []
    for w in parts:
        w = _UNITS.get(w, w)
        if out and out[-1].isalpha() and w.isalpha():
            out[-1] += w
        else:
            out.append(w)
    return out


def has_quantity(piece: str, lang: str) -> bool:
    """An unknown string without a contradiction is not positive evidence."""
    s = ud.normalize("NFKC", piece).strip().casefold()
    return any(c.isdecimal() for c in "".join(_form(s, lang, ":" in s)))


def conflict(ref: str, asr: str, lang: str) -> bool:
    """Veto unequal parsed quantities/IDs and unmistakable symbol conflicts."""
    lang = code(lang)
    ref, asr = (ud.normalize("NFKC", s).strip().casefold() for s in (ref, asr))
    if not ref or not asr:
        return True
    clock = ":" in ref + asr
    left, right = (_form(s, lang, clock) for s in (ref, asr))
    if left == right:
        return False
    if all(any(ch.isdecimal() for ch in "".join(parts)) for parts in (left, right)):
        return True

    # Unparsed spoken forms occur outside the old ITN dictionaries. An
    # unknown reading alone is not proof of an unequal value. Still veto
    # dropped explicit signs, currencies, etc., and shortened identifiers.
    def markers(parts):
        return _PROTECTED.findall(" ".join(parts))

    return markers(left) != markers(right) or bool(
        re.search(r"(?<!\d)0\d", ref + " " + asr)
    )
