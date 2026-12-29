"""Comparison tokens only. Never use these tokens as a training transcript.

Keep a numeric value and its sign/unit in ONE token: a missing percent sign,
currency or digit must not look like a handful of matching edge characters.
Unknown expressions stay distinct instead of guessing a translation.
"""

from __future__ import annotations

import re
import unicodedata as ud

from zero_asr.compare import _tokens

_HAN_DIGITS = dict(zip("零〇一二两三四五六七八九", "001223456789"))
_HAN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000, "亿": 100000000}
_SIMPLIFY = str.maketrans("壹贰貳叁肆伍陆陸柒捌玖拾佰仟萬億兩點負", "一二二三四五六六七八九十百千万亿两点负")
_DIGITS = r"[零〇一二两三四五六七八九0-9]"
_HAN = re.compile(r"[零〇一二两三四五六七八九十百千万亿0-9]+(?:[点.]" + _DIGITS + r"+[万亿]?)?")
_YEAR = re.compile(r"(?<!\d)(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})(?:日|号)?(?!\d)")
_SPECIAL = re.compile(r"(\d{4}-\d\d-\d\d|\d+(?:[.,]\d+)*|[-+%‰$€£¥₩]|(?<=\d)[/:](?=\d))")
_LEXICAL = frozenset("下起些个個直定样樣切般共致")
_EN = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty"
)
_CARDINAL = {
    "en": _EN,
    "es": "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete dieciocho diecinueve veinte",
    "fr": "zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize",
    "de": "null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn zwanzig",
    "pt": "zero um dois três quatro cinco seis sete oito nove dez onze doze treze quatorze quinze dezesseis dezessete dezoito dezenove vinte",
    "it": "zero uno due tre quattro cinque sei sette otto nove dieci undici dodici tredici quattordici quindici sedici diciassette diciotto diciannove venti",
    "ru": "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать двадцать",
    "ar": "صفر واحد اثنان ثلاثة أربعة خمسة ستة سبعة ثمانية تسعة عشرة",
}
_TENS = {
    "en": "twenty thirty forty fifty sixty seventy eighty ninety",
    "es": "veinte treinta cuarenta cincuenta sesenta setenta ochenta noventa",
    "fr": "vingt trente quarante cinquante soixante",
    "de": "zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig",
    "pt": "vinte trinta quarenta cinquenta sessenta setenta oitenta noventa",
    "it": "venti trenta quaranta cinquanta sessanta settanta ottanta novanta",
    "ru": "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто",
}
_NUMBERS = {
    code: {
        **{w: n for n, w in enumerate(words.split())},
        **{w: 10 * n for n, w in enumerate(_TENS.get(code, "").casefold().split(), 2)},
    }
    for code, words in _CARDINAL.items()
}
_SCALES = {"thousand": 1000, "million": 10**6, "billion": 10**9}
_MONTHS = {
    m: i
    for i, m in enumerate(
        [
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ],
        1,
    )
}
_ORDINALS = {
    w: i
    for i, w in enumerate(
        [
            "first",
            "second",
            "third",
            "fourth",
            "fifth",
            "sixth",
            "seventh",
            "eighth",
            "ninth",
            "tenth",
            "eleventh",
            "twelfth",
            "thirteenth",
            "fourteenth",
            "fifteenth",
            "sixteenth",
            "seventeenth",
            "eighteenth",
            "nineteenth",
            "twentieth",
        ],
        1,
    )
}
_ORDINALS["thirtieth"] = 30
_SIGN = {"-": "-", "+": "+", "minus": "-", "negative": "-", "plus": "+", "负": "-", "正": "+"}
_CURRENCY = {"$": "usd", "£": "gbp", "€": "eur", "₩": "krw", "¥": "cny"}
_SUFFIX = {
    **_CURRENCY,
    "%": "%",
    "‰": "‰",
    "percent": "%",
    "prozent": "%",
    "dollar": "usd",
    "dollars": "usd",
    "usd": "usd",
    "元": "cny",
    "yuan": "cny",
    "euro": "eur",
    "euros": "eur",
    "eur": "eur",
    "pounds": "gbp",
    "円": "jpy",
}


def _han(match):
    original = match[0]
    if original.isascii():
        return original
    # Lexical 一 in common short expressions should not block a valid cut.
    if original == "一" and match.string[match.end() : match.end() + 1] in _LEXICAL:
        return original
    integer, _, frac = original.replace("点", ".").partition(".")
    digits = "".join(_HAN_DIGITS.get(c, c) for c in integer)
    if not digits.isdecimal():
        # Descending units within a group, and descending groups. In particular
        # don't silently interpret colloquial 三百五 as 305 or as 350.
        total = group = 0
        last_scale, last_unit, pending = 10**12, 10000, ""
        for ch in digits:
            if ch.isdecimal():
                pending += ch
                if len(pending) > 12:
                    return original
                continue
            unit = _HAN_UNITS[ch]
            if unit < 10000:
                if unit >= last_unit or not pending and (unit != 10 or group):
                    return original
                group += int(pending or "1") * unit
                last_unit = unit
            else:
                amount = group + int(pending or "0")
                if not 0 < amount < 10000 or unit >= last_scale:
                    return original
                total += amount * unit
                last_scale, group, last_unit = unit, 0, 10000
            pending = ""
        if pending and not pending.startswith("0") and last_unit > 10 ** len(pending):
            return original
        digits = str(total + group + int(pending or "0"))
    if frac:
        shift = {"万": 4, "亿": 8}.get(frac[-1], 0)
        if shift:
            frac = frac[:-1]
        frac = "".join(_HAN_DIGITS.get(c, c) for c in frac)
        if shift:
            digits = (digits + frac[:shift].ljust(shift, "0")).lstrip("0") or "0"
        if len(frac) > shift:
            digits += "." + frac[shift:]
    return digits


def _written(value, lang):
    """Thousands separators are locale specific. Preserve ambiguous separators."""
    if "," not in value and "." not in value:
        return value
    comma = lang in {"fr", "de", "pt", "es", "it", "ru", "tr", "nl", "id"}
    if comma:
        value = value.translate(str.maketrans(".,", ",."))
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", value):
        value = value.replace(",", "")
    return value


def _small(words, i, code, vocab):
    """Parse one small cardinal or stop at the next unrelated word."""
    n = vocab[words[i]]
    j = i + 1
    if n >= 20 and n % 10 == 0:
        joiner = {"es": "y", "pt": "e"}.get(code)
        if joiner and words[j] != joiner:
            return n, j
        k = j + int(bool(joiner))
        unit = vocab.get(words[k], 0)
        if 1 <= unit <= 9 and code in ("en", "es", "pt", "fr", "ru"):
            return n + unit, k + 1
    return n, j


def _english(words, i):
    vocab = _NUMBERS["en"]
    value, j = _small(words, i, "en", vocab)
    if 18 <= value <= 20 and 10 <= vocab.get(words[j], -1):
        # Spoken years (nineteen ninety-nine, twenty twenty-six).
        rest, end = _small(words, j, "en", vocab)
        if words[end] not in _SCALES and words[end] != "hundred":
            return str(100 * value + rest), end
    total, scale = 0, 10**12
    while True:
        if words[j] == "hundred" and 1 <= value <= 9:
            value *= 100
            j += 1
            k = j + int(words[j] == "and")
            if words[k] in vocab:
                extra, j = _small(words, k, "en", vocab)
                value += extra
        if not (words[j] in _SCALES and _SCALES[words[j]] < scale and value):
            break
        scale = _SCALES[words[j]]
        total += value * scale
        value, j = 0, j + 1
        k = j + int(words[j] == "and")
        if words[k] not in vocab:
            break
        value, j = _small(words, k, "en", vocab)
    result = str(total + value)
    if words[j] == "point" and 0 <= vocab.get(words[j + 1], -1) < 10:
        result += "."
        j += 1
        while 0 <= vocab.get(words[j], -1) < 10:
            result += str(vocab[words[j]])
            j += 1
    return result, j


def _cardinals(words, code):
    vocab = _NUMBERS.get(code, {})
    n = len(words)
    words.extend(["", "", ""])
    i = 0
    while i < n:
        w = words[i]
        if code == "en" and w in _MONTHS:
            # Only expand an unambiguous month + day + 4-digit year.
            j = i + 1
            day = _ORDINALS.get(words[j], vocab.get(words[j], 0))
            if words[j].isdecimal() and len(words[j]) <= 2:
                day = int(words[j])
            j += 1
            unit = _ORDINALS.get(words[j], vocab.get(words[j], 0))
            if day in (20, 30) and 1 <= unit <= 9:
                day += unit
                j += 1
            if words[j] in ("st", "nd", "rd", "th"):
                j += 1
            if 1 <= day <= 31:
                year, end = _english(words, j) if words[j] in vocab else (words[j], j + 1)
                if year.isdecimal() and len(year) == 4:
                    yield f"{year}-{_MONTHS[w]:02}-{day:02}"
                    i = end
                    continue
        if w in vocab:
            if code == "en":
                result, i = _english(words, i)
            else:
                result, i = _small(words, i, code, vocab)
            yield str(result)
        else:
            yield w
            i += 1


def normalize(text: str, lang: str) -> list[str]:
    """Tokenize an ASR comparison window without rewriting the input record."""
    code = re.split(r"[-_]", (lang or "").lower())[0]
    code = {"chinese": "zh", "english": "en", "japanese": "ja"}.get(code, code)
    s = ud.normalize("NFKC", text or "").casefold()
    s = s.translate(str.maketrans("−٫٬٪⁄", "-.,%/"))
    if not s.isascii():
        s = "".join(str(ud.decimal(c)) if c.isdecimal() else c for c in s)
    if code == "ko":
        # Restrict Sino-Korean readings to explicit numerical contexts.
        ko = str.maketrans("영공일이삼사오육칠팔구십백천만억", "零零一二三四五六七八九十百千万亿")
        s = re.sub(r"[영공일이삼사오육칠팔구십백천만억]{2,}(?=[년월원개명회])", lambda m: m[0].translate(ko), s)
    if code in ("zh", "ja", "yue") or re.search("[一二三四五六七八九十百千万亿]", s):
        s = s.translate(_SIMPLIFY)
        s = s.replace("百分之", " % ").replace("千分之", " ‰ ").replace("美元", " usd ")
        if code in ("zh", "yue"):
            s = s.replace("块钱", "元").replace("塊錢", "元")
        s = _HAN.sub(_han, s)
    s = _YEAR.sub(lambda m: f"{m[1]}-{int(m[2]):02}-{int(m[3]):02}", s)
    s = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", s)
    s = re.sub(r"\b(?:per cent|pour cent|por ciento|por cento|per cento)\b", "%", s)
    words = []
    for i, part in enumerate(_SPECIAL.split(s)):
        if i % 2:
            words.append(_written(part, code))
        else:
            words.extend(_tokens(part))
    values = list(_cardinals(words, code))
    tokens = []
    i = 0
    while i < len(values):
        w = values[i]
        if w == "-" and (
            i + 1 >= len(values) or not (values[i + 1][0].isdecimal() or values[i + 1] in _CURRENCY)
        ):
            i += 1
            continue
        if w and w[0].isdecimal():
            sign = unit = ""
            if tokens and tokens[-1] in _SIGN:
                sign = _SIGN[tokens.pop()]
            if tokens and tokens[-1] in ("%", "‰", *_CURRENCY):
                unit = tokens.pop()
            if not sign and tokens and tokens[-1] in _SIGN:
                sign = _SIGN[tokens.pop()]
            if i + 1 < len(values) and values[i + 1] in _SUFFIX and not unit:
                unit = values[i + 1]
                i += 1
            if unit in ("dollar", "dollars") and w.isdecimal() and i + 2 < len(values):
                k = i + 1 + int(values[i + 1] == "and")
                if (
                    k + 1 < len(values)
                    and values[k + 1] in ("cent", "cents")
                    and values[k].isdecimal()
                    and len(values[k]) <= 2
                ):
                    w += "." + values[k].zfill(2)
                    i = k + 1
            if re.fullmatch(r"\d+\.\d+", w):
                w = w.rstrip("0").rstrip(".")
            suffix = "jpy" if unit == "¥" and code == "ja" else _SUFFIX.get(unit, unit)
            w = sign + w + suffix
        tokens.append(w)
        i += 1
    return tokens
