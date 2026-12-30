"""Extra number spellings for offline comparison. Never rewrite the transcript."""

from __future__ import annotations

import re

from .itn import _MONTHS, _NUMBERS, _ORDINALS, _SCALES, _TENS, _english


def _alternatives(values):
    return "(?:" + "|".join(re.escape(v) for v in sorted(values, key=len, reverse=True)) + ")"


def _compounds():
    """Lexical spellings with explicit joins. Do not concatenate bare digit sequences."""
    words = {
        "es": {
            w: n
            for n, w in enumerate(
                [
                    "veintiuno",
                    "veintidós",
                    "veintitrés",
                    "veinticuatro",
                    "veinticinco",
                    "veintiséis",
                    "veintisiete",
                    "veintiocho",
                    "veintinueve",
                ],
                21,
            )
        },
        "de": {},
        "it": {},
        "fr": {"dix sept": 17, "dix huit": 18, "dix neuf": 19, "quatre vingts": 80},
        "ar": {"أحد عشر": 11, "اثنا عشر": 12, "اثني عشر": 12},
    }
    for lang in ("de", "it", "fr"):
        for value, ten in enumerate(_TENS[lang].casefold().split(), 2):
            for digit, d in _NUMBERS[lang].items():
                if not 1 <= d <= 9:
                    continue
                if lang == "it":
                    # trentuno, trentadue, trentatré, ... trentotto
                    word = (ten[:-1] if d in (1, 8) else ten) + ("tré" if d == 3 else digit)
                    if d == 3:
                        words["it"][ten + "tre"] = value * 10 + d
                elif lang == "de":
                    word = ("ein" if d == 1 else digit) + "und" + ten
                elif d == 1:
                    word = ten + " et un"
                else:
                    continue  # The base parser already handles vingt-deux, etc.
                words[lang][word] = value * 10 + d
    for word, value in {**_NUMBERS["fr"], **words["fr"]}.items():
        if 10 <= value <= 19:
            words["fr"]["soixante " + ("et " if value == 11 else "") + word] = 60 + value
        if value <= 19:
            words["fr"]["quatre vingt" + (" " + word if value else "")] = 80 + value
    for word, value in _NUMBERS["ar"].items():
        if 3 <= value <= 9:
            words["ar"][word + " عشر"] = 10 + value
    for value, word in enumerate(
        ["عشرون", "ثلاثون", "أربعون", "خمسون", "ستون", "سبعون", "ثمانون", "تسعون"], 2
    ):
        for ten in (word, word[:-2] + "ين"):
            words["ar"][ten] = 10 * value
            for digit, d in _NUMBERS["ar"].items():
                if 1 <= d <= 9:
                    words["ar"][digit + " و" + ten] = 10 * value + d
    return words


_FORMS = _compounds()
_SPELLING = {
    code: re.compile(r"\b" + _alternatives(items).replace(r"\ ", r"[-\s]+") + r"\b")
    for code, items in _FORMS.items()
}
_PERCENT = {
    "ru": re.compile(r"\bпроцент(?:а|ов)?\b"),
    "ar": re.compile(r"\b(?:في المائة|في المئة|بالمائة|بالمئة)\b"),
}
# Only explicitly spoken decimal points followed by single digits. The base
# parser uses locale-specific written punctuation and retains significant zeros.
_POINT = {
    "es": "coma",
    "pt": "vírgula",
    "de": "komma",
    "fr": "virgule",
    "it": "virgola",
    "ar": "فاصلة",
    "ru": "запятая",
}


def _decimal_pattern(code, word):
    vocab = _NUMBERS[code]
    left = _alternatives(vocab)
    if code in ("es", "pt", "fr", "ru"):
        join = {"es": r"\s+y\s+", "pt": r"\s+e\s+"}.get(code, r"[-\s]+")
        unit = _alternatives(w for w, n in vocab.items() if 1 <= n <= 9)
        left = rf"(?:{_alternatives(_TENS[code].split())}{join}{unit}|{left})"
    digit = _alternatives(w for w, v in vocab.items() if v < 10)
    return re.compile(rf"\b({left}|\d+)\s+{word}((?:\s+{digit}\b){{1,8}})")


_DECIMALS = {c: _decimal_pattern(c, w) for c, w in _POINT.items()}
_EN = _NUMBERS["en"]
_ORD = {**_ORDINALS, **{word[:-1] + "ieth": _EN[word] for word in _TENS["en"].split()}}
_ORDINAL = re.compile(
    rf"\b(?:({_alternatives(_TENS['en'].split())})[-\s]+(?={_alternatives(w for w in _ORD if _ORD[w] < 10)}\b))?({_alternatives(_ORD)})\b"
)
_MONTH_DAY = re.compile(rf"\b({_alternatives(_MONTHS)})\s+(0?[1-9]|[12]\d|3[01])(st|nd|rd|th)?\b")


def _written_ordinal(n):
    suffix = "th" if 11 <= n <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _calendar_day(match):
    # Allow "March 15", "March fifteen" and "March 15th" to coincide.
    # In "January 20, two thousand nine" explicitly mark the day boundary so
    # the original date parser cannot consume the "two" as day twenty-two.
    day = int(match[2])
    ordinal = _written_ordinal(day)
    if match[3] and not ordinal.endswith(match[3]):
        return match[0]
    before_year = re.match(r",?\s*two\s+thousand\b", match.string[match.end() :])
    return match[1] + " " + (ordinal if day in (20, 30) and before_year else str(day))


def _ordinal(match):
    # Retain ordinal status (7th != 7), including for the month/day parser.
    if not match[1] and match[2] == "second":
        prefix = match.string[max(0, match.start() - 16) : match.start()]
        if re.search(r"(?:\d|\b(?:a|one|per|each|every))[-\s]+$", prefix):
            return match[0]  # unit of time
    n = _EN.get(match[1], 0) + _ORD[match[2]]
    return _written_ordinal(n)


def _clock_numbers():
    minute = {w: n for w, n in _EN.items() if 10 <= n <= 59}
    for w, n in _EN.items():
        if n < 10:
            minute["oh " + w] = minute["zero " + w] = n
            if n:
                for t in ("twenty", "thirty", "forty", "fifty"):
                    minute[t + " " + w] = _EN[t] + n
    return minute


_MINUTE = _clock_numbers()
_HOURS = _alternatives(w for w, n in _EN.items() if 1 <= n <= 12)
_MINUTES = _alternatives(_MINUTE).replace(r"\ ", r"[-\s]+")
# Only infer a colon with an explicit time marker. Do not merge ID digits,
# two consecutive numbers or a bare "ten fifteen".
_CLOCK = re.compile(
    rf"(?<![\d:.,])\b({_HOURS}|0?[1-9]|1[0-2])(?:\s+({_MINUTES})|:([0-5]\d))?\s*([ap])\.?\s*m\b\.?"
)


def _clock(match):
    hour = _EN[match[1]] if match[1] in _EN else int(match[1])
    minute = _MINUTE[re.sub(r"[-\s]+", " ", match[2])] if match[2] else int(match[3] or "0")
    return f"{hour}:{minute:02} {match[4]}m"


_SCALE = re.compile(r"(?<![\w.,])([1-9]\d{0,8}|0)(?:\.(\d{1,6}))?\s+(hundred|thousand|million|billion)\b")
_MULTIPLIER = {**_SCALES, "hundred": 100}


def _scale(match):
    # Shift the decimal point in strings, avoiding floating-point rounding.
    n, fraction, word = match.groups()
    shift = len(str(_MULTIPLIER[word])) - 1
    s = (fraction or "").ljust(shift, "0")
    integer = (n + s[:shift]).lstrip("0") or "0"
    return integer + ("." + s[shift:] if len(s) > shift else "")


_EN_WORDS = _alternatives([*_EN, *_MULTIPLIER, "and", "point"])
# Keep list punctuation between adjacent numbers even though the original
# tokenizer drops commas. Parse just the left expression before that happens.
_SEPARATED = re.compile(
    rf"\b({_alternatives(_EN)}(?:[-\s]+{_EN_WORDS}){{0,16}})\s*[,;!?]\s*(?={_alternatives(_EN)}\b|\d)"
)
_DECIMAL_SCALE = re.compile(
    rf"\b({_alternatives(_EN)}(?:[-\s]+{_EN_WORDS}){{0,16}}\s+point(?:\s+{_alternatives(w for w in _EN if _EN[w] < 10)}){{1,6}})(?=\s+(?:thousand|million|billion)\b)"
)


def _literal(match):
    words = re.split(r"[-\s]+", match[1])
    number, end = _english(words + ["", "", ""], 0)
    return number + " " if end == len(words) else match[0]


def prepare(text: str, lang: str) -> str:
    """Accept NFKC case-folded input, followed by the existing itn.normalize."""
    if lang == "en":
        text = re.sub(r"\ba(?=\s+(?:hundred|thousand|million|billion)\b)", "one", text)
        text = re.sub(r"\busd\s*(?=\d)", "$", text)
        text = _CLOCK.sub(_clock, text)
        text = _ORDINAL.sub(_ordinal, text)
        text = _SEPARATED.sub(_literal, text)
        text = _DECIMAL_SCALE.sub(_literal, text)
        text = _SCALE.sub(_scale, text)
        return _MONTH_DAY.sub(_calendar_day, text)
    if lang in _SPELLING:

        def compound(match):
            return str(_FORMS[lang][re.sub(r"[-\s]+", " ", match[0])])

        text = _SPELLING[lang].sub(compound, text)
    if lang in _PERCENT:
        text = _PERCENT[lang].sub("%", text)
    if lang in _DECIMALS:

        def point(match):
            vocab = _NUMBERS[lang]
            sep = "." if lang == "ar" else ","
            whole = match[1]
            if not whole.isdecimal():
                parts = re.split(r"[-\s]+", whole)
                whole = str(vocab[parts[0]] + (vocab[parts[-1]] if len(parts) > 1 else 0))
            return whole + sep + "".join(str(vocab[w]) for w in match[2].split())

        text = _DECIMALS[lang].sub(point, text)
    return text
