"""Conservative East Asian number readings for the new comparison pass only."""

from __future__ import annotations

import re

from .itn import _HAN_DIGITS, _HAN_UNITS, _SIMPLIFY

# Alphanumeric variants survive the existing tokenizer as single CJK characters.
# Keep the lexical token in the comparison, without turning it into a sign or digit.
_LEXICAL = {"弌": "一", "㱏": "正"}
_DIGIT = "零〇一二两三四五六七八九0-9"
_NUM = f"[{_DIGIT}十百千万亿]"
_KO_TABLE = str.maketrans("영공일이삼사오육칠팔구십백천만억", "零零一二三四五六七八九十百千万亿")
_KO = r"[0-9영공일이삼사오육칠팔구십백천만억]"
_KO_DIGITS = r"[0-9영공일이삼사오육칠팔구]"
_NATIVE_ONES = ["한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"]
_NATIVE = {word: i for i, word in enumerate(_NATIVE_ONES, 1)}
_NATIVE["스무"] = 20
for i, tens in enumerate(["열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"], 1):
    _NATIVE[tens] = i * 10
    for j, word in enumerate(_NATIVE_ONES, 1):
        _NATIVE[tens + word] = i * 10 + j
_COUNTER = re.compile(
    r"(?<![가-힣0-9])("
    + "|".join(sorted(_NATIVE, key=len, reverse=True))
    + r")\s*(시간|시|개|명|번째|번|살|마리|사람|잔|권|대|가지|달|장|병|곳|개월|쪽)"
    r"(?=$|[^가-힣]|[은는이가을를의에도만씩전후쯤와과간까부였입인정반])"
)
_KO_QUANTITY = re.compile(
    rf"(?<![가-힣0-9.,])({_KO}{{1,24}})(?=\s*(?:년|월|원|회|개|명|분|초|시간|킬로|미터|페소|달러|%|번째|번|위)|$|[^가-힣0-9])"
)
_TIME = re.compile(rf"(?<!{_NUM})({_NUM}{{1,3}})\s*[点时時]\s*(半|一刻|三刻|{_NUM}{{1,3}}\s*分)")
_FRACTION = re.compile(rf"(?<!{_NUM})({_NUM}{{1,12}})\s*分[之の]\s*({_NUM}{{1,12}})(?!{_NUM})")
_RANGE = re.compile(
    rf"(?<!{_NUM})([一二三四五六七八])([二三四五六七八九])十(?=[帧幀岁歲元个個米斤人台]|公[斤里])"
)


def restore(tokens: list[str]) -> list[str]:
    return [_LEXICAL.get(t, t) for t in tokens]


def _value(s):
    """Korean and Japanese allow an implicit one before 百/千, unlike Mandarin."""
    s = s.translate(_KO_TABLE)
    if not any(c in _HAN_UNITS for c in s):
        return "".join(_HAN_DIGITS.get(c, c) for c in s)
    total = group = 0
    digits = ""
    small, big = 10000, 10**12
    for c in s:
        if c not in _HAN_UNITS:
            digits += _HAN_DIGITS.get(c, c)
            continue
        unit = _HAN_UNITS[c]
        if unit < 10000:
            if unit >= small or len(digits) > 1 or digits == "0":
                return None
            group += int(digits or 1) * unit
            small = unit
        else:
            amount = group + int(digits or 0)
            if unit >= big or amount > 9999 or (not amount and (digits or total)):
                return None
            total += (amount or 1) * unit
            big, small, group = unit, 10000, 0
        digits = ""
    if (len(digits) > 1 and small != 10000) or int(digits or 0) >= big:
        return None
    return str(total + group + int(digits or 0))


def _quantity(m):
    s = m[1]
    if s.isdecimal():
        return s
    # Avoid isolated homophones (이 = this/two, 일 = work/day/one) and particles.
    if not any(c in s for c in "십백천만억") and not re.match(
        r"(?:년|월|원|회|초|킬로|미터|달러|%|위)", m.string[m.end() :]
    ):
        return s
    if s in ("만", "억") and not m.string[m.end() :].startswith("원"):
        return s
    return _value(s) or s


def _fraction(m):
    a, b = _value(m[1]), _value(m[2])
    if not a or not b or int(a) == 0:
        return m[0]
    return f"{b}/{a}"


def _clock(m):
    hour = _value(m[1])
    minutes = {"半": "30", "一刻": "15", "三刻": "45"}.get(m[2])
    if minutes is None:
        minutes = _value(m[2][:-1].strip())
    if not hour or not minutes or int(hour) >= 24 or int(minutes) >= 60:
        return m[0]
    return f"{int(hour)}:{int(minutes):02}"


def _range(m):
    lo, hi = int(_HAN_DIGITS[m[1]]), int(_HAN_DIGITS[m[2]])
    return f"{lo}0至{hi}0" if hi == lo + 1 else m[0]


def _korean(s):
    s = s.replace("퍼센트", "%").replace("곱하기", "乘")
    s = _COUNTER.sub(lambda m: str(_NATIVE[m[1]]) + m[2], s)
    s = re.sub(rf"(?<![가-힣0-9])({_KO}{{1,12}})\s*분의\s*({_KO}{{1,12}})", _fraction, s)
    s = re.sub(
        rf"(?<![가-힣0-9])({_KO}{{1,12}})점({_KO_DIGITS}{{1,12}})",
        lambda m: (_value(m[1]) or m[1]) + "." + _value(m[2]),
        s,
    )
    s = _KO_QUANTITY.sub(_quantity, s)
    return re.sub(
        r"(?<!\d)([01]?\d|2[0-3])\s*시\s*(반|([0-5]?\d)\s*분)",
        lambda m: f"{int(m[1])}:{int(m[3] or 30):02}",
        s,
    )


def prepare(text: str, lang: str) -> str:
    """Input is already casefolded, NFKC and ASCII-digit normalized."""
    s = re.sub(r"(?<![\d,.])\d{1,3}(?:,\d{3})+(?![\d,])", lambda m: m[0].replace(",", ""), text)
    s = s.replace("×", "乘")
    if lang == "ko":
        return _korean(s)
    s = s.translate(_SIMPLIFY)
    if lang == "ja":
        s = s.replace("パーセント", "%")
        s = re.sub(rf"(?<={_NUM})(?:掛ける|かける)(?={_NUM})", "乘", s)
        s = re.sub(
            rf"(?<!{_NUM})(?<![.点])({_NUM}{{1,24}})(?=年|月|日|時|分|秒|円|人|個|冊|本|回|台|歳|枚|%)",
            lambda m: _value(m[1]) or m[1],
            s,
        )
    else:
        s = re.sub(r"正(?=[一二三四五六七八九十0-9]+[边邊角面][形体體])", "㱏", s)
        s = re.sub(rf"(?<=[这這那某每另])一(?!{_NUM})", "弌", s)
        s = re.sub(rf"[{_DIGIT}幺]{{2,}}", lambda m: m[0].replace("幺", "一"), s)
        s = _RANGE.sub(_range, s)
        s = s.replace("乘以", "乘").replace("根號", "根号").replace("-√", "减根号")
        s = s.replace("百分之", "% ").replace("千分之", "‰ ")
    s = _TIME.sub(_clock, s)
    s = _FRACTION.sub(_fraction, s)
    return s
