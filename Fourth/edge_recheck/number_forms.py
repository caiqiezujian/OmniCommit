"""差异上下文中的数字形态线索，仅供统计，不推断数值是否相等。"""

from __future__ import annotations

import re
import unicodedata as ud

from .itn import _LEXICAL, _MONTHS, _NUMBERS, _ORDINALS, _SIMPLIFY

FORM_LABELS: dict[str, str] = {
    "date": "日期或年份",
    "time": "时刻",
    "currency": "金额或货币",
    "percent": "百分比或千分比",
    "unit": "单位或数量词",
    "decimal": "小数或分组分隔符",
    "range": "数值范围",
    "sign": "正负号",
    "fraction": "分数",
    "ordinal": "序数",
    "scale": "大数或数量级简写",
    "identifier": "编号、电话、前导零或型号",
    "spoken_written": "口语数字词与书写数字",
    "other_number": "普通整数或其他数字",
}

_TRANS = {**_SIMPLIFY, **str.maketrans("−٫٬٪⁄", "-.,%/")}
_HAN = re.compile(r"[零〇一二两三四五六七八九十百千万亿]+")
_KOREAN = re.compile(
    r"(?<![가-힣])(?:[영공일이삼사오육칠팔구십백천만억]+|하나|둘|셋|넷|다섯|여섯|일곱|여덟|아홉|열|한|두|세|네)"
    r"(?=\s*(?:년|월|일|시|분|초|원|개|명|번|살|퍼센트|점|$))"
)
_THAI = re.compile(
    r"(?:ศูนย์|หนึ่ง|สอง|สาม(?!ารถ)|สี่|ห้า|หก|เจ็ด|แปด|เก้า|สิบ|ร้อย|พัน|หมื่น|แสน|ล้าน)+"
)
_WORD = re.compile(r"[^\W\d_]+")
_DATE = re.compile(
    r"(?<!\d)(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})(?!\d)"
)
_PHONE = re.compile(r"(?<!\d)\+?\d{2,4}[- ]\d{3,4}[- ]\d{3,4}(?!\d)")
_MODEL = re.compile(r"(?<![a-z])([a-z]{1,12})-?\d")
_MONTH = re.compile(r"\b(?:" + "|".join(_MONTHS) + r")\s+\d")
_CODES = ("usd", "eur", "gbp", "cny", "rmb", "jpy", "krw")
_CURRENCY = r"[$¥₩€£₹฿]|" + "|".join(_CODES)
_SHAPES = {
    "date": r"\d\s*(?:年|月|日|년|월|일)|(?<!\d)(?:19|20)\d\d(?!\d)",
    "time": r"\d:\d{2}|\d\s*(?:点(?!\d)|時|时|시|โมง|[ap]\.?m\b)|(?:早上|下午|晚上|上午|凌晨)\s*\d",
    "currency": rf"(?:{_CURRENCY})\s*\d|\d\s*(?:{_CURRENCY}|[万亿]?(?:元|圆|块钱|美元|欧元)|円|원|บาท|dollars?|euros?|pounds?|yuan|руб|دولار)",
    "percent": r"%|‰|\d\s*(?:per\s*cent|prozent|pour cent|por ciento|por cento|퍼센트|パーセント|في المئة)",
    "unit": r"\d\s*(?:[个個名台件只次套本岁人辆枚天秒斤米克升度倍折位瓶箱张条包杯]|小时|分钟|公[斤里分]|千[克米]|[厘毫]米|[개명번살초]|คน|กิโล|°|(?:kg|mg|g|km|cm|mm|m|ml|l|hz|ghz|mb|gb|tb|lbs?|kilos?|kilograms?|meters?|hours?|minutes?|seconds?|кг|км)\b)",
    "decimal": r"\d[.,]\d|\d\s*(?:点|점|point|virgule|komma|coma|punto|vírgula|فاصلة|จุด)\s*\d",
    "range": r"\d\s*(?:[-~–—至到]|to|bis|à|hasta|ถึง)\s*\d",
    "sign": r"(?<![a-z\d])[+-]\s*\d|[负正±]\s*\d|\b(?:minus|plus|negative|menos|moins|минус|سالب)\s*\d",
    "fraction": r"\d\s*(?:/|分之|over)\s*\d",
    "ordinal": r"第\s*\d|\d\s*(?:st|nd|rd|th|ème|er|번째|番)\b",
    "scale": r"\d\s*(?:千(?!克|米)|[万亿천만억]|ล้าน|(?:k|mio|bn|thousand|millions?|billion|mil|mille|tausend|тысяч|миллион|مليون)\b)",
}
_RULES = {tag: re.compile(pattern) for tag, pattern in _SHAPES.items()}


def _surface(value: str, lang: str, has_digits: bool, tags: set[str]) -> bool:
    """用占位数字检查读法旁边的单位，原始字符仍用于检查编号。"""
    if not value:
        return False
    if re.search(r"\d[ºª]", value):
        tags.add("ordinal")
    value = ud.normalize("NFKC", value).casefold().translate(_TRANS)
    value = "".join(str(ud.decimal(c)) if c.isdecimal() else c for c in value)
    if _DATE.search(value):
        tags.add("date")
        value = _DATE.sub(" ", value)
    if _PHONE.search(value):
        tags.add("identifier")
        value = _PHONE.sub(" ", value)
    if re.search(
        r"(?<![\d.,:])0\d(?![\d:]*:)|\d{7,}|(?:编号|号码|电话|尾号|\bid|\bno\.?|#)\s*\d",
        value,
    ) or any(m[1] not in _CODES for m in _MODEL.finditer(value)):
        tags.add("identifier")

    spoken = False
    if lang in {"zh", "ja", "yue"}:

        def replace_han(m: re.Match) -> str:
            nonlocal spoken
            if m[0] == "一" and m.string[m.end() : m.end() + 1] in _LEXICAL:
                return m[0]
            if m[0] in {"百", "千", "万", "亿"}:
                return m[0]
            if m[0].endswith("千") and m.string[m.end() :].startswith(("克", "米")):
                spoken = True
                return "1千"
            if any(c in m[0] for c in "千万亿"):
                tags.add("scale")
            spoken = True
            return "1"

        value = _HAN.sub(
            replace_han, value.replace("百分之", "%").replace("千分之", "‰")
        )
    elif lang in {"ko", "th"}:
        value, n = (_KOREAN if lang == "ko" else _THAI).subn("1", value)
        spoken = n > 0
    elif lang in _NUMBERS:

        def replace_word(m: re.Match) -> str:
            nonlocal spoken
            if lang == "en" and m[0] in _ORDINALS and has_digits:
                tags.add("ordinal")
            elif m[0] not in _NUMBERS[lang] or (
                m[0] in {"um", "un", "one", "uno", "sei", "один"} and not has_digits
            ):
                return m[0]
            spoken = True
            return "1"

        value = _WORD.sub(
            replace_word, re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", " ", value)
        )
        if lang == "en" and _MONTH.search(value):
            tags.add("date")
    if re.search(r"\d", value):
        value = re.sub(r"(?<=\d)\s+-\s*(?=\d)", "-", value)
        tags.update(tag for tag, rule in _RULES.items() if rule.search(value))
    return spoken


def form_tags(ref: str, text: str, lang: str) -> list[str]:
    """按固定顺序返回两侧出现的形态，可以多选。没有数字线索时返回空列表。"""
    lang = lang.lower().replace("_", "-").split("-")[0]
    left, right = (any(c.isdecimal() for c in s) for s in (ref, text))
    tags: set[str] = set()
    spoken_left = _surface(ref, lang, left or right, tags)
    spoken_right = _surface(text, lang, left or right, tags)
    if (spoken_left and right or spoken_right and left) and ref != text:
        tags.add("spoken_written")
    if not tags and (left or right or spoken_left or spoken_right):
        return ["other_number"]
    return [tag for tag in FORM_LABELS if tag in tags]


def surface_hints(ref: str, text: str, lang: str) -> list[str]:
    """Secondary clues for differences missed by the token sequence comparison."""
    a, b = (ud.normalize("NFKC", t).casefold().translate(_TRANS) for t in (ref, text))

    def matches(pattern, value):
        return [re.sub(r"\s+", "", m[0]) for m in pattern.finditer(value)]

    tags = set()
    if matches(_RULES["unit"], a) != matches(_RULES["unit"], b):
        tags.add("unit")
    code = lang.lower().replace("_", "-").split("-")[0]
    pattern = {"ko": _KOREAN, "th": _THAI}.get(code)
    if pattern and matches(pattern, a) != matches(pattern, b):
        tags.update(form_tags(ref, text, lang))
    return [tag for tag in FORM_LABELS if tag in tags]
