import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edge_recheck.itn import normalize


@pytest.mark.parametrize(
    "lang,left,right",
    [
        ("zh", "今天是2026年。", "今天是二零二六年"),
        ("zh-CN", "2026年3月5日", "二零二六年三月五号"),
        ("zh", "2026/03/05", "二千零二十六年三月五日"),
        ("zh", "这个产品售价是350元", "这个产品售价是三百五十元。"),
        ("zh", "下降了百分之十二点五", "下降了12.50％"),
        ("zh", "３.５万元", "三万五千元"),
        ("zh", "0.25万元", "两千五百块钱"),
        ("zh", "收入是35,000元", "收入是三点五万元"),
        ("zh", "这是负三点一四", "这是−3.14"),
        ("zh", "编号为〇〇七", "编号为007"),
        ("ja", "二千二十六年", "2026年"),
        ("ko", "이천이십육년", "2026년"),
        ("en", "I have 25 dollars.", "I have twenty-five dollars!"),
        ("en", "$350", "three hundred and fifty dollars"),
        ("en", "$25.05", "twenty five dollars and five cents"),
        ("en", "$1,205.50", "one thousand two hundred and five point five dollars"),
        ("en", "minus two point zero five percent", "-2.05%"),
        ("en", "2026-03-05", "March fifth, twenty twenty-six"),
        ("en", "2026-03-21", "March 21st, two thousand and twenty six"),
        ("en", "Twenty twenty six", "2026"),
        ("en", "We agree: no, thank you.", "we agree - no thank you"),
        ("fr", "vingt pour cent", "20 %"),
        ("de", "dreißig Prozent", "30%"),
        ("es", "treinta y cinco por ciento", "35%"),
        ("ru", "двадцать пять", "25"),
        ("pt", "trinta e cinco por cento", "35%"),
        ("it", "trenta per cento", "30%"),
        ("ar", "٣٫٥٪", "3.5%"),
        ("th", "ทดสอบ ๒๕", "ทดสอบ 25"),
    ],
)
def test_equivalent(lang, left, right):
    assert normalize(left, lang) == normalize(right, lang)


@pytest.mark.parametrize(
    "lang,left,right",
    [
        ("zh", "三百五", "305"),
        ("zh", "三百五", "350"),
        ("zh", "百分之三点五", "35%"),
        ("zh", "3.5万", "3.5"),
        ("zh", "2026年5月", "2026年6月"),
        ("zh", "三百五十元", "350"),
        ("zh", "五美元", "5元"),
        ("en", "minus five", "5"),
        ("en", "007", "7"),
        ("en", "1 23", "12 3"),
        ("en", "-five", "5"),
        ("zh", "三分钱", "3元"),
        ("en", "3.14", "314"),
        ("en", "9%", "9"),
        ("en", "five", "fifty"),
        ("de", "1,25", "125"),
        ("ja", "五円", "五元"),
    ],
)
def test_semantic_difference(lang, left, right):
    assert normalize(left, lang) != normalize(right, lang)


def test_atomic_numbers_and_words():
    assert normalize("１２.５％", "zh") == ["12.5%"]
    assert normalize("一起讨论一下，今天开会。", "zh") == list("一起讨论一下今天开会")
    assert normalize("AB五十，AI讨论过！", "zh") == ["ab", "50", "ai", "讨", "论", "过"]
    assert normalize("someone stone five", "en") == ["someone", "stone", "5"]
    assert normalize("twenty-five dollars", "en") == ["25usd"]
    assert normalize("...", "en") == []
