"""Compare only tokens; none of the source transcriptions are rewritten."""

import sys
from pathlib import Path
from unicodedata import normalize as unicode_normalize

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edge_recheck.itn import normalize
from edge_recheck.itn_east import prepare, restore


def tokens(text, lang):
    normalized = unicode_normalize("NFKC", text).casefold()
    return restore(normalize(prepare(normalized, lang), lang))


@pytest.mark.parametrize(
    "lang,left,right",
    [
        ("zh", "一九二零乘以幺零八零", "1920×1080"),
        ("zh", "七八十帧", "70至80帧"),
        ("zh", "下午三点半", "下午3:30"),
        ("zh", "上午十点零五分", "上午10:05"),
        ("zh", "上午十一点一刻", "上午11:15"),
        ("zh", "下午三点三刻", "下午3:45"),
        ("zh", "三分之一", "1/3"),
        ("zh", "百分之十二点五", "12.5%"),
        ("zh", "一千零五十万", "10,500,000"),
        ("yue", "兩點半", "2:30"),
        ("ja", "二分の一", "1/2"),
        ("ja", "千二百三十四円", "1,234円"),
        ("ja", "百五十人", "150人"),
        ("ja", "午後三時半", "午後3:30"),
        ("ja", "三時十五分", "3:15"),
        ("ja", "三十五パーセント", "35%"),
        ("ja", "三かける四", "3×4"),
        ("ja", "３.５万円", "35000円"),
        ("ja", "二千二十六年十月十八日", "2026年10月18日"),
        ("ko", "한 시간 전에", "1시간 전에"),
        ("ko", "세 개입니다", "3개입니다"),
        ("ko", "열 번째", "10번째"),
        ("ko", "스무 살", "20살"),
        ("ko", "서른두 명이", "32명이"),
        ("ko", "한 삼천만 페소 정도 될 거야.", "한 3천만 페소 정도 될 거야."),
        ("ko", "삼천만 원", "30000000원"),
        ("ko", "3,800억 원", "3800억원"),
        ("ko", "삼백만 달러", "3000000달러"),
        ("ko", "이천이십육년", "2026년"),
        ("ko", "이분의 일씩", "1/2씩"),
        ("ko", "2분의 1씩", "1/2씩"),
        ("ko", "세 시 반", "3:30"),
        ("ko", "두 시 삼십 분", "2:30"),
        ("ko", "삼십퍼센트", "30%"),
        ("ko", "영점삼 곱하기 영점삼", "0.3×0.3"),
    ],
)
def test_equivalent(lang, left, right):
    assert tokens(left, lang) == tokens(right, lang)


@pytest.mark.parametrize(
    "lang,left,right",
    [
        ("zh", "二零一九年", "一九年"),
        ("zh", "三万五千", "3万5"),
        ("zh", "三点一四", "3:14"),
        ("zh", "七八十帧", "780帧"),
        ("zh", "幺妹", "一妹"),
        ("zh", "三分之一", "3/1"),
        ("zh", "百分之二十", "20"),
        ("zh", "负八", "正八"),
        ("ja", "三時半", "3:15"),
        ("ja", "千人", "百人"),
        ("ja", "百円", "100元"),
        ("ja", "電話をかける", "電話を乘"),
        ("ko", "한 시간", "2시간"),
        ("ko", "3천만", "3000"),
        ("ko", "열 번째", "10"),
        ("ko", "이분의 일", "2/1"),
        ("ko", "2019년에만", "9년에만"),
        ("ko", "90에서 126회", "50에서 126회"),
        ("ko", "이 시간", "2시간"),
        ("ko", "오일이 들어 있다", "5일이 들어 있다"),
        ("ko", "한 시대", "1시대"),
        ("ko", "한글", "1글"),
        ("ko", "영점오", "5"),
    ],
)
def test_no_guessing(lang, left, right):
    assert tokens(left, lang) != tokens(right, lang)


def test_lexical():
    assert tokens("正八边形", "zh") == ["正", "8", "边", "形"]
    assert tokens("加快这一进程", "zh") == list("加快这一进程")
    assert tokens("这一亿元", "zh") == ["这", "100000000cny"]
    assert tokens("正八", "zh") == ["+8"]
