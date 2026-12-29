"""Endpoint evidence on short crops, including references extending into the interior."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edge_asr.compare import compare


@pytest.mark.parametrize("side,ref,text,lang,missing", [
    ("head", "我们今天讨论，怎么处理。", "们今天讨论", "zh", "我"),
    ("tail", "关于这一点，我就这么做。", "我就这", "zh", "么做"),
    ("tail", "下周二大家见面。", "下周二大家见", "zh", "面"),
    ("head", "I think that's right. What about you?", "THINK that’s right", "en", "i"),
    ("tail", "Clearly we need to change the plan.", "we need to change", "en", "the plan"),
    ("head", "내일 서울에서 만나요", "일 서울에서 만나요", "ko", "내"),
    ("tail", "明日は休みです。", "明日は休みで", "ja", "す"),
    ("head", "نحن نعمل هنا اليوم", "نعمل هنا", "ar", "نحن"),
    ("head", "ขอบคุณมาก", "อบคุณมาก", "th", "ข"),
    ("tail", "ขอบคุณมากค่ะ", "ขอบคุณมาก", "th", "ค่ะ"),
])
def test_missing(side, ref, text, lang, missing):
    out = compare(side, ref, text, lang, lang, 3000)
    assert out["category"] == "suspect"
    assert (out["missing"], out["extra"]) == (missing, "")
    assert out["anchor_chars"] >= 3


@pytest.mark.parametrize("side,ref,text", [
    pytest.param("head", "我们今天讨论" + "然后" * 10000, "我们今天讨", id="long-head"),
    pytest.param("tail", "前面" * 10000 + "明天出发", "看起来是明天出发。", id="long-tail"),
    ("head", "I think that's right.", "i THINK that’s another way"),
    ("tail", "联系 ＡＩ 团队，版本号 １２３", "版本号 ١٢٣。"),
    ("head", "New-York, on Tuesday.", "newyork on Monday"),
    ("tail", "좋은 하루 되세요!", "좋은하루되세요"),
    ("head", "你好！", "你好"),
    ("tail", "welcome!", "Welcome."),
])
def test_ignore_normalization_and_interior(side, ref, text):
    out = compare(side, ref, text, "zh", "", 2700)
    assert out["category"] == "consistent" and not out["missing"] and not out["extra"]


@pytest.mark.parametrize("ref,text,category", [
    ("今天我们来看看", "明天我们来看看", "review"),
    ("今天我们来看看", "好，今天我们来看看", "review"),
    ("我们今天讨论", "大家下午好", "uncertain"),
    ("hello", "world", "uncertain"),
    ("hello", "", "uncertain"),
    ("。。", "hi", "uncertain"),
    ("3个工作日", "三个工作日", "uncertain"),
    ("I agree.", "agree", "uncertain"),
    ("我", "我", "uncertain"),
    ("我们今天讨论", "我们", "uncertain"),
    ("我我今天讨论", "我今天讨论", "review"),
])
def test_weak_or_ambiguous(ref, text, category):
    assert compare("head", ref, text, "zh", "", 3000)["category"] == category


def test_language_duration_and_word_boundaries():
    args = "head", "我们今天讨论", "们今天讨论", "zh-CN"
    assert compare(*args, "Chinese", 240)["category"] == "uncertain"
    assert compare(*args, "English", 3000)["category"] == "uncertain"
    assert compare(*args, "Chinese, English", 3000)["category"] == "suspect"
    x = compare("tail", "I will arrive today", "I will arrive day", "en", "English", 2600)
    assert (x["category"], x["missing"], x["extra"]) == ("review", "today", "day")
    with pytest.raises(ValueError):
        compare("other", "a", "b", "", "", 0)
