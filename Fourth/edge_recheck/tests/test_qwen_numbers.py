from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edge_recheck.qwen_examples import EXAMPLES
from edge_recheck.qwen_numbers import conflict


def test_prompt_number_pairs():
    for lang, rows in EXAMPLES.items():
        for _, _, label, pairs in rows:
            if label == "itn":
                for ref, asr in pairs:
                    assert not conflict(ref, asr, lang), (lang, ref, asr)


@pytest.mark.parametrize(
    "lang,ref,asr",
    [
        ("zh", "58", "五八九"),
        ("zh", "8", "幺"),
        ("zh", "1亿", "幺"),
        ("it", "4000", "tremila"),
        ("de", "4000", "dreitausend"),
        ("zh", "2019年", "一九年"),
        ("zh", "70-80帧", "七九十帧"),
        ("zh", "70-80帧", "780帧"),
        ("zh", "三百万元", "3000元"),
        ("zh", "1000", "百万"),
        ("zh", "35万", "三万五"),
        ("zh", "SL64W", "S L 六四 V"),
        ("zh", "3千米", "三米"),
        ("zh", "5公斤", "五斤"),
        ("zh", "5%", "五"),
        ("zh", "−5%", "百分之正五"),
        ("en", "30", "thirty-one"),
        ("en", "007", "seven"),
        ("en", "G3", "J three"),
        ("en", "1:30", "130"),
        ("en", "3:15 pm", "three fifteen a.m."),
        ("en", "€300", "three hundred dollars"),
        ("en", "$400,000", "four hundred"),
        ("en", "$400,000", "four hundred dollars"),
        ("en", "1000", "million"),
        ("en", "300kg", "three hundred grams"),
        ("en", "20th", "twenty"),
        ("en", "1234", "one, two, three, four"),
        ("ko", "1/2", "1분의 2"),
        ("ko", "90에서 126회", "50에서 126회"),
        ("ko", "5천만 원", "오억 원"),
        ("ko", "3배", "네 배"),
        ("ja", "15分", "五十分"),
        ("fr", "80 euros", "quatre-vingt-dix euros"),
        ("ar", "٥٠", "خمسة عشر"),
    ],
)
def test_veto(lang, ref, asr):
    assert conflict(ref, asr, lang)
    assert conflict(asr, ref, lang)


@pytest.mark.parametrize(
    "lang,ref,asr",
    [
        ("zh", "70-80帧", "七八十帧"),
        ("zh", "SL64W", "S L 六四 W"),
        ("zh", "1亿", "一亿"),
        ("zh", "95%", "百分之九十五"),
        ("zh", "3%～5%", "百分之三到百分之五"),
        ("zh", "1920×1080", "一九二零乘幺零八零"),
        ("zh", "3kg", "三公斤"),
        ("zh", "2千米", "两公里"),
        ("en", "007", "oh oh seven"),
        ("en", "BMW320", "B M W three two zero"),
        ("en", "$300", "three hundred dollars"),
        ("en", "$300k", "three hundred thousand dollars"),
        ("en", "2.5 km", "two point five kilometers"),
        ("en", "100 meters", "a hundred meters"),
        ("en", "January 20th, 2009", "January twentieth, two thousand nine"),
        ("en", "10:15", "ten fifteen"),
        ("en", "06:05", "six oh five"),
        ("en", "3-5 kg", "three to five kilograms"),
        ("ko", "₩30000", "삼만 원"),
        ("ko", "1/2", "2분의 1"),
        ("ko", "1시간", "한 시간"),
        ("it", "3000", "tremila"),
        ("de", "3000", "dreitausend"),
    ],
)
def test_no_veto(lang, ref, asr):
    assert not conflict(ref, asr, lang)
    assert not conflict(asr, ref, lang)
