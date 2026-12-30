import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edge_recheck.number_forms import FORM_LABELS, form_tags


@pytest.mark.parametrize(
    "lang,ref,text,expected",
    [
        ("zh-CN", "2026年3月5日", "二零二六年三月五日", ["date", "spoken_written"]),
        ("en", "2026-03-05", "", ["date"]),
        ("zh", "下午3:30", "下午三点半", ["time", "spoken_written"]),
        ("en", "09:30", "9:30", ["time"]),
        ("zh", "3千克", "三千克", ["unit", "spoken_written"]),
        ("en", "3 - 5", "three to five", ["range", "spoken_written"]),
        ("es", "3º", "", ["ordinal"]),
        (
            "zh",
            "３.５万元",
            "三万五千元",
            ["currency", "decimal", "scale", "spoken_written"],
        ),
        ("zh", "12.5%", "百分之十二点五", ["percent", "decimal", "spoken_written"]),
        ("zh", "−3.14", "负三点一四", ["decimal", "sign", "spoken_written"]),
        ("zh", "3-5人", "三到五人", ["unit", "range", "spoken_written"]),
        ("zh", "1/3", "三分之一", ["fraction", "spoken_written"]),
        ("zh", "第3", "第三", ["ordinal", "spoken_written"]),
        ("zh", "编号007", "编号〇〇七", ["identifier", "spoken_written"]),
        ("en", "010-1234-5678", "", ["identifier"]),
        ("en", "Ascend P2", "Ascend P3", ["identifier"]),
        (
            "en",
            "USD350",
            "three hundred and fifty dollars",
            ["currency", "spoken_written"],
        ),
        ("en", "25", "twenty-five", ["spoken_written"]),
        ("en", "21st", "twenty-first", ["ordinal", "spoken_written"]),
        (
            "fr",
            "3,5 kg",
            "trois virgule cinq kilos",
            ["unit", "decimal", "spoken_written"],
        ),
        ("de", "20%", "zwanzig Prozent", ["percent", "spoken_written"]),
        ("ar", "٣٫٥٪", "ثلاثة فاصلة خمسة", ["percent", "decimal", "spoken_written"]),
        ("ja", "3人", "三人", ["unit", "spoken_written"]),
        ("ko", "3개", "세 개", ["unit", "spoken_written"]),
        ("th", "๕ บาท", "ห้าบาท", ["currency", "spoken_written"]),
        ("es", "", "17", ["other_number"]),
        ("pt", "um", "uma", []),
        ("zh", "一起去看一下", "一个人", []),
        ("ko", "이것은", "이야기", []),
        ("en", "someone first", "everyone second", []),
        ("en", "", "", []),
    ],
)
def test_forms(lang, ref, text, expected):
    assert form_tags(ref, text, lang) == form_tags(text, ref, lang) == expected
    assert set(expected) <= FORM_LABELS.keys()
