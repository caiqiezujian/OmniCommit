"""Check ABC grades on synthetic annotations without opening any audio."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Data-Scripts"))
from classify_timestamps_abc import classify


AUDIO = "/unmounted/synthetic.wav"


def recording(text, duration=1800, **attrs):
    stamp = dict(start_ms=0, end_ms=duration, text=text, **attrs)
    return dict(audio=AUDIO, timestamps=[stamp])


def assert_grade(row, expected):
    result = classify(row)
    assert result["grade"] == expected, result
    assert isinstance(result["reasons"], list)
    if expected in ("B", "C"):
        assert result["reasons"], result


@pytest.mark.parametrize("count,last_ms,expected", [
    (1, 2000, "A"),
    (1, 2001, "B"),
    (10, 3000, "A"),  # Exactly 10% above 2 s, none above 3 s.
    (10, 3001, "B"),
    (9, 2001, "B"),  # One out of nine exceeds the 10% allowance.
])
def test_duration_limits_count_units_not_milliseconds(count, last_ms, expected):
    stamps = [
        dict(start_ms=i * 2000, end_ms=(i + 1) * 2000, text_plain=f"请核对第{i + 1}页的记录。")
        for i in range(count)
    ]
    stamps[-1]["end_ms"] = stamps[-1]["start_ms"] + last_ms
    assert_grade(dict(audios=[AUDIO], timestamps=stamps), expected)


def test_long_parent_with_multiple_sentences_uses_fine_spans_when_available():
    parts = ["请先确认会议时间。", "我们会提前到场，", "准备好所有的材料。"]
    row = recording("".join(parts), 6000)
    assert_grade(row, "B")
    row["timestamps"][0]["spans"] = [
        dict(start_ms=i * 2000, end_ms=(i + 1) * 2000, text_plain=part, language="zh")
        for i, part in enumerate(parts)
    ]
    assert_grade(row, "A")


@pytest.mark.parametrize("text,expected", [
    ("到了吗？我到了。", "B"),
    ("We arrived. Come in.", "B"),
    ("The price is 3.14 dollars.", "A"),
    ("明天见。", "A"),
])
def test_sentence_breaks_inside_a_short_unit(text, expected):
    assert_grade(recording(text), expected)


@pytest.mark.parametrize("timestamps", [
    [],
    [dict(start_ms=400, end_ms=400, text="今天见。")],
    [dict(start_ms=900, end_ms=500, text="今天见。")],
    [dict(start_ms=0, text="今天见。")],
])
def test_invalid_times_are_c(timestamps):
    assert_grade(dict(audio=AUDIO, timestamps=timestamps), "C")


def test_missing_timestamps_are_c():
    assert_grade(dict(audio=AUDIO), "C")


def test_language_mismatch_and_short_or_mixed_terms():
    english = "Please bring the printed schedule to our meeting."
    assert_grade(recording(english, language="zh"), "C")
    assert_grade(recording(english, language="en"), "A")
    # Reuse the selector's threshold of at least 6 Latin words AND 20 letters.
    assert_grade(recording("Bring the printed schedule tomorrow.", language="zh"), "A")
    assert_grade(recording("Bring the printed schedule here tomorrow.", language="zh"), "C")
    assert_grade(recording("Open Source", language="zh"), "A")
    assert_grade(recording("请把文件保存为 PDF 格式。", language="zh"), "A")


@pytest.mark.parametrize("duration,text,expected", [
    (4999, "Hello.", "B"),
    (5000, "Hello.", "C"),
    (16000, "Please bring your own notebook tomorrow.", "C"),
    (6000, "We will meet at the west entrance of the train station early tomorrow morning.", "B"),
])
def test_sparse_long_units_override_duration_grade(duration, text, expected):
    assert_grade(recording(text, duration, language="en"), expected)


@pytest.mark.parametrize("count,expected", [(1, "A"), (3, "C")])
def test_consecutive_standalone_fillers(count, expected):
    stamps = [dict(start_ms=0, end_ms=1300, text="这个问题，")]
    for _ in range(count):
        start = stamps[-1]["end_ms"]
        stamps.append(dict(start_ms=start, end_ms=start + 400, text="呃"))
    start = stamps[-1]["end_ms"]
    stamps.append(dict(start_ms=start, end_ms=start + 1500, text="我们明天再讨论。"))
    assert_grade(dict(audio=AUDIO, timestamps=stamps), expected)


def test_mislabeled_english_across_short_spans_and_speaker_boundaries():
    words = ["Please bring", "your schedule", "tomorrow morning."]
    row = dict(audio=AUDIO, timestamps=[
        dict(start_ms=i*1000, end_ms=(i+1)*1000, text=w, language="zh", speaker="spk1")
        for i, w in enumerate(words)])
    assert classify(row)["reasons"] == ["script_mismatch"]
    row["timestamps"][2]["speaker"] = "spk2"
    assert_grade(row, "A")


def test_known_duration_child_bounds_and_transcript_corruption():
    row = recording("下周一。", 1200)
    row["duration_s"] = 1.1
    assert classify(row)["reasons"] == ["bad_timing"]
    row["duration_s"] = 1.2
    row["timestamps"][0]["spans"] = [dict(start_ms=100, end_ms=1300, text="下周一。")]
    assert_grade(row, "C")
    row["timestamps"][0]["spans"][0].update(end_ms=1000, text="下周二。")
    assert classify(row)["reasons"] == ["text_mismatch"]
    row["timestamps"][0]["spans"] = []
    row["句子"] = "下周三。"
    assert_grade(row, "C")


def test_realistic_full_record_keeps_distinct_reasons_and_original_text():
    text = "Library file, a .so file, is stored in opt directory. Please check your connection."
    marked = "<zh><spk1>" + text
    row = dict(audios=[AUDIO], messages=[{"role": "assistant", "content": marked}],
               output=dict(segments=[dict(source_text=marked)]),
               timestamps=[dict(start_ms=800, end_ms=15520, text=marked, spans=[
                   dict(start_ms=800, end_ms=15520, text_plain=text, language="zh", speaker="spk1")])])
    result = classify(row)
    assert result["grade"] == "C"
    assert {"long_unit", "multi_sentence", "short_ratio", "script_mismatch"} <= set(result["reasons"])
    assert row["messages"][0]["content"] == marked
    row["messages"][0]["content"] += " Different text."
    assert classify(row)["reasons"] == ["text_mismatch"]
