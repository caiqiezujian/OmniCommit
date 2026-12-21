"""The second pass selects whole rows only at timed cross-language boundaries."""
from collections import Counter
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Data-Scripts"))
from filter_codeswitch_gaps import run, select_gap, switch_gaps


def part(start, end, lang, speaker="spk1"):
    return dict(start_ms=start, end_ms=end, language=lang, speaker=speaker)


def selected(*stamps, gap_ms=1000):
    return select_gap({"timestamps": list(stamps)}, Counter(), gap_ms=gap_ms)


@pytest.mark.parametrize("gap,expected", [(999, False), (1000, False), (1000.25, True), (1500, True)])
def test_strict_threshold_same_speaker(gap, expected):
    assert selected(part(0, 400, "zh"), part(400 + gap, 3000, "ko")) is expected


def test_only_cross_language_gaps_count():
    assert not selected(part(0, 100, "zh-CN"), part(3000, 3300, "cmn", "spk2"),
                        part(3400, 4100, "en", "spk2"))
    assert not selected(part(0, 100, "ko"), part(1600, 2000, "zh"), gap_ms=1500)
    assert not selected(part(0, 100, "ko"), part(1200, 2000, "und"), part(3200, 3400, "zh"))


def test_use_child_times_within_one_parent_and_across_parents():
    stamp = dict(start_ms=0, end_ms=3700, language="en", spans=[
        part(0, 500, "zh"), part(1750, 2000, "ko")])
    assert switch_gaps({"timestamps": [stamp, part(3700, 4000, "zh")]}) == ([1250, 1700], False)
    assert not selected(stamp, gap_ms=1250)


def test_untimed_children_have_only_outer_boundaries():
    mixed = dict(start_ms=0, end_ms=4000, spans=[{"language": "zh"}, {"language": "ko"}])
    assert switch_gaps({"timestamps": [mixed]}) == ([], True)
    assert not selected(mixed, part(6000, 6500, "ko"))
    assert selected(mixed, part(6000, 6500, "zh"))


def test_overlaps_do_not_create_gaps_or_depend_on_input_order():
    assert not selected(part(0, 3000, "en"), part(100, 500, "zh"), part(3100, 3300, "ko"))
    assert selected(part(0, 2000, "zh"), part(500, 1200, "en"), part(3400, 3800, "en"))
    a, b = part(2000, 2200, "zh"), part(2000, 2300, "en")
    assert not selected(part(0, 200, "zh"), a, b)
    assert not selected(part(0, 200, "zh"), b, a)
    assert not selected(part(0, 500, "zh"), part(100, 500, "en"), part(1700, 1900, "ko"))


def test_legacy_segments_respect_index_and_inherited_prefix():
    row = {"timestamps": [dict(index=3, start_ms=3400, end_ms=3600),
                          dict(index=1, start_ms=0, end_ms=250),
                          dict(index=2, start_ms=1700, end_ms=2200)],
           "output": json.dumps({"segments": [{"source_text": text} for text in
                                 ["<zh><spk1>好", "再见<en>Bye", "<ko><spk2>네"]]})}
    assert switch_gaps(row) == ([1200], True)
    row["timestamps"][1]["index"] = 3
    assert switch_gaps(row) == ([], True)


def test_unknown_or_mixed_boundaries_are_not_guessed():
    mixed = dict(start_ms=1500, end_ms=5200, languages=["zh", "ko"])
    assert not selected(part(0, 200, "en"), mixed)
    mixed["source_text"] = "<zh><spk1>你好<ko><spk2>네"
    assert not selected(mixed)
    assert selected(part(0, 200, "en"), mixed)
    assert not selected(mixed, part(7000, 7500, "ko"))
    assert not selected(part(0, 200, "zh"), dict(start_ms=1500, end_ms=1700, text="<und>...<en>Hi"))
    invalid = dict(start_ms=1500, end_ms=1750, spans=[part(1500, 2300, "ko")])
    assert not selected(part(0, 200, "zh"), invalid)
    assert not selected(part(0, 200, "zh"), {"language": "ko"}, part(3000, 3300, "ko"))


def test_parallel_original_rows_kept_once_in_order(tmp_path):
    src, dst = tmp_path / "multilingual.jsonl", tmp_path / "filtered.jsonl"
    first = {"audios": ["abc.wav"], "timestamps": [
        part(0, 14160, "zh"), part(19520, 23186, "it"), part(25000, 26000, "zh")],
        "synthesis": {"clips": [{"audio": "a.wav"}, {"audio": "b.wav"}]}}
    exact = {"timestamps": [part(0, 200, "zh"), part(1200, 1300, "en")]}
    last = {"audios": ["另一条.wav"], "timestamps": [part(0, 300, "en"), part(1400, 1600, "ja")]}
    rows = [json.dumps(row, ensure_ascii=False).encode() for row in (first, exact, {}, last)]
    original = b"\xef\xbb\xbf" + b"\r\n".join(rows)
    src.write_bytes(original)
    stats = run(src, dst, workers=2)
    assert stats == dict(selected=2, long_switches=3, other=1, uncertain=1, source_pair=1)
    assert dst.read_bytes() == rows[0] + b"\n" + rows[3] + b"\n"
    assert src.read_bytes() == original
