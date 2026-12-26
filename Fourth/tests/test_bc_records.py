"""Check restored B/C records against Fourth's actual span-first 1s recast."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]
from bc_realign.records import extract, rebuild, untimed_source
from fourth_asr.protocol import SPK_CHANGE
from fourth_asr.timestamped_source import parse_record
from recast_1s import recast_record
from recast_terms_1s import term_record


def phrase(text, start, end, **extra):
    return dict(text=text, start_ms=start, end_ms=end, **extra)


def child(text, start, end, lang="zh", speaker="spk1", **extra):
    return dict(text_plain=text, start_ms=start, end_ms=end, language=lang, speaker=speaker, **extra)


def recording(text, *children):
    stamp = dict(index=1, start_ms=0, end_ms=5000, source_text=text, spans=list(children),
                 merge_source_units=[dict(index=1, start_ms=0, end_ms=5000)], duration_ms=5000,
                 words=[dict(start_ms=0, end_ms=1)], retained=17)
    return dict(audios=["clean.wav"], messages=[dict(role="assistant", content=text)],
                output=json.dumps(dict(segments=[dict(source_text=text, action="DIRECT")])),
                _bc_audio=dict(original_line=19, background_audio="mixed.wav"), timestamps=[stamp],
                duration_s=5.0, unrelated={"source": "meeting"})


def make_audio(root):
    with wave.open(str(root / "clean.wav"), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(5 * 16000 * 2))
    return SimpleNamespace(tail_policy="keep", number_format="normalized", continuation_gap_ms=None,
                           language="zh")


def test_zh_ru_zh_with_multiple_switches_and_digits_recasts(tmp_path):
    text = "<zh><spk1>还有23个。<ru><spk2>Привет,  мир! <zh><spk1>再见。"
    row = recording(text, child("还有23个。", 40, 1220, alignment_text="还有二十三个。"),
                    child("Привет,  мир! ", 1420, 3480, "ru", "spk2"), child("再见。", 3650, 4990))
    row["messages"][0].update(content="[40ms]" + text, content_original=text)
    before = deepcopy(row)
    units = extract(row)
    assert units == [
        dict(text="还有23个。", lang="zh", speaker="spk1", start_ms=40, end_ms=1220,
             alignment_text="还有二十三个。"),
        dict(text="Привет,  мир! ", lang="ru", speaker="spk2", start_ms=1420, end_ms=3480),
        dict(text="再见。", lang="zh", speaker="spk1", start_ms=3650, end_ms=4990),
    ]
    groups = [[phrase("还有23个。", 50, 920)],
              [phrase("Привет,", 1050, 1970), phrase("  мир! ", 2070, 2750)],
              [phrase("再见。", 3110, 4410)]]
    out = rebuild(row, units, groups)
    assert row == before
    for field in ("audios", "messages", "output", "_bc_audio", "unrelated"):
        assert out[field] == row[field]
    stamp, = out["timestamps"]
    assert (stamp["start_ms"], stamp["end_ms"], stamp["duration_ms"]) == (50, 4410, 4360)
    assert "merge_source_units" not in stamp and "words" not in stamp and stamp["retained"] == 17
    assert stamp["speakers"] == ["spk1", "spk2"] and "speaker" not in stamp
    assert stamp["languages"] == ["zh", "ru"] and "language" not in stamp
    assert stamp["spans"][0]["alignment_text"] == "还有二十三个。"
    assert [u.text for u in parse_record(out, 5000, release_on="timed-span")] == [
        "还有23个。", "Привет,", "  мир! ", "再见。"]
    sidecar = {}
    train, stats, _ = recast_record(out, tmp_path, make_audio(tmp_path), sidecar=sidecar)
    assert stats["timed_spans"] == 4 and stats["speaker_change_markers"] == 2
    assert sidecar["languages"] == ["ru", "zh"]
    body = "".join(m["content"] for m in train["messages"] if m["role"] == "assistant")
    assert "还有23个。" in body and body.count(SPK_CHANGE) == 2


def test_separator_spans_are_kept_on_the_correct_side_of_switch():
    row = recording("<en><spk1>Hello  world! <spk2>Hi!",
                    child("Hello", 10, 740, "en"), child("  ", 740, 780, "en"),
                    child("world!", 790, 1120, "en"), child(" ", 1120, 1160, "en"),
                    child("Hi!", 1220, 1650, "en", "spk2"))
    units = extract(row)
    assert [u["text"] for u in units] == ["Hello", "  world! ", "Hi!"]
    rebuilt = rebuild(row, units, [[u] for u in units])
    assert extract(rebuilt) == units


def test_wrapped_assistant_uses_training_layout_without_editing_source(tmp_path):
    row = recording("<en><spk1>Hello\n<en><spk1>world!")
    row["timestamps"] = [phrase("Hello", 25, 870), phrase("world!", 1090, 1760)]
    row["output"] = dict(segments=[dict(source_text="Hello"), dict(source_text="world!")])
    units = extract(row)
    assert [u["text"] for u in units] == ["Hello", " world!"]
    out = rebuild(row, units, [[u] for u in units])
    assert out["messages"] == row["messages"]
    _, stats, _ = recast_record(out, tmp_path, make_audio(tmp_path))
    assert stats["timed_spans"] == 2


def test_split_reading_is_never_sliced_at_display_offsets():
    row = recording("<zh><spk1>温度23度。", child("温度23度。", 10, 3400, alignment_text="温度二十三度。"))
    row["output"] = json.dumps(dict(segments=[dict(source_text="温度23度。", start_ms=0,
                                                  end_ms=5000, spans=row["timestamps"][0]["spans"])]))
    units = extract(row)
    out = rebuild(row, units, [[phrase("温度", 25, 850), phrase("23度。", 910, 2850)]])
    stamp, = out["timestamps"]
    assert stamp["alignment_text"] == "温度二十三度。"
    assert all("alignment_text" not in s for s in stamp["spans"])
    segment, = json.loads(out["output"])["segments"]
    assert segment["end_ms"] == 2850 and segment["spans"] == stamp["spans"]


def test_index_order_and_inherited_tags_keep_original_language_code():
    row = recording("<zh-CN><spk1>甲乙")
    row["timestamps"] = [dict(index=2, start_ms=605, end_ms=950, spans=None),
                         dict(index=1, start_ms=4.9, end_ms=501.1, spans=[])]
    row["output"] = dict(segments=[dict(source_text="甲", start_ms=5, end_ms=501),
                                   dict(source_text="乙", start_ms=605, end_ms=950)])
    units = extract(row)
    assert [(u["text"], u["lang"], u["start_ms"]) for u in units] == [("甲", "zh", 5), ("乙", "zh", 605)]
    out = rebuild(row, units, [[phrase("甲", 25, 740)], [phrase("乙", 610, 725)]])
    assert [p["end_ms"] for p in out["output"]["segments"]] == [740, 725]
    assert [s["spans"][0]["language"] for s in out["timestamps"]] == ["zh-CN", "zh-CN"]
    assert row["output"]["segments"][0]["end_ms"] == 501


@pytest.mark.parametrize("new", [True, False])
def test_single_speaker_tts_restores_spaces_from_sentence(tmp_path, new):
    fields = (dict(term="P2", text="测试 P2。", split_text="测试\nP2。") if new
              else dict(术语="P2", 句子="测试 P2。", text="测试\nP2。"))
    row = dict(audio="clean.wav", timestamps=[phrase("测试", 10, 1000), phrase("P2。", 1050, 1950)],
               **fields)
    units = extract(row)
    assert [u["text"] for u in units] == ["测试", " P2。"]
    out = rebuild(row, units, [[phrase("测试", 25, 980)], [phrase(" P2。", 1125, 1825)]])
    assert extract(out) == [dict(u, start_ms=a, end_ms=b) for u, (a, b) in
                            zip(units, [(25, 980), (1125, 1825)])]
    if not new:
        _, stats, _ = term_record(out, tmp_path, make_audio(tmp_path), sidecar={})
        assert stats["timed_spans"] == 2


def test_single_speaker_tts_uses_explicit_child_language():
    row = dict(audio="clean.wav", term="hello", text="hello world!",
               timestamps=[phrase("hello world!", 1, 1500, spans=[child("hello world!", 5, 1420, "en")])])
    units = extract(row)
    assert units[0]["lang"] == "en"
    assert extract(rebuild(row, units, [[units[0]]])) == units
    with pytest.raises(ValueError):
        extract(dict(row, language="zh"))


@pytest.mark.parametrize("row", [
    recording("<zh><spk1>甲<ru>Да."),
    recording("<zh><spk1>甲", child("甲", 0, 100, "en")),
    recording("<zh><spk1>甲", child("乙", 0, 100)),
    recording("<zh><spk1>甲", child("甲", 0, 100, speaker="spk2")),
    recording("<zh><spk1>甲", child("甲", 0, 5100)),
    recording("<zh>甲"),
    dict(audio="x", timestamps=[phrase("甲", 1, 2)]),
    dict(audio="x", 术语="甲", 句子="甲", timestamps=[phrase("乙", 1, 2)]),
    dict(audio="x", 术语="甲", 句子="甲", timestamps=[phrase("甲", 1, 2, speaker="spk2")]),
])
def test_ambiguous_or_conflicting_source_rejected(row):
    with pytest.raises(ValueError):
        extract(row)


@pytest.mark.parametrize("groups", [
    [], [[]], [[phrase("甲乙。", 10, 500)]], [[phrase("甲 乙。", 120, 95)]],
    [[phrase("甲 ", 120, 870), phrase("乙。", 50, 95)]],
    [[phrase("甲 ", 10, 800), phrase("乙。", 750, 920)]], [[phrase("甲 乙。", 0, 5010)]],
])
def test_rebuild_rejects_text_and_timing_damage(groups):
    row = recording("<zh><spk1>甲 乙。")
    with pytest.raises(ValueError):
        rebuild(row, extract(row), groups)


def test_mixed_parent_cannot_override_speaker_or_language():
    row = recording("<zh><spk1>甲<ru><spk2>Да.", child("甲", 0, 100), child("Да.", 60, 140, "ru", "spk2"))
    units = extract(row)
    with pytest.raises(ValueError, match="units differ"):
        rebuild(row, [dict(units[0], speaker="spk2"), units[1]], [[u] for u in units])
    row["timestamps"][0]["language"] = "en"
    with pytest.raises(ValueError, match="conflicting language"):
        extract(row)


def test_untimed_search_uses_one_window_and_only_publishes_measured_phrases():
    row = recording("<zh><spk1>今天有23人。", child("今天", 910, 420),
                    child("有23人。", 1250, 5100, alignment_text="有二十三人。"))
    before = deepcopy(row)
    with pytest.raises(ValueError):
        extract(row)
    source = untimed_source(row, 5000)
    units = extract(source)
    assert [(u["text"], u["start_ms"], u["end_ms"]) for u in units] == [
        ("今天", 0, 5000), ("有23人。", 0, 5000)]
    assert units[1]["alignment_text"] == "有二十三人。"
    groups = [[phrase("今天", 130, 700)], [phrase("有", 780, 1140), phrase("23人。", 1170, 1880)]]
    rebuilt = rebuild(source, units, groups)
    assert row == before
    for key in row.keys() - {"timestamps"}:
        assert source[key] == rebuilt[key] == row[key]
    parent, = parse_record(rebuilt, 5000)
    assert (parent.start_ms, parent.end_ms) == (130, 1880)
    assert [(s.start_ms, s.end_ms) for s in parent.children] == [(130, 700), (780, 1140), (1170, 1880)]


def test_untimed_uses_measured_duration_and_preserves_reference_index_order():
    row = recording("<zh><spk1>甲乙")
    del row["duration_s"]
    row["output"] = dict(segments=[dict(source_text="甲"), dict(source_text="乙")])
    row["timestamps"] = [dict(index=2, start_ms=2000, end_ms=5000), dict(index=1, start_ms=0, end_ms=1000)]
    assert extract(row)[1]["end_ms"] == 5000
    source = untimed_source(row, 3500)
    assert [(u["text"], u["start_ms"], u["end_ms"]) for u in extract(source)] == [
        ("甲", 0, 3500), ("乙", 0, 3500)]
    with pytest.raises(ValueError, match="valid timing"):
        untimed_source(row, 5000)
    row["timestamps"][0]["index"] = 1
    with pytest.raises(ValueError, match="indices"):
        untimed_source(row, 3500)


@pytest.mark.parametrize("row", [
    recording("<zh><spk1>甲<ru>Да.", child("甲", 1, 0), child("Да.", 100, 200, "ru")),
    recording("<zh-CN><spk1>甲<zh-TW>乙", child("甲", 1, 0, "zh-CN"), child("乙", 100, 200, "zh-TW")),
    recording("<zh><spk1>甲<spk2>乙", child("甲", 1, 0), child("乙", 100, 200, speaker="spk2")),
    recording("<zh><spk1>甲", child("乙", 1, 0)),
    recording("<zh><spk1>甲", child("甲", 1, 0, speaker="spk2")),
    recording("<zh><spk1>甲", "bad span"),
    dict(recording("<zh><spk1>甲"), timestamps=[]),
    dict(recording("<zh><spk1>甲"), timestamps=[None]),
    {}, None,
])
def test_untimed_search_cannot_hide_text_order_or_attribution_errors(row):
    with pytest.raises(ValueError):
        untimed_source(row, 5000)


@pytest.mark.parametrize("duration", [0, -1, 90001, True, float("nan"), None])
def test_untimed_rejects_invalid_or_over_budget_audio(duration):
    row = recording("<zh><spk1>甲", child("甲", 10, 0))
    with pytest.raises(ValueError):
        untimed_source(row, duration)
