"""Test annotated head/tail windows with generated local audio and a blind ASR stub."""
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edge_asr.windows import evaluate, prepare


def stamp(start, end, text="<zh><spk1>我们今天出发", **other):
    return dict(start_ms=start, end_ms=end, text=text, **other)


def sample(root, stamps, *, entry=None, path="mix.wav", pad=240):
    return prepare(7, dict(audios=[path], timestamps=stamps), entry, root, 3000, pad)


def test_outer_anchors_and_unannotated_margins(tmp_path):
    x = np.zeros((13000 * 16, 2), dtype=np.float32)
    x[500*16:520*16] = [0.5, -0.5]  # stereo pulse outside ASR crop, silent in mono
    x[3100*16:10300*16] = 0.25
    sf.write(tmp_path / "mix.wav", x, 16000)
    inner = stamp(3200, 10200)
    head, tail = sample(tmp_path, [stamp(3100, 10300, spans=[inner])])["edges"]
    assert (head["side"], head["anchor_ms"], head["gap_ms"]) == ("head", 3100, 3100)
    assert (tail["side"], tail["anchor_ms"], tail["gap_ms"]) == ("tail", 10300, 2700)
    assert (head["start_ms"], head["end_ms"]) == (2860, 6100)
    assert (tail["start_ms"], tail["end_ms"]) == (7300, 10540)
    assert head["pad_observed_ms"] == 3100 and head["pad_peak_dbfs"] == pytest.approx(-6.02)
    assert tail["pad_observed_ms"] == 2700 and tail["pad_peak_dbfs"] <= -100
    for edge in (head, tail):
        assert edge["track"] == "source" and edge["partial_ref"]
        assert edge["ref"] == "我们今天出发"
        assert edge["wav"].shape == (3240 * 16,) and edge["wav"].dtype == np.float32
        assert np.count_nonzero(edge["wav"]) == 3000 * 16


def test_only_five_seconds_near_each_anchor_are_measured(tmp_path, monkeypatch):
    x = np.zeros(26 * 16000)
    x[:3*16000] = x[24*16000:] = 0.5
    x[8*16000:19*16000] = 0.25
    sf.write(tmp_path / "mix.wav", x, 16000)
    reads = []
    read = sf.SoundFile.read

    def trace(stream, frames, **kwargs):
        reads.append((stream.tell(), frames))
        return read(stream, frames, **kwargs)

    monkeypatch.setattr(sf.SoundFile, "read", trace)
    head, tail = sample(tmp_path, [stamp(8000, 19000)])["edges"]
    assert reads == [(3*16000, 8*16000), (16*16000, 8*16000)]
    assert (head["gap_ms"], tail["gap_ms"]) == (8000, 7000)
    for e in (head, tail):
        assert e["pad_observed_ms"] == 5000 and e["pad_peak_dbfs"] <= -100


@pytest.mark.parametrize("dry", ["good", "missing", "bad_clock", "nan"])
def test_only_prefer_valid_time_matched_dry_audio(tmp_path, dry):
    sf.write(tmp_path / "mix.wav", np.full(32000, 0.5), 16000)
    dry_path = tmp_path / "dry.wav"
    if dry != "missing":
        data = np.full(48000 if dry != "bad_clock" else 47975, np.nan if dry == "nan" else 0.25)
        sf.write(dry_path, data, 24000, subtype="FLOAT")
    entry = dict(timestamped_line=7, grade="C", original_line=81,
                 background_audio="mix.wav", clean_audio="dry.wav")
    result = sample(tmp_path, [stamp(0, 2000)], entry=entry)
    assert (result["audio"], result["grade"], result["original_line"]) == ("mix.wav", "C", 81)
    for edge in result["edges"]:
        assert edge["track"] == ("clean" if dry == "good" else "mix")
        assert bool(edge["warning"]) == (dry != "good")
        assert len(edge["wav"]) == 32000
        assert edge["wav"].mean() == pytest.approx(0.25 if dry == "good" else 0.5, abs=1e-4)
        assert edge["gap_ms"] == 0 and "pad_peak_dbfs" not in edge
    with pytest.raises(ValueError, match="provenance"):
        sample(tmp_path, [stamp(0, 2000)], entry=dict(entry, timestamped_line=8))


@pytest.mark.parametrize("tag,lang,spk", [
    ("<en><spk2>", "en", "spk2"),
    ("<zh><spk2>", "zh", "spk2"),
    ("<en><spk1>", "en", "spk1"),
])
def test_even_short_crops_stop_at_language_or_speaker_change(tmp_path, tag, lang, spk):
    sf.write(tmp_path / "mix.wav", np.repeat([0.25, 0.5], 16000), 16000)
    spans = [stamp(0, 1000), stamp(1000, 2000, tag+" now")]
    left, right = sample(tmp_path, [stamp(0, 2000, spans=spans)])["edges"]
    assert (left["ref"], left["lang"], left["speaker"]) == ("我们今天出发", "zh", "spk1")
    assert (right["ref"], right["lang"], right["speaker"]) == (" now", lang, spk)
    assert left["end_ms"] == right["start_ms"] == 1000
    assert np.all(left["wav"] == 0.25) and np.all(right["wav"] == 0.5)


def test_complete_inner_phrase_boundaries_and_index_order(tmp_path):
    sf.write(tmp_path / "mix.wav", np.full(16000*7, 0.25), 16000)
    parts = [stamp(0, 1600, "我们今天", index=1), stamp(1600, 5300, "去北京", index=2),
             stamp(5300, 7000, "或者明天。", index=3)]
    head, tail = sample(tmp_path, parts[::-1])["edges"]
    assert (head["ref"], head["first"], head["end_ms"]) == ("我们今天", 1, 1600)
    assert (tail["ref"], tail["last"], tail["start_ms"]) == ("或者明天。", 3, 5300)
    assert not head["partial_ref"] and not tail["partial_ref"]


def test_one_short_crop_per_recording_but_independent_edge_decisions(tmp_path):
    sf.write(tmp_path / "mix.wav", np.full(16000*2, 0.25), 16000)
    rows = [sample(tmp_path, [stamp(100, 1900)]) for _ in range(2)]

    class Model:
        def transcribe(self, clips):
            assert [len(x) for x in clips] == [32000, 32000]
            return [("Chinese", "们今天出发"), RuntimeError("test failure")]

    first, second = evaluate(Model(), rows)
    assert first["clips"] == second["clips"] == 1
    head, tail = first["edges"]
    assert (head["category"], head["missing"], tail["category"]) == ("suspect", "我", "consistent")
    assert all(e["category"] == "error" and "test failure" in e["reason"] for e in second["edges"])
    assert all("wav" not in e for row in rows for e in row["edges"])


def test_silent_unreadable_or_invalid_rows_are_not_sent_to_asr(tmp_path):
    sf.write(tmp_path / "mix.wav", np.zeros(32000), 16000)
    rows = [sample(tmp_path, [stamp(0, 2000)]), sample(tmp_path, [stamp(0, 2000)], path="absent.wav"),
            sample(tmp_path, []), sample(tmp_path, [stamp(30, 20)]),
            sample(tmp_path, [stamp(2200, 4000)]), sample(tmp_path, [stamp(0, 40)], pad=0)]
    evaluate(None, rows)
    for i, row in enumerate(rows):
        assert row["clips"] == 0 and len(row["edges"]) == 2
        for e in row["edges"]:
            assert e["category"] == ("error" if i else "uncertain")
            assert e["reason"]
