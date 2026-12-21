"""Check waveform identity, source provenance and timestamp projection together."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

FOURTH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]
from fourth_asr.timestamped_source import parse_record
from shorten_codeswitch_gaps import rebuild, run


RATE = 16000
MS = RATE // 1000


def part(start, end, lang):
    word = {"zh": "好", "en": "Yes", "ja": "はい"}[lang]
    return dict(start_ms=start, end_ms=end, language=lang, speaker="spk1",
                text_plain=word, text=f"<{lang}><spk1>{word}")


def record(path, *groups):
    stamps, segments = [], []
    for index, spans in enumerate(groups, 1):
        text = "".join(s["text"] for s in spans)
        origins = [dict(start_ms=s["start_ms"] + 5, end_ms=s["end_ms"] - 5) for s in spans]
        stamps.append(dict(index=index, start_ms=spans[0]["start_ms"], end_ms=spans[-1]["end_ms"],
                           source_text=text, spans=spans, merge_source_units=origins))
        segments.append(dict(source_text=text))
    return dict(audios=[str(path)], timestamps=stamps,
                messages=[dict(role="assistant", content="".join(s["source_text"] for s in segments))],
                output=json.dumps(dict(segments=segments, error=None), ensure_ascii=False))


def process(source, row, workers=1):
    original = (json.dumps(row, ensure_ascii=False) + "\n").encode()
    source.write_bytes(original)
    destination = source.parent / "new_audio"
    output = run(source, destination, workers=workers)
    assert output == source.with_suffix(".shortened.jsonl")
    assert source.read_bytes() == original
    result = json.loads(output.read_bytes())
    assert (result["messages"], result["output"]) == (row["messages"], row["output"])
    wav, = map(Path, result["audios"])
    assert wav.is_relative_to(destination) and wav.suffix == ".wav"
    assert list(destination.rglob("*.wav")) == [wav]
    samples, rate = sf.read(wav, dtype="int16")
    assert rate == RATE
    parse_record(result, len(samples) / MS)
    return result, samples


def times(items):
    return [(s["start_ms"], s["end_ms"]) for s in items]


def test_no_clip_at_threshold_or_across_same_language(tmp_path):
    source, dest = tmp_path / "unchanged.jsonl", tmp_path / "new_audio"
    rows = [record("missing.wav", [part(0, 100, "zh")], [part(2100, 2400, "ja")]),
            record("missing.wav", [part(0, 100, "zh"), part(3200, 3500, "zh")], [part(3600, 3800, "en")])]
    raw = "".join("  " + json.dumps(r, ensure_ascii=False) + "  \n" for r in rows).encode()
    source.write_bytes(raw)
    assert run(source, dest, workers=2).read_bytes() == raw
    assert not list(dest.rglob("*.wav"))


def test_two_cuts_keep_original_flanks_and_same_language_pause(tmp_path):
    path = tmp_path / "语音.wav"
    audio = np.random.default_rng(1).integers(-20000, 20000, 8600 * MS, dtype=np.int16)
    sf.write(path, audio, RATE)
    row = record(path, [part(100, 400, "zh"), part(2900, 3300, "en")],
                 [part(5700, 6000, "en")], [part(8001, 8400, "ja")])
    result, pcm = process(tmp_path / "review.v1.jsonl", row, workers=2)
    expected = np.concatenate([audio[:600*MS], audio[2700*MS:6200*MS], audio[7801*MS:]])
    np.testing.assert_array_equal(pcm, expected)
    np.testing.assert_array_equal(sf.read(path, dtype="int16")[0], audio)
    stamps = result["timestamps"]
    assert times(stamps) == [(100, 1200), (3600, 3900), (4300, 4699)]
    spans = [(100, 400), (800, 1200), (3600, 3900), (4300, 4699)]
    assert times(c for s in stamps for c in s["spans"]) == spans
    assert times(c for s in stamps for c in s["merge_source_units"]) == [(a+5, b-5) for a, b in spans]


def test_rebuild_uses_donor_crops_and_preserves_short_gap(tmp_path):
    rng = np.random.default_rng(2)
    clips, crops, groups = [], [], []
    position = 0
    for i, (lang, gap, length, offset) in enumerate([("zh", 0, 400, 0), ("en", 2600, 600, 70),
                                                   ("ja", 125, 300, 0)]):
        donor = tmp_path / f"{lang}.wav"
        data = rng.integers(-20000, 20000, (length + 2 * offset) * MS, dtype=np.int16)
        sf.write(donor, data, RATE)
        crops.append(data[offset*MS:(offset+length)*MS])
        position += gap
        groups.append([part(position, position + length, lang)])
        clips.append(dict(audio=str(donor), source_rate=RATE, source_frames=len(data), source_offset=i,
                          source_usage="partial" if offset else "full", source_start_frame=offset*MS,
                          source_end_frame=(offset+length)*MS, start_frame=position*MS,
                          end_frame=(position+length)*MS, gap_before_ms=gap))
        position += length
    row = record(tmp_path / "missing_mix.wav", *groups)
    row["synthesis"] = dict(sample_rate=RATE, languages=["zh", "en", "ja"], clips=clips)
    results = []
    for workers in (1, 2):
        folder = tmp_path / str(workers)
        folder.mkdir()
        result, pcm = process(folder / "mixed.jsonl", row, workers)
        new_clips = result["synthesis"]["clips"]
        gap = new_clips[1]["gap_before_ms"]
        assert 200 <= gap <= 400
        intervals = [(0, 400), (400+gap, 1000+gap), (1125+gap, 1425+gap)]
        assert times(result["timestamps"]) == intervals
        assert times(s["spans"][0] for s in result["timestamps"]) == intervals
        assert times(s["merge_source_units"][0] for s in result["timestamps"]) == [
            (a+5, b-5) for a, b in intervals]
        assert len(new_clips) == 3
        for old, new, (a, b), pause in zip(clips, new_clips, intervals, [0, gap, 125]):
            assert new == dict(old, start_frame=a*MS, end_frame=b*MS, gap_before_ms=pause)
        expected = np.concatenate([crops[0], np.zeros(round(gap*MS)), crops[1], np.zeros(125*MS), crops[2]])
        np.testing.assert_array_equal(pcm, expected)
        results.append(new_clips)
    assert results[0] == results[1]


def test_rebuild_shortens_gap_inside_full_donor_audio(tmp_path):
    # No inserted silence. The first donor's tail and second donor's lead total 2500 ms.
    row = record(tmp_path / "absent.wav", [part(0, 400, "zh")], [part(2900, 3300, "en")])
    rng = np.random.default_rng(3)
    clips, donors = [], []
    for lang, start, stop in [("zh", 0, 1800), ("en", 1800, 3300)]:
        path = tmp_path / f"{lang}.wav"
        samples = rng.integers(-20000, 20000, (stop-start)*MS, dtype=np.int16)
        sf.write(path, samples, RATE)
        donors.append(samples)
        clips.append(dict(audio=str(path), source_rate=RATE, source_frames=len(samples),
                          source_usage="full", source_start_frame=0, source_end_frame=len(samples),
                          start_frame=start*MS, end_frame=stop*MS, gap_before_ms=0))
    row["synthesis"] = dict(sample_rate=RATE, languages=["zh", "en"], clips=clips)
    result, pcm = process(tmp_path / "mixed.jsonl", row)
    gap = result["timestamps"][1]["start_ms"] - 400
    assert 200 <= gap <= 400
    assert len(pcm) == (800+gap)*MS
    np.testing.assert_array_equal(pcm[:400*MS], donors[0][:400*MS])
    np.testing.assert_array_equal(pcm[-400*MS:], donors[1][-400*MS:])
    previous = 0
    for donor, clip in zip(donors, result["synthesis"]["clips"], strict=True):
        a, b = clip["start_frame"], clip["end_frame"]
        assert a - previous == clip["gap_before_ms"] * MS
        assert clip["source_usage"] == "partial"
        np.testing.assert_array_equal(pcm[a:b], donor[clip["source_start_frame"]:clip["source_end_frame"]])
        previous = b
    assert previous == len(pcm)


def test_missing_donor_uses_mix_and_reports_fallback_and_failure(tmp_path):
    path = tmp_path / "mix.wav"
    sf.write(path, np.zeros(3000 * MS, np.int16), RATE)
    row = record(path.name, [part(0, 300, "zh")], [part(2600, 3000, "ja")])
    row["synthesis"] = dict(sample_rate=RATE, clips=[
        dict(audio="one.wav", start_frame=0, end_frame=300*MS),
        dict(audio="two.wav", start_frame=2600*MS, end_frame=3000*MS)])
    source = tmp_path / "both.jsonl"
    lost = dict(row, audios=["missing.wav"])
    source.write_text(json.dumps(row) + "\n" + json.dumps(lost), encoding="utf-8")
    result = run(source, tmp_path / "out", workers=1)
    first, second = map(json.loads, result.read_bytes().splitlines())
    assert second == lost
    assert times(first["timestamps"]) == [(0, 300), (700, 1100)]
    assert first["synthesis"]["clips"][1]["gap_before_ms"] == 400
    notes = list(map(json.loads, result.with_suffix(".issues.jsonl").read_bytes().splitlines()))
    assert [(n["line"], n["reason"]) for n in notes] == [(1, "fallback"), (2, "failed")]
    with pytest.raises(FileExistsError):
        run(source, tmp_path / "out", workers=1)


def test_partial_stereo_donor_at_other_rate_and_two_language_switches(tmp_path):
    # Same donor used on both sides of an insert. Do not collapse repeated paths.
    resample_poly = pytest.importorskip("scipy.signal").resample_poly

    rate = 24000
    signal = np.random.default_rng(7).integers(-10000, 10000, (rate, 2), dtype=np.int16)
    sf.write(tmp_path / "voice.wav", signal, rate)
    sf.write(tmp_path / "other.wav", np.zeros(500 * MS, np.int16), RATE)
    row = record("unused.wav", [part(0, 500, "zh")], [part(2700, 3200, "ja")], [part(5500, 6000, "zh")])
    clips = []
    for path, start, original_start, sr in (("voice.wav", 0, 0, rate), ("other.wav", 2700, 0, RATE),
                                             ("voice.wav", 5500, 12000, rate)):
        clips.append(dict(audio=path, start_frame=start * MS, end_frame=(start+500)*MS,
                          source_start_frame=original_start, source_end_frame=original_start+sr//2,
                          source_rate=sr, whole_source_used=True))
    row["synthesis"] = dict(sample_rate=RATE, clips=clips)
    new, pcm = process(tmp_path / "aba.jsonl", row)
    assert [c["audio"] for c in new["synthesis"]["clips"]] == ["voice.wav", "other.wav", "voice.wav"]
    for i, original in ((0, signal[:12000]), (2, signal[12000:])):
        clip = new["synthesis"]["clips"][i]
        expected = resample_poly(original.mean(axis=1, dtype=np.float32), 2, 3)
        np.testing.assert_allclose(pcm[clip["start_frame"]:clip["end_frame"]], expected, atol=1)
    assert all(200 <= clip["gap_before_ms"] <= 400 for clip in new["synthesis"]["clips"][1:])


def test_rebuild_resampled_source_after_odd_frame_trim(tmp_path):
    pytest.importorskip("scipy.signal")
    row = record("unused.wav", [part(0, 400.0625, "zh")], [part(2999.9375, 3500, "en")])
    clips = []
    for i in range(2):
        path = tmp_path / f"source{i}.wav"
        data = np.random.default_rng(i).integers(-1000, 1000, 16000, dtype=np.int16)
        sf.write(path, data, 8000)
        clips.append(dict(audio=str(path), start_frame=i*32000, end_frame=(i+1)*32000,
                          source_start_frame=0, source_end_frame=16000, source_rate=8000))
    row["synthesis"] = dict(sample_rate=RATE, clips=clips)
    new, pcm = process(tmp_path / "upsample.jsonl", row)
    regenerated, rate = rebuild(new["synthesis"], tmp_path)
    assert rate == RATE
    np.testing.assert_allclose(regenerated * 32768, pcm, atol=1)


def test_path_only_provenance_falls_back_to_finished_mix(tmp_path):
    mix = tmp_path / "recording.wav"
    sf.write(mix, np.zeros(3000*MS), RATE)
    row = record(str(mix), [part(20, 300, "zh")], [part(2600, 2800, "ja")])
    row["synthesis"] = {"clips": [{"audio": "missing-a.wav"}, {"audio": "missing-b.wav"}]}
    new, pcm = process(tmp_path / "old.jsonl", row)
    assert len(pcm) == 1100*MS
    assert new["original_synthesis"] == row["synthesis"]
    assert "synthesis" not in new


def test_bad_json_never_publishes_partial_results(tmp_path):
    path = tmp_path / "original.wav"
    sf.write(path, np.zeros(3000 * MS), RATE)
    row = record(path.name, [part(0, 500, "zh")], [part(2600, 2800, "ja")])
    src, dest = tmp_path / "data.jsonl", tmp_path / "out"
    src.write_text(json.dumps(row) + "\n{}{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="第 2 行"):
        run(src, dest, workers=1)
    assert not src.with_suffix(".shortened.jsonl").exists()
    assert not list(dest.rglob("*.wav"))
