"""Exercise source identity, acoustic order and real Fourth SFT compatibility."""
from collections import Counter
import json
from itertools import groupby
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import soundfile as sf

FOURTH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]
from fourth_asr.interleave_audio import load_source, render_sample
from fourth_asr.interleave_plan import origin_key, plan_blocks
from fourth_asr.protocol import SPK_CHANGE, get_protocol
from fourth_asr.timestamped_source import parse_record, synthesis_boundaries
from build_sft import prepare_record
from interleave_timestamped import build, jobs_for


def make_source(path, lang, count, amplitude, *, split=1000, rate=16000):
    # Two independently timed words per segment; each segment has its own audible level.
    segments, stamps, levels = [], [], []
    for i in range(count):
        start, end = i * split, (i + 1) * split
        words = {"zh": (f"甲{i}", "好。"), "en": (f" Word{i}", " ends."),
                 "ko": (f" 항목{i}", "입니다.")}[lang]
        prefix = f"<{lang}><spk1>"
        text = prefix + "".join(words)
        mid = start + split // 2
        spans = [dict(start_ms=a, end_ms=b, text_plain=word, language=lang, speaker="spk1")
                 for a, b, word in [(start, mid, words[0]), (mid, end, words[1])]]
        segments.append(dict(source_text=text))
        stamps.append(dict(index=i+1, start_ms=start, end_ms=end, text=text, spans=spans))
        levels.append(np.full(split * rate // 1000, amplitude + i * 100, dtype=np.int16))
    sf.write(path, np.concatenate(levels), rate, subtype="PCM_16")
    return {"audios": [str(path)],
            "messages": [{"role": "user", "content": "<audio>"},
                         {"role": "assistant", "content": "".join(s["source_text"] for s in segments)}],
            "output": json.dumps({"segments": segments, "error": None}, ensure_ascii=False),
            "timestamps": stamps}


@pytest.mark.parametrize(("first", "sibling"), [
    ("fcLLbVhlcXg#01-26-56_5066.53_5094.76.wav", "fcLLbVhlcXg#00-01-02_60.1_74.5.wav"),
    ("BV1gt411u7BX_4713.88_4733.6.wav", "acoustic_BV1gt411u7BX_5100.2_5105.3.wav"),
    ("9qa8lvPk_nI_1361.96_1370.51.wav", "9qa8lvPk_nI_611.31_654.75.wav"),
    ("剧_S02E07.NF__s000056__0001500273_0001507735.wav",
     "剧_S02E07.NF__s000077__0001900000_0001900456.wav"),
    ("6_DYybtDvCQ_59.97_63.18.aug_6582bb32702c4ef4126829c0.wav",
     "6_DYybtDvCQ_3157.43_3167.42.aug_100990179849430121398480.wav"),
    ("R1019_M1977_10.wav", "R1019_M1977_012.wav"),
    ("063a5a71-a679-11f1-a7f1-a83759a87773-1031095448_0_13884560280415195776_00084.wav",
     "063a5a71-a679-11f1-a7f1-a83759a87773-1031095448_0_13884560280415195776_00085.wav"),
])
def test_recording_family_ignores_slice_and_variant(first, sibling):
    key = origin_key(Path("corpus/1/audios") / first)
    assert key is not None
    assert origin_key(Path("corpus/2/audios") / sibling) == key


def test_distinct_case_sensitive_video_ids_and_ambiguous_serial():
    assert origin_key("9qa8lvPk_nI_10.0_20.0.wav") != origin_key("9Qa8lvPk_nI_10.0_20.0.wav")
    assert origin_key("unknown_2024_13.wav") is None


def test_default_plan_prioritizes_bilingual_examples():
    expected = {1: 450, 2: 14100, 3: 450}
    quotas, jobs = jobs_for(15000, [1, 2, 3], random.Random(17))
    assert quotas == expected
    assert Counter(jobs) == expected


def test_return_to_original_voice_and_recast(tmp_path):
    zh = tmp_path / "BV1gt411u7BX_0.0_4.0.wav"
    en = tmp_path / "fcLLbVhlcXg_0.0_4.0.wav"
    a = load_source(make_source(zh, "zh", 4, 1000), zh, "zh")
    b = load_source(make_source(en, "en", 4, -2000), en, "en")
    plan = [(0, 0, 1), (1, 1, 2), (0, 2, 3), (1, 3, 4)]
    dest = tmp_path / "interleaved.wav"
    row = render_sample([a, b], plan, [0, 150, 0, 0], dest)
    pcm, rate = sf.read(dest, dtype="int16")
    assert rate == 16000 and pcm.shape == (round(4.15 * rate),)
    assert list(pcm[[8000, 16800, 26000, 42000, 58000]]) == [1000, 0, -1900, 1200, -1700]
    assert [t["index"] for t in row["timestamps"]] == [1, 2, 3, 4]
    units = parse_record(row, len(pcm) * 1000 / rate)
    assert [(u.start_ms, u.end_ms) for u in units] == [(0,1000), (1150,2150), (2150,3150), (3150,4150)]
    assert [u.text.strip() for u in units] == ["甲0好。", "Word1 ends.", "甲2好。", "Word3 ends."]
    assert [u.spans[0][0] for u in units] == ["zh", "en", "zh", "en"]
    first, second, first_again, second_again = (u.spans[0][1] for u in units)
    assert (first, second) == (first_again, second_again) and first != second
    assert [(c.start_ms, c.end_ms) for c in units[1].children] == [(1150,1650), (1650,2150)]
    assert synthesis_boundaries(row, units, Counter()) == {1, 2, 3}
    data, _ = prepare_record(row, tmp_path, [1000], "normalized", "merged-unit",
                             protocol=get_protocol("speaker"), short_ms=300)
    training = json.loads(data[1000][0])
    assert len(training["audios"]) == 5
    assert sum(m["content"].count(SPK_CHANGE) for m in training["messages"]
               if m["role"] == "assistant") == 3


def test_annotated_language_must_agree_with_source(tmp_path):
    wav = tmp_path / "mono.wav"
    row = make_source(wav, "en", 4, 1900)
    row["timestamps"][2]["spans"][1]["language"] = "ko"
    with pytest.raises(ValueError):
        load_source(row, wav, "en")


def test_scheduler_revisits_and_consumes_forward(tmp_path):
    sources = []
    for i, (lang, name) in enumerate([("zh","BV1gt411u7BX"), ("en","fcLLbVhlcXg"), ("ko","on_aD_ZyLXA")]):
        wav = tmp_path / (name + "_0.0_12.0.wav")
        sources.append(load_source(make_source(wav, lang, 12, 1000+i*100), wav, lang))
    plan = plan_blocks(sources, random.Random(21))
    ids = [idx for idx, _, _ in plan]
    assert set(ids) == {0,1,2}
    runs = [idx for idx, _ in groupby(ids)]
    assert len(runs) > len(set(runs)), "the plan must return to at least one earlier source"
    for idx in set(ids):
        cuts = [(lo, hi) for who, lo, hi in plan if who == idx]
        assert all(0 <= lo < hi <= len(sources[idx].units) for lo, hi in cuts)
        assert all(prev_end <= next_start for (_, prev_end), (next_start, _) in zip(cuts, cuts[1:]))


def test_dominant_indivisible_middle_cannot_count_as_interleaving(tmp_path):
    a_path, b_path = tmp_path / "voice_a.wav", tmp_path / "voice_b.wav"
    a = load_source(make_source(a_path, "zh", 2, 2000), a_path, "zh")
    b = load_source(make_source(b_path, "zh", 1, -2000, split=80000), b_path, "zh")
    with pytest.raises(ValueError):
        plan_blocks([a, b], random.Random(7))


def test_bilingual_plan_rejects_single_foreign_insertion(tmp_path):
    a_path, b_path = tmp_path / "voice_a.wav", tmp_path / "voice_b.wav"
    a = load_source(make_source(a_path, "zh", 2, 2000), a_path, "zh")
    b = load_source(make_source(b_path, "en", 1, -2000), b_path, "en")
    with pytest.raises(ValueError):
        plan_blocks([a, b], random.Random(7))


def test_bilingual_plan_stops_before_same_language_tail(tmp_path):
    sources = []
    for i, (lang, count) in enumerate([("zh", 24), ("en", 2), ("zh", 24)]):
        wav = tmp_path / f"voice_{i}.wav"
        sources.append(load_source(make_source(wav, lang, count, 1000), wav, lang))
    plan = plan_blocks(sources, random.Random(43))
    assert {idx for idx, _, _ in plan} == {0, 1, 2}
    route = [sources[idx].language for idx, _, _ in plan]
    assert 4 <= len(route) <= 5
    assert route.count("en") == 2
    assert all(a != b for a, b in zip(route, route[1:]))


def test_unpunctuated_chinese_can_return_after_aligned_pause(tmp_path):
    wav = tmp_path / "voice_a.wav"
    en = tmp_path / "voice_b.wav"
    rate = 16000
    sf.write(wav, np.concatenate((np.full(rate, 1000), np.zeros(rate), np.full(rate, 2000))).astype(np.int16),
             rate, subtype="PCM_16")
    texts = ["<zh><spk1>这次会议结束", "<zh><spk1>大家下周再见"]
    row = {"audios": [str(wav)], "messages": [{"role": "assistant", "content": "".join(texts)}],
           "output": {"segments": [{"source_text": text} for text in texts]},
           "timestamps": [{"start_ms": 0, "end_ms": 1000}, {"start_ms": 2000, "end_ms": 3000}]}
    a = load_source(row, wav, "zh")
    b = load_source(make_source(en, "en", 2, -2000), en, "en")
    plan = plan_blocks([a, b], random.Random(7))
    assert [(lo, hi) for idx, lo, hi in plan if idx == 0] == [(0, 1), (1, 2)]
    assert [idx for idx, _, _ in plan] in ([0, 1, 0, 1], [1, 0, 1, 0])


def write_corpus(root, suffix=".jsonl", has_audio_after_annotation=False):
    root.mkdir()
    long_path = root / "BV1gt411u7BX_0.0_85.0.wav"
    short_path = root / "fcLLbVhlcXg_0.0_4.0.wav"
    long = make_source(long_path, "zh", 85, 2000)
    short = make_source(short_path, "en", 4, -2000)
    if has_audio_after_annotation:
        pcm, rate = sf.read(short_path, dtype="int16")
        sf.write(short_path, np.pad(pcm, (0, 1600)), rate, subtype="PCM_16")
    mixed = {"audios": ["existing_mixed.wav"], "messages": [
        {"role": "assistant", "content": "<zh><spk1>你好。<en><spk2>Welcome."}]}
    source_file = root / ("source" + suffix)
    rows = [long, short, mixed]
    contents = (json.dumps(rows, ensure_ascii=False, indent=2) if suffix == ".json"
                else "\n".join(json.dumps(x, ensure_ascii=False) for x in rows))
    source_file.write_text(contents + "\n", encoding="utf-8")
    return source_file, long_path, short_path


def build_one(source_file, audio_dir, **options):
    return build(source_file, audio_dir, target=1, seed=121, languages=["zh", "en"],
                 pool_per_language=10, **options)


@pytest.mark.parametrize(("suffix", "has_audio_after_annotation", "custom_output"), [
    (".jsonl", False, False),
    (".jsonl", True, True),
    (".json", True, False),
    (".json", False, True),
])
def test_final_manifest_and_borrowed_rows(tmp_path, suffix, has_audio_after_annotation, custom_output):
    source_file, long_path, short_path = write_corpus(tmp_path / "sources", suffix, has_audio_after_annotation)
    inputs = {p: p.read_bytes() for p in (source_file, long_path, short_path)}
    audio_dir = tmp_path / "elsewhere" / "new_wavs"
    output_file = source_file.with_name(("final" if custom_output else "source.interleaved") + suffix)
    options = {"output_path": output_file} if custom_output else {}
    report = build_one(source_file, audio_dir, **options)
    assert report["generated"] == 1, report
    contents = output_file.read_text(encoding="utf-8")
    combined = json.loads(contents) if suffix == ".json" else [json.loads(line) for line in contents.splitlines()]
    sample, = [row for row in combined if row.get("synthesis")]
    synthetic_wav = (output_file.parent / sample["audios"][0]).resolve(strict=True)
    assert synthetic_wav.parent == audio_dir
    assert synthetic_wav.suffix.lower() == ".wav"
    assert {p for p in tmp_path.rglob("*") if p.is_file()} == {*inputs, output_file, synthetic_wav}
    assert all(path.read_bytes() == content for path, content in inputs.items())
    clips = sample["synthesis"]["clips"]
    route = [clip["language"] for clip in clips]
    assert set(route) == {"zh", "en"}
    assert min(Counter(route).values()) >= 2 and all(a != b for a, b in zip(route, route[1:]))
    count_by_source = {}
    for clip in clips:
        path = Path(clip["audio"])
        count_by_source[path] = count_by_source.get(path, 0) + clip["source_stop_unit"] - clip["source_first_unit"]
    assert 0 < count_by_source[long_path] < 85 and count_by_source[short_path] == 4
    expected = {source_file.parent / "existing_mixed.wav", synthetic_wav, long_path}
    if has_audio_after_annotation:
        expected.add(short_path)
    assert {(output_file.parent / row["audios"][0]).resolve() for row in combined} == expected
    assert len(combined) == len(expected)


@pytest.mark.parametrize("use_source_as_output", [False, True])
def test_refuses_to_overwrite_manifests(tmp_path, use_source_as_output):
    source_file, *_ = write_corpus(tmp_path / "sources")
    out = source_file if use_source_as_output else source_file.with_name("source.interleaved.jsonl")
    if out != source_file:
        out.write_bytes(b"existing result\n")
    original = out.read_bytes()
    audio_dir = tmp_path / "wavs"
    with pytest.raises((FileExistsError, ValueError)):
        build_one(source_file, audio_dir, **({"output_path": out} if use_source_as_output else {}))
    assert out.read_bytes() == original
    assert list(audio_dir.rglob("*.wav")) == []


def test_protects_existing_synthesized_audio(tmp_path):
    source_file, *_ = write_corpus(tmp_path / "sources")
    folder = tmp_path / "wavs"
    build_one(source_file, folder)
    wav, = folder.glob("*.wav")
    wav.write_bytes(b"pre-existing audio")
    try:
        build_one(source_file, folder, output_path=source_file.with_name("second.jsonl"))
    except (FileExistsError, ValueError):
        pass  # Refusing a collision and choosing a fresh filename are both safe.
    assert wav.read_bytes() == b"pre-existing audio"
