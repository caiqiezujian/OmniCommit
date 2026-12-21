"""Exercise the two-manifest merge and verify background coverage in the WAVs."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Data-Scripts"))
from merge_codeswitch_background import assignments, run
from shorten_codeswitch_gaps import run as shorten


RATE = 16000
MS = RATE // 1000


def tone(hz, ms):
    return 0.3 * np.sin(2 * np.pi * hz * np.arange(ms * MS) / RATE)


def recording(folder, word, gap, lang="en", stereo=False):
    folder.mkdir(parents=True)
    path = folder / "same.wav"
    speech = np.concatenate([tone(200, 300), np.zeros(gap * MS), tone(320, 300)])
    sf.write(path, np.column_stack((speech, speech / 2)) if stereo else speech, RATE)
    stamps, messages = [], []
    for start, code, text in [(0, "zh", word), (300 + gap, lang, "Yes" if lang == "en" else "好")]:
        tagged = f"<{code}><spk1>{text}"
        span = dict(start_ms=start, end_ms=start + 300, language=code, speaker="spk1",
                    text_plain=text, text=tagged)
        stamps.append(dict(index=len(stamps) + 1, start_ms=start, end_ms=start + 300,
                           source_text=tagged, spans=[span]))
        messages.append(f"[{start}ms]{tagged}")
    return dict(audios=[str(path)], timestamps=stamps, duration_ms=600 + gap,
                messages=[dict(role="assistant", content="".join(messages))],
                output=json.dumps(dict(segments=stamps), ensure_ascii=False))


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def read_rows(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


@pytest.mark.parametrize("eligible,workers", [(3, 2), (1, 1)])
def test_merge_real_subset_and_cover_all_backgrounds(tmp_path, eligible, workers):
    bg1, bg2 = tmp_path / "室内", tmp_path / "室外"
    frequencies = (500, 900, 1300)
    for folder, hz in zip((bg1 / "a", bg1 / "b", bg2 / "c"), frequencies):
        folder.mkdir(parents=True)
        sf.write(folder / "same.wav", tone(hz, 100), RATE)

    exclude = tmp_path / "skip"
    rows = [
        recording(tmp_path / "mono", "一", 2500, lang="zh"),
        recording(tmp_path / "skip-extra", "二", 2500, stereo=True),
        recording(exclude / "nested", "三", 2500),
        recording(exclude / "short", "四", 200),
    ]
    if eligible == 3:
        rows += [recording(tmp_path / "medium", "五", 1500), recording(tmp_path / "short", "六", 200)]
    original, subset = tmp_path / "train.v1.jsonl", tmp_path / "filtered.jsonl"
    write_rows(original, rows)
    # The >1 s filter also selects a gap below the 2 s shortening threshold.
    selected = [1, 2, 4] if eligible == 3 else [1, 2]
    write_rows(subset, [rows[i] for i in selected])
    shortened = shorten(subset, tmp_path / "trimmed", workers=1)
    subset.unlink()
    expected = rows.copy()
    updates = read_rows(shortened)
    assert len(updates) == len(selected)
    for i, row in zip(selected, updates):
        expected[i] = row
    assert expected[1]["duration_ms"] == expected[2]["duration_ms"] == 1000
    inputs = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    dest = tmp_path / "mixed"
    output = run(bg1, bg2, original, shortened, dest, exclude, workers=workers)
    assert output == original.with_suffix(".background.jsonl")
    assert all(path.read_bytes() == data for path, data in inputs.items())
    seen, paths = set(), set()
    results = read_rows(output)
    assert len(results) == len(expected)
    for i, (actual, source) in enumerate(zip(results, expected)):
        if i in (0, 2, 3):  # original excluded path still applies to the renamed trimmed WAV
            assert actual == source
            continue
        for key in ("timestamps", "messages", "output", "duration_ms"):
            assert actual[key] == source[key]
        path, = map(Path, actual["audios"])
        assert path.is_relative_to(dest) and path not in paths
        paths.add(path)
        pcm, rate = sf.read(path, always_2d=True)
        clean, _ = sf.read(source["audios"][0], always_2d=True)
        assert rate == RATE and pcm.shape == clean.shape
        # Quiet background continues through the gap and into the last spoken word.
        residual = pcm - clean
        for section in (residual[350*MS:450*MS], residual[-200*MS:-100*MS]):
            level = np.std(section, axis=0)
            assert np.all((level > 0) & (level < 0.1))
        spectrum = np.abs(np.fft.rfft(residual[350*MS:450*MS, 0]))
        # A 100 ms window resolves 10 Hz bins. Allow slight shifts at loop seams.
        detected = {hz for hz in frequencies
                    if spectrum[hz//10-3:hz//10+4].max() > 0.1 * spectrum.max()}
        assert len(detected) == len(frequencies) // eligible
        seen.update(detected)
    assert len(paths) == eligible
    assert seen == set(frequencies)


def test_complete_sequence_disambiguates_identical_annotations(tmp_path):
    bg = tmp_path / "bg"
    bg.mkdir()
    sf.write(bg / "noise.WAV", tone(700, 50), RATE)
    exclude = tmp_path / "skip"
    rows = [recording(tmp_path / "a", "一样", 2500), recording(exclude, "一样", 2500)]
    original = tmp_path / "base.jsonl"
    write_rows(original, rows)
    shortened = shorten(original, tmp_path / "trimmed", workers=1)
    out = run(bg, bg, original, shortened, tmp_path / "mix", exclude, workers=1)
    first, second = read_rows(out)
    assert Path(first["audios"][0]).is_relative_to(tmp_path / "mix")
    assert second == read_rows(shortened)[1]


@pytest.mark.parametrize("issue", ["duplicate", "ambiguous", "unmatched"])
def test_conflicting_subset_never_publishes(tmp_path, issue):
    bg = tmp_path / "bg"
    bg.mkdir()
    sf.write(bg / "tone.wav", tone(500, 50), RATE)
    rows = [recording(tmp_path / "a", "一样", 2500), recording(tmp_path / "b", "一样", 2500)]
    original, subset = tmp_path / "base.jsonl", tmp_path / "subset.jsonl"
    write_rows(original, rows)
    write_rows(subset, rows[:1])
    shortened = shorten(subset, tmp_path / "trimmed", workers=1)
    if issue == "duplicate":
        write_rows(shortened, read_rows(shortened) * 2)
    elif issue == "unmatched":
        updates = read_rows(shortened)
        updates[0]["messages"][0]["content"] = "<zh>不匹配<en>Mismatch"
        write_rows(shortened, updates)
    with pytest.raises(ValueError, match="重复" if issue == "duplicate" else "无法唯一匹配"):
        run(bg, bg, original, shortened, tmp_path / "mix", tmp_path / "skip", workers=1)
    assert not original.with_suffix(".background.jsonl").exists()
    assert not (tmp_path / "mix").exists()


def test_short_background_resampling_and_restart(tmp_path):
    bg = tmp_path / "bg"
    bg.mkdir()
    sf.write(bg / "tone.WAV", tone(800, 100)[::2], 8000)
    original = tmp_path / "base.jsonl"
    subset = tmp_path / "subset.jsonl"
    write_rows(original, [recording(tmp_path / "a", "测试", 300)])
    write_rows(subset, [])
    args = bg, bg, original, subset, tmp_path / "mix", tmp_path / "skip"
    published = run(*args, workers=1)
    audio = Path(read_rows(published)[0]["audios"][0])
    pcm, sr = sf.read(audio)
    assert sr == RATE and len(pcm) == 900 * MS
    assert np.std(pcm[350 * MS:550 * MS]) == pytest.approx(0.3 / np.sqrt(2) * 10 ** (-22 / 20), abs=0.002)
    with pytest.raises(FileExistsError):
        run(*args, workers=1)
    published.unlink()
    stamp = audio.stat().st_mtime_ns
    assert read_rows(run(*args, workers=1))[0]["audios"] == [str(audio)]
    assert audio.stat().st_mtime_ns == stamp


@pytest.fixture
def mix_job(tmp_path):
    bg1, bg2 = tmp_path / "bg1", tmp_path / "bg2"
    bg1.mkdir()
    bg2.mkdir()
    for hz in (500, 900):
        sf.write(bg1 / f"{hz}.wav", tone(hz, 100), RATE)
    sf.write(bg2 / "700.wav", tone(700, 100), RATE)
    original, subset = tmp_path / "base.jsonl", tmp_path / "subset.jsonl"
    write_rows(original, [recording(tmp_path / word, word, 300) for word in "甲乙丙"])
    write_rows(subset, [])
    return bg1, bg2, original, subset, tmp_path / "mix", tmp_path / "skip"


def check_issues(original, failed):
    issues = read_rows(original.with_suffix(".background.issues.jsonl"))
    assert len(issues) == len(failed)
    assert {Path(item["background"]) for item in issues} == set(failed)
    assert all(item["reason"].strip() for item in issues)


def test_replace_invalid_backgrounds_and_reuse_valid_mix(mix_job):
    bg1, bg2, original, *_ = mix_job
    silent, corrupt, good = bg1 / "500.wav", bg1 / "900.wav", bg2 / "700.wav"
    published = run(*mix_job, workers=1)
    index = list(assignments(sorted([silent, corrupt, good]), 3)).index([good])
    cached = Path(read_rows(published)[index]["audios"][0])
    stamp = cached.stat().st_mtime_ns
    published.unlink()
    sf.write(silent, np.zeros(150 * MS), RATE)
    corrupt.write_bytes(b"bad wav")

    results = read_rows(run(*mix_job, workers=2))
    assert results[index]["audios"] == [str(cached)] and cached.stat().st_mtime_ns == stamp
    check_issues(original, [silent, corrupt])
    assert len(results) == 3
    for row, source in zip(results, read_rows(original)):
        assert row == dict(source, audios=row["audios"])
        pcm, _ = sf.read(row["audios"][0])
        # Only the 700 Hz background remains usable, including on the two retried rows.
        assert np.abs(np.fft.rfft(pcm[350*MS:450*MS])).argmax() == 70


def test_no_usable_background_stops_and_logs_all_paths(mix_job):
    bg1, bg2, original, *_ = mix_job
    files = [*bg1.glob("*.wav"), *bg2.glob("*.wav")]
    sf.write(files[0], np.zeros(100 * MS), RATE)
    for path in files[1:]:
        path.write_bytes(b"bad wav")
    with pytest.raises(ValueError, match="没有可用的背景音"):
        run(*mix_job, workers=1)
    assert not original.with_suffix(".background.jsonl").exists()
    check_issues(original, files)


def test_broken_speech_is_fatal_even_with_spare_backgrounds(mix_job):
    original = mix_job[2]
    speech = Path(read_rows(original)[0]["audios"][0])
    speech.write_bytes(b"bad wav")
    with pytest.raises(ValueError) as exc:
        run(*mix_job, workers=1)
    assert str(speech) in str(exc.value)
    assert not original.with_suffix(".background.jsonl").exists()


def test_one_recording_with_multiple_beds_and_empty_file(mix_job):
    bg1, _, original, *_ = mix_job
    write_rows(original, read_rows(original)[:1])
    empty = bg1 / "500.wav"
    sf.write(empty, np.empty(0), RATE)
    result, = read_rows(run(*mix_job, workers=1))
    check_issues(original, [empty])
    pcm, _ = sf.read(result["audios"][0])
    spectrum = np.abs(np.fft.rfft(pcm[350*MS:450*MS]))
    for hz in (700, 900):
        assert spectrum[hz//10-3:hz//10+4].max() > 0.1 * spectrum.max()


def test_invalid_beds_reused_by_many_jobs_logged_once(mix_job):
    bg1, _, original, *_ = mix_job
    write_rows(original, read_rows(original) * 8)
    invalid = list(bg1.glob("*.wav"))
    for bed in invalid:
        sf.write(bed, np.zeros(100 * MS), RATE)
    results = read_rows(run(*mix_job, workers=2))
    assert len(results) == 24
    check_issues(original, invalid)
    for result in results:
        pcm, _ = sf.read(result["audios"][0])
        assert np.std(pcm[350*MS:450*MS]) > 0


def test_issue_log_cannot_truncate_input(mix_job):
    bg1, bg2, original, _, target, exclude = mix_job
    subset = original.with_suffix(".background.issues.jsonl")
    write_rows(subset, read_rows(original))
    before = subset.read_bytes()
    with pytest.raises(ValueError, match="问题日志路径"):
        run(bg1, bg2, original, subset, target, exclude, workers=1)
    assert subset.read_bytes() == before


def test_each_random_cycle_uses_every_file_once():
    beds = list("abcdefgh")
    groups = list(assignments(beds, 25))
    assert groups == list(assignments(beds, 25))
    for start in range(0, 24, 8):
        assert sorted(group[0] for group in groups[start:start+8]) == beds


def test_legacy_output_text_and_clamped_tail(tmp_path):
    bg = tmp_path / "bg"
    bg.mkdir()
    sf.write(bg / "rain.wav", tone(500, 100), RATE)
    row = recording(tmp_path / "speech", "你好", 2500)
    row.pop("messages")
    row["timestamps"] = [dict(index=1, start_ms=0, end_ms=300),
                         dict(index=2, start_ms=2800, end_ms=3100.4)]
    row["output"] = json.dumps({"segments": [{"source_text": "<zh>你好"}, {"source_text": "<en>Hi"}]})
    original = tmp_path / "base.jsonl"
    write_rows(original, [row])
    shortened = shorten(original, tmp_path / "trimmed", workers=1)
    update, = read_rows(shortened)
    assert update["timestamps"][-1]["end_ms"] == 1000
    args = bg, bg, original, shortened, tmp_path / "mix", tmp_path / "skip"
    write_rows(shortened, [dict(update, output=update["output"].replace("Hi", "Goodbye"))])
    with pytest.raises(ValueError, match="无法唯一匹配"):
        run(*args, workers=1)
    write_rows(shortened, [update])
    result, = read_rows(run(*args, workers=1))
    assert result["timestamps"] == update["timestamps"]
