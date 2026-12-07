"""The scan and render worker counts must not change the generated training data."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_interleave_timestamped import make_source
from fourth_asr.interleave_scan import scan
import interleave_timestamped
from interleave_timestamped import build


def write_manifest(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def augmented_output(manifest, originals, target, workers):
    audio_dir = manifest.parent / f"wavs_{workers}"
    output = manifest.with_name(f"result_{workers}.jsonl")
    report = build(manifest, audio_dir, output_path=output, target=target, seed=717,
                   languages=["en", "zh", "ko"], pool_per_language=60, workers=workers, scan_workers=workers)
    assert report["generated"] == target
    assert report["requested_by_language_count"][2] == target
    assert dict(report["generated_by_language_count"]) == {2: target}
    retained, synthesized, waves = [], [], []
    owners, full, partial = {}, set(), set()
    unit_counts = {row["audios"][0]: len(row["timestamps"]) for row in originals}
    for row in read_rows(output):
        if "synthesis" not in row:
            retained.append(row)
            continue
        path = Path(row["audios"][0])
        assert path.parent == audio_dir
        row["audios"] = [path.name]  # The two runs publish to different output directories.
        waves.append(path.read_bytes())
        by_source = defaultdict(list)
        for clip in row["synthesis"]["clips"]:
            by_source[clip["audio"]].append(clip)
        for source, clips in by_source.items():
            assert source not in owners, f"{source} was reused in {owners.get(source)} and {path}"
            owners[source] = path
            whole_annotation = (sum(c["source_stop_unit"] - c["source_first_unit"] for c in clips)
                                == unit_counts[source])
            whole_wave = (clips[0]["source_start_frame"] == 0 and
                          clips[-1]["source_end_frame"] == sf.info(source).frames and
                          all(a["source_end_frame"] == b["source_start_frame"] for a, b in zip(clips, clips[1:])))
            (full if whole_annotation and whole_wave else partial).add(source)
        synthesized.append(row)
    assert partial and full
    assert retained == [row for row in originals if row["audios"][0] not in full]
    assert len(waves) == len(list(audio_dir.glob("*.wav"))) == target
    return retained, synthesized, waves


def test_parallel_matches_serial_plans_waves_and_original_replacements(tmp_path):
    manifest = tmp_path / "input.jsonl"
    originals = []
    for i in range(10):
        for j, language in enumerate(["en", "zh", "ko"]):
            wav = tmp_path / f"recording_{language}_{i}_0.0_12.0.wav"
            row = make_source(wav, language, 12, 1000 + i * 160 + j * 17)
            if i % 2:
                # An unannotated tail always makes a borrowed recording partial.
                pcm, rate = sf.read(wav, dtype="int16")
                sf.write(wav, np.pad(pcm, (0, rate // 8)), rate, subtype="PCM_16")
            originals.append(row)
    write_manifest(manifest, originals)
    assert augmented_output(manifest, originals, 5, 1) == augmented_output(manifest, originals, 5, 2)


def test_parallel_retry_only_consumes_successful_sources(tmp_path):
    manifest = tmp_path / "input.jsonl"
    output = tmp_path / "result.jsonl"
    rows = []
    failures = []
    for lang in ("zh", "en"):
        for i in range(6):
            wav = tmp_path / f"recording_{lang}_{i}_0.0_6.0.wav"
            row = make_source(wav, lang, 6, 1200)
            if i:
                if i % 2:
                    wav.unlink()
                else:
                    row["timestamps"][0]["end_ms"] = -1
                failures.append(row)
            rows.append(row)
    write_manifest(manifest, rows)
    audio_dir = tmp_path / "wavs"
    report = build(manifest, audio_dir, output_path=output, target=3, seed=57, languages=["zh", "en"],
                   pool_per_language=60, workers=2, scan_workers=2)
    assert report["generated"] == 1, report
    assert report["counts"]["unusable_sources"] > 0
    result = read_rows(output)
    sample, = [row for row in result if row.get("synthesis")]
    originals = {row["audios"][0]: row for row in result if not row.get("synthesis")}
    assert all(originals.get(bad["audios"][0]) == bad for bad in failures)
    assert {c["audio"] for c in sample["synthesis"]["clips"]} == {
        row["audios"][0] for row in rows if row not in failures}
    assert [Path(sample["audios"][0])] == list(audio_dir.glob("*.wav"))


def test_parallel_refuses_existing_manifest_and_audio(tmp_path):
    manifest = tmp_path / "input.jsonl"
    write_manifest(manifest, [])
    audio_dir = tmp_path / "wavs"
    audio_dir.mkdir()
    previous = audio_dir / "interleave_000001.wav"
    previous.write_bytes(b"previous audio")
    output = tmp_path / "result.jsonl"
    options = dict(output_path=output, target=1, workers=2, scan_workers=2)
    with pytest.raises(FileExistsError):
        build(manifest, audio_dir, **options)
    assert previous.read_bytes() == b"previous audio"
    assert not output.exists()
    output.write_bytes(b"previous result")
    with pytest.raises(FileExistsError):
        build(manifest, tmp_path / "fresh", **options)
    assert output.read_bytes() == b"previous result"


def test_failed_manifest_publish_removes_only_this_runs_wavs(tmp_path, monkeypatch):
    manifest, output = tmp_path / "input.jsonl", tmp_path / "out.jsonl"
    folder = tmp_path / "generated"
    folder.mkdir()
    existing = folder / "other.wav"
    existing.write_bytes(b"unrelated audio")
    rows = []
    for lang in ("zh", "en"):
        for i in range(4):
            path = tmp_path / f"recording_{lang}_{i}_0.0_8.0.wav"
            rows.append(make_source(path, lang, 8, 1300 + i * 50))
    write_manifest(manifest, rows)

    def interrupted_publish(*args, **kwargs):
        assert list(folder.glob("interleave_*.wav"))
        raise OSError("simulated write error")

    monkeypatch.setattr(interleave_timestamped, "write_manifest", interrupted_publish)
    with pytest.raises(OSError, match="simulated write error"):
        build(manifest, folder, output_path=output, target=2, seed=14, languages=["zh", "en"],
              workers=2, scan_workers=2)
    assert list(folder.iterdir()) == [existing]
    assert not output.exists()
    assert existing.read_bytes() == b"unrelated audio"
    assert read_rows(manifest) == rows


def test_sharded_jsonl_scan_preserves_reservoir_offsets_and_rng(tmp_path):
    manifest = tmp_path / "scan.jsonl"
    rows = []
    for i in range(75):
        lang = ("en", "zh", "ko")[i % 3]
        text = f"<{lang}><spk1>字符 한글 stream {i}"
        if i % 8 == 0:
            text += "<it><spk2>Ciao"
        rows.append({"audios": [f"clip_{i}_0.0_2.0.wav"], "messages": [{"role": "assistant", "content": text}],
                     "timestamps": [{"start_ms": 0, "end_ms": 2000}], "id": i})
    # CRLF, multibyte characters at block boundaries and a final unterminated row.
    content = "\r\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    manifest.write_bytes(content.encode("utf-8-sig"))

    def run(workers):
        rng, stats = random.Random(2026), Counter()
        with manifest.open("rb") as source:
            pools, seen = scan(source, "jsonl", ["en", "zh", "ko"], 4, rng, stats,
                               workers=workers, block_bytes=192)
            for lang, offsets in pools.items():
                assert len(offsets) == 4
                for offset in offsets:
                    source.seek(offset)
                    row = json.loads(source.readline())
                    assert row["messages"][0]["content"].startswith(f"<{lang}>")
        return pools, seen, stats["input_lines"], rng.getstate()

    serial = run(1)
    assert serial[2] == len(rows)
    assert sum(serial[1].values()) == 65
    assert serial == run(2)
