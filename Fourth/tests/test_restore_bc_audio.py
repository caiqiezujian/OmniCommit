"""Round-trip real shortened, mixed and classified manifests through re-alignment."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

SCRIPTS = Path(__file__).resolve().parents[1] / "Data-Scripts"
sys.path.insert(0, str(SCRIPTS))
from classify_timestamps_abc import run as classify
from merge_codeswitch_background import run as merge
from shorten_codeswitch_gaps import run as shorten


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def write(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def cli(command, *paths, fail=False):
    script = SCRIPTS / "restore_bc_audio.py"
    assert script.is_file()
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-X", "utf8", str(script), command, *map(str, paths), "--workers", "2"],
        cwd=paths[0].parent, capture_output=True, encoding="utf-8", timeout=60,
    )
    assert (result.returncode != 0) == fail, result.stdout + result.stderr


@pytest.fixture
def corpus(tmp_path):
    background, exclude = tmp_path / "noise", tmp_path / "skip"
    background.mkdir()
    exclude.mkdir()
    tone = 0.25 * np.sin(2 * np.pi * 400 * np.arange(4800) / 16000)
    sf.write(background / "bed.wav", tone[:1600], 16000)
    shared = tmp_path / "shared.wav"

    def sample(name, text, path, gap=None):
        stamps = [dict(start_ms=0, end_ms=300, language="zh", text=text)]
        row = dict(id=name, metadata={"保留": [None, name]}, timestamps=stamps)
        if gap is None:
            sf.write(path, tone, 16000)
            return dict(row, audio=str(path))
        sf.write(path, np.concatenate([tone, np.zeros(gap * 16), tone]), 16000)
        stamps.append(dict(start_ms=300 + gap, end_ms=600 + gap, language="en", text="Yes"))
        return dict(row, audios=[str(path)], duration_ms=600 + gap)

    b, c = "在吗？来了。", "Please bring these printed files to the office."
    rows = [
        sample("keep", "今天见。", tmp_path / "a.wav"),
        sample("trim", b, tmp_path / "long.wav", 2500),
        sample("skip", c, exclude / "long.wav", 2500),
        sample("first", b, shared, 200),
        sample("mixed", c, tmp_path / "c.wav", 200),
        sample("second", b, shared, 200),
        sample("term", b, tmp_path / "term.wav"),
    ]
    original, subset = tmp_path / "all.jsonl", tmp_path / "subset.jsonl"
    write(original, rows)
    # Mixed filenames count original physical lines. ABC indexes the compacted manifest.
    original.write_bytes(b"\xef\xbb\xbf\r\n" + original.read_bytes())
    write(subset, rows[1:3])
    shortened = shorten(subset, tmp_path / "trimmed", workers=1)
    clean = rows.copy()
    clean[1:3] = read(shortened)
    assert clean[1]["duration_ms"] == clean[2]["duration_ms"] == 1000
    mixed = merge(background, background, original, shortened, tmp_path / "mix", exclude, workers=1)
    abc = tmp_path / "abc"
    classify(SimpleNamespace(input=mixed, output_dir=abc, workers=1))
    assert read(abc / "A.jsonl") == [rows[0]]
    assert [row["id"] for row in read(abc / "B.jsonl")] == ["trim", "first", "second", "term"]
    assert [row["id"] for row in read(abc / "C.jsonl")] == ["skip", "mixed"]
    return abc, original, shortened, {row["id"]: row for row in clean}


def test_reordered_realignments_restore_the_matching_mix_and_keep_all_edits(tmp_path, corpus):
    abc, original, shortened, clean = corpus
    prepared, aligned, restored = (tmp_path / name for name in ("prepared", "aligned", "restored"))
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    cli("prepare", abc, original, shortened, prepared)
    assert read(prepared / "audio_map.jsonl")
    assert json.loads((prepared / "summary.json").read_bytes())
    assert not (prepared / "A.jsonl").exists()
    aligned.mkdir()
    expected = {}
    for grade in ("B.jsonl", "C.jsonl"):
        original_group = read(abc / grade)
        rows = read(prepared / grade)
        assert [{k: v for k, v in row.items() if k != "_bc_audio"} for row in rows] == [
            clean[row["id"]] for row in original_group
        ]
        for row, target in zip(rows, original_group):
            for item in (row, target):
                item["timestamps"][0].update(end_ms=275, text="复核 " + item["id"])
                item["alignment"] = {"verified": True}
        expected[grade] = original_group
        write(aligned / grade, reversed(rows))

    cli("restore", prepared, aligned, restored)
    for grade, group in expected.items():
        assert sorted(read(restored / grade), key=lambda row: row["id"]) == sorted(group, key=lambda row: row["id"])
    assert all(path.read_bytes() == content for path, content in before.items())


def test_prepare_rejects_wrong_abc_payload_even_with_same_path_and_length(tmp_path, corpus):
    abc, original, shortened, _ = corpus
    path = abc / "B.jsonl"
    data = path.read_bytes()
    tampered = data.replace(b'"Yes"', b'"Bad"', 1)
    assert tampered != data
    path.write_bytes(tampered)
    output = tmp_path / "prepared"
    cli("prepare", abc, original, shortened, output, fail=True)
    assert not output.exists()


def test_map_only_fallback_is_safe_when_markers_are_lost(tmp_path, corpus):
    abc, original, shortened, clean = corpus
    prepared, aligned, output = (tmp_path / name for name in ("prepared", "aligned", "out"))
    cli("prepare", abc, original, shortened.parent, prepared)
    mapping = read(prepared / "audio_map.jsonl")
    assert len(mapping) == 6 and sum(bool(r["background_audio"]) for r in mapping) == 4
    trim = next(r for r in mapping if r["grade"] == "B" and r["grade_line"] == 1)
    assert (trim["line"], trim["original_line"], trim["shortened_line"]) == (2, 3, 1)
    assert trim["clean_audio"] == clean["trim"]["audios"][0]
    assert trim["background_audio"] == read(abc / "B.jsonl")[0]["audios"][0]
    aligned.mkdir()
    for grade in ("B.jsonl", "C.jsonl"):
        rows = read(prepared / grade)
        for row in rows:
            if row["id"] in ("trim", "mixed"):
                row.pop("_bc_audio")
        write(aligned / grade, rows)
    cli("restore", prepared, aligned, output)
    for grade in ("B.jsonl", "C.jsonl"):
        assert read(output / grade) == read(abc / grade)

    # If two background versions share a WAV, never guess by order even with one marker left.
    rows = read(aligned / "B.jsonl")
    next(r for r in rows if r["id"] == "second").pop("_bc_audio")
    write(aligned / "B.jsonl", rows)
    cli("restore", prepared, aligned, tmp_path / "ambiguous", fail=True)
    assert not (tmp_path / "ambiguous").exists()


def test_prepare_rejects_stale_index_and_ambiguous_shortened_dir(tmp_path, corpus):
    abc, original, shortened, _ = corpus
    output = tmp_path / "prepared"
    (tmp_path / "old.shortened.jsonl").write_bytes(shortened.read_bytes())
    cli("prepare", abc, original, tmp_path, output, fail=True)
    path = abc / "index.tsv"
    path.write_bytes(path.read_bytes().replace(b"\tB\t1\t", b"\tB\t3\t", 1))
    cli("prepare", abc, original, shortened, output, fail=True)
    assert not output.exists()


def test_restore_rejects_tampered_paths_and_incomplete_result(tmp_path, corpus):
    abc, original, shortened, _ = corpus
    prepared, aligned, output = (tmp_path / name for name in ("prepared", "aligned", "out"))
    cli("prepare", abc, original, shortened, prepared)
    aligned.mkdir()
    write(aligned / "C.jsonl", read(prepared / "C.jsonl"))
    rows = read(prepared / "B.jsonl")
    write(aligned / "B.jsonl", rows[:-1])
    cli("restore", prepared, aligned, output, fail=True)
    rows[0]["_bc_audio"]["background_audio"] = "wrong.wav"
    write(aligned / "B.jsonl", rows)
    cli("restore", prepared, aligned, output, fail=True)
    (prepared / "audio_map.jsonl").write_bytes(b"")
    cli("restore", prepared, prepared, output, fail=True)
    assert not output.exists()
