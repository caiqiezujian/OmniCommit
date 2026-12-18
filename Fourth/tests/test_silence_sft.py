"""Check known-silence recordings through Fourth's existing SFT reader and preflight."""
from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import wave

import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.protocol import DIRECT, EOS, WAIT, get_protocol
from fourth_asr.recast import build_sft_row
from fourth_asr.sft_checks import main as check_sft, validate_row
from fourth_asr.timestamped_source import Unit
from fourth_asr.training_prompt import training_system_prompt

SCRIPT = FOURTH / "Data-Scripts" / "build_silence_sft.py"
builder = runpy.run_path(str(SCRIPT))
generate = builder["generate"]
generate_all = builder["generate_all"]


def wav(path, frames, rate=16000, channels=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((channels, 2, rate, 0, "NONE", ""))
        stream.writeframes(bytes(frames * channels * 2))
    return path


def test_whole_recording_all_wait_and_mixed_training_preflight(tmp_path):
    folder = tmp_path / "sources"
    first = wav(folder / "nested" / "安静.WAV", 37600)
    second = wav(folder / "exact.wav", 44100, 22050, 2)
    tiny = wav(folder / "tiny.wav", 1, 48000)
    out = generate(folder, tmp_path / "negative", 3, 42, 1000, "normalized")
    assert out.name == "train.1000ms.jsonl"
    by_path = {Path(row["recast"]["source_audio"]): row for row in map(json.loads, out.read_text("utf-8").splitlines())}
    assert set(by_path) == {first, second, tiny}
    assert [len(by_path[p]["audios"]) for p in (first, second, tiny)] == [3, 2, 1]
    refs = [decode_chunk_ref(ref) for ref in by_path[first]["audios"]]
    assert [(r["start"], r["end"], r["input_seconds"]) for r in refs] == [(0, 1, 1), (1, 2, 1), (2, 2.35, .5)]
    profile = get_protocol("speaker")
    for row in by_path.values():
        turns = len(row["audios"])
        assert row["messages"][0]["content"] == training_system_prompt(profile, "normalized")
        assert [m["content"] for m in row["messages"][1::2]] == ["<audio>"] * turns + [EOS]
        assert [m["content"] for m in row["messages"][2::2]] == [WAIT] * (turns + 1)
        assert row["recast"]["events"] == [{"turn": 1, "kind": "silence_only"}, {"turn": turns, "kind": "audio_end"}]

    speech = build_sft_row([Unit(0, 1000, (("en", "spk1", "Hello."),))], first, 37600, 16000, 1000,
                           "normalized", protocol=profile)
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_bytes((json.dumps(speech) + "\n").encode() + out.read_bytes())
    sidecar = Path(str(out) + ".tokens.txt")
    assert sidecar.read_text("utf-8").splitlines() == list(profile.tokens)
    assert (out.parent / "token.txt").read_bytes() == sidecar.read_bytes()
    assert check_sft([str(mixed), "--tokens-file", str(sidecar), "--decode"]) == 0

    row = deepcopy(by_path[first])
    row["recast"]["events"].pop(0)
    assert validate_row(row, decode=True) == {WAIT}
    row = deepcopy(by_path[first])
    row["messages"][2]["content"] = DIRECT + "invented"
    with pytest.raises(ValueError, match="standalone WAIT"):
        validate_row(row)
    row = deepcopy(by_path[first])
    row["recast"]["events"].append({"turn": 3, "kind": "annotation_end"})
    with pytest.raises(ValueError):
        validate_row(row)


def test_recursive_sample_keeps_all_or_a_reproducible_subset(tmp_path):
    folder = tmp_path / "sources"
    files = [wav(folder / f"group{i}" / "day" / "room" / "part.WAV", 16032 + i) for i in range(5)]
    os.link(files[0], folder / "alias.wav")
    (folder / "broken.wav").write_bytes(b"not audio")
    wav(folder / "empty.wav", 0)

    full = generate(folder, tmp_path / "all", 3000, 7, 1000, "normalized")
    all_rows = list(map(json.loads, full.read_text("utf-8").splitlines()))
    assert len(all_rows) == len(files)
    assert {os.stat(row["recast"]["source_audio"]).st_ino for row in all_rows} == {p.stat().st_ino for p in files}
    assert check_sft([str(full), "--decode"]) == 0

    output_dir = tmp_path / "subset"
    out = generate(folder, output_dir, 3, 7, 800, "verbatim")
    repeat = generate(folder, tmp_path / "repeat", 3, 7, 800, "verbatim")
    assert out.name == "train.800ms.jsonl"
    assert out.read_bytes() == repeat.read_bytes()
    rows = list(map(json.loads, out.read_text("utf-8").splitlines()))
    assert len({os.stat(r["recast"]["source_audio"]).st_ino for r in rows}) == len(rows) == 3
    assert all(len(r["audios"]) == 2 and r["recast"]["chunk_ms"] == 800 for r in rows)
    with pytest.raises(FileExistsError):
        generate(folder, output_dir, 1, 42, 800, "normalized")


@pytest.mark.parametrize("with_bad_file", [False, True])
def test_no_usable_recordings_reports_error_and_publishes_no_dataset(tmp_path, with_bad_file):
    folder = tmp_path / "sources"
    folder.mkdir()
    if with_bad_file:
        (folder / "broken.wav").write_bytes(b"not audio")
    output_dir = tmp_path / "output"
    with pytest.raises(ValueError, match="No usable audio recordings"):
        generate(folder, output_dir, 3000, 42, 1000, "normalized")
    assert list(output_dir.iterdir()) == []


def test_two_roots_use_all_unlabelled_basenames_and_only_write_jsonl(tmp_path):
    a, b = tmp_path / "first", tmp_path / "second"
    reserved = wav(a / "deep" / "nested" / "已标注.wav", 100)
    wav(b / "other" / reserved.name, 200)
    wav(b / "renamed_folder" / "old.WAV", 200)
    first = wav(a / "r1" / "part.wav", 37600)
    wav(b / "r2" / "part.wav", 32000)
    os.link(first, b / "another-name.wav")
    (a / "fallback.wav").write_bytes(b"broken")
    second = wav(b / "r3" / "day" / "fallback.wav", 16000)
    (a / "notes.txt").write_bytes(b"not audio")
    third = wav(b / "without_extension", 3200)
    stamps = tmp_path / "timestamped.jsonl"
    raw = json.dumps({"audios": ["/other/已标注.wav", r"C:\audio\old.WAV"]}, ensure_ascii=False)
    stamps.write_bytes(b"\xef\xbb\xbf" + (raw + "\n\n" + raw).encode())
    out = tmp_path / "dataset" / "train.silence.jsonl"
    subprocess.run([sys.executable, str(SCRIPT), str(a), str(b), "--timestamps", str(stamps),
                    "--output", str(out), "--workers", "2"], check=True)
    assert list(out.parent.iterdir()) == [out]
    assert out.read_bytes().endswith(b"\n")
    rows = [json.loads(s) for s in out.read_bytes().splitlines()]
    assert len(rows) == 3
    assert {Path(r["recast"]["source_audio"]): len(r["audios"]) for r in rows} == {
        first: 3, second: 1, third: 1}
    for row in rows:
        assert row["recast"]["chunk_ms"] == 1000
        assert validate_row(row, decode=True) == {WAIT}
        assert all(m["content"] == WAIT for m in row["messages"][2::2])
    other = generate_all([a, b], stamps, tmp_path / "again.jsonl", workers=1)
    assert out.read_bytes() == other.read_bytes()
    with pytest.raises(FileExistsError):
        generate_all([a, b], stamps, out)

    profile = get_protocol("speaker")
    tokens = tmp_path / "token.txt"
    tokens.write_text("\n".join(profile.tokens) + "\n", encoding="utf-8")
    speech = build_sft_row([Unit(0, 6, (("zh", "spk1", "好。"),))], reserved, 100, 16000,
                           1000, "normalized", protocol=profile)
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_bytes(json.dumps(speech).encode() + b"\n" + out.read_bytes())
    assert check_sft([str(mixed), "--tokens-file", str(tokens), "--decode"]) == 0


@pytest.mark.parametrize("bad", [b"{}{}", b'{"audios":[]}', b'{"audios":["omnicommitaudio:v1:abc"]}'])
def test_bad_timestamp_line_does_not_publish_partial_output(tmp_path, bad):
    a, b = tmp_path / "a", tmp_path / "b"
    wav(a / "a.wav", 100)
    wav(b / "b.wav", 100)
    stamps, out = tmp_path / "timestamped.jsonl", tmp_path / "out.jsonl"
    stamps.write_bytes(b'{"audios":["a.wav"]}\n\n' + bad)
    with pytest.raises(ValueError, match="第 3 行"):
        generate_all([a, b], stamps, out)
    assert not out.exists()


def test_all_excluded_stops_without_an_empty_file(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for folder in (a, b):
        wav(folder / "same.wav", 100)
    stamps, out = tmp_path / "timestamped.jsonl", tmp_path / "out.jsonl"
    stamps.write_bytes(b'{"audios":["same.wav"]}')
    with pytest.raises(ValueError, match="全部文件"):
        generate_all([a, b], stamps, out)
    assert not out.exists()
