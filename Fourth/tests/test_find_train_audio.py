import json
from pathlib import Path
import subprocess
import sys

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH / "Data-Scripts"))
import find_train_audio as finder
from fourth_asr.chunk_refs import encode_chunk_ref


def invoke(train, root):
    return subprocess.run(
        [sys.executable, "-X", "utf8", finder.__file__, train, root],
        cwd=train.parent.parent, capture_output=True, encoding="utf-8", timeout=45)


def test_exact_nested_paths_and_duplicate_chunks(tmp_path):
    root = tmp_path / "音频"
    a = root / "一" / "二" / "三" / "same.WAV"
    b = root / "b.wav"
    other = tmp_path / "音频_old" / a.name
    for path in (a, b, other):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    train = tmp_path / "train.jsonl"
    records = [
        {"audios": [encode_chunk_ref(a, i, i + 1, 1) for i in range(3)]},
        {"audios": [str(other)]},
        {"audios": [str(other), str(a), str(b), str(a)], "recast": {"source_audio": str(other)}},
        {"audio": "音频/b.wav"},
        {"recast": {"source_audio": str(a)}},
        {"audios": [str(root / "missing.wav")]},
        {"audios": ["音频/../音频_old/same.WAV"]},
    ]
    train.write_text("\n".join(map(json.dumps, records)), encoding="utf-8-sig")
    original = train.read_bytes()
    result = invoke(train, root)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        f"第 1 行\t{a}", f"第 3 行\t{a}", f"第 3 行\t{b}", f"第 4 行\t{b}", f"第 5 行\t{a}"]
    assert "命中 4 条，去重后 2 个 WAV" in result.stderr
    assert "第 6 行" in result.stderr and "missing.wav" in result.stderr
    assert train.read_bytes() == original


def test_parallel_offsets_and_bad_input(tmp_path, monkeypatch, capsys):
    root = tmp_path / "target"
    root.mkdir()
    wav = root / "x.wav"
    wav.touch()
    train = tmp_path / "train.jsonl"
    raw = json.dumps({"audios": [encode_chunk_ref(wav, 0, 1, 1)]}).encode()
    train.write_bytes(raw + b'\r\n\nbad\n{"audios":["omnicommitaudio:v1:bad"]}\n' + raw)
    monkeypatch.setattr(finder, "BLOCK", len(raw) + 2)
    monkeypatch.setattr(finder.os, "cpu_count", lambda: 2)
    assert finder.run(train, root) == 1
    out = capsys.readouterr()
    assert out.out.splitlines() == [f"第 1 行\t{wav}", f"第 5 行\t{wav}"]
    assert "第 3 行" in out.err and "第 4 行" in out.err and "解析异常 2 条" in out.err


def test_no_match_and_invalid_folder(tmp_path):
    root = tmp_path / "target"
    root.mkdir()
    train = tmp_path / "train.jsonl"
    train.write_text('{"audios":["another/file.wav"]}', encoding="utf-8")
    result = invoke(train, root)
    assert result.returncode == 0 and not result.stdout and "命中 0 条" in result.stderr
    assert invoke(train, tmp_path / "missing").returncode == 2
