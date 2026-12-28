import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Data-Scripts"))
import filter_overlap_timestamps as overlap


def wav(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"do not decode or modify")
    return path


def line(row):
    return json.dumps(row, ensure_ascii=False, separators=(", ", ": ")).encode()


def test_two_argument_cli_keeps_original_rows_and_separates_candidates(tmp_path):
    root = tmp_path / "重叠 录音"
    a = wav(root / "a" / "b" / "same.WAV")
    b = wav(root / "same.WAV")
    c = wav(root / "unused.wav")
    other = wav(tmp_path / "重叠 录音_old" / "same.WAV")
    (root / "notes.txt").touch()
    source = tmp_path / "timestamped.jsonl"
    first = line({"audios": [str(a)], "timestamps": [
        {"start_ms": 0, "end_ms": 3500, "language": "zh", "speaker": "spk1"},
        {"start_ms": 2800, "end_ms": 3300, "spans": [{"text": "<en><spk2> Yes."}]}],
        "messages": [{"role": "assistant", "content": "整行保留"}]})
    sibling = line({"audios": [str(other)]})
    relative = line({"audio": "重叠 录音/a/../same.WAV", "timestamps": []})
    many = line({"audios": [str(other), str(a), str(a), str(b)]})
    clip = line({"audios": ["mixed.wav"], "synthesis": {"clips": [{"audio": str(c)}]}})
    absent = line({"audio": str(root / "missing.wav"), "text": str(b)})
    rows = [first, b"", sibling, relative, many, clip, absent, first]
    original = b"\xef\xbb\xbf" + b"\r\n".join(rows)
    source.write_bytes(original)
    result = subprocess.run([sys.executable, "-I", "-S", "-X", "utf8", overlap.__file__, source, root],
                            cwd=tmp_path.parent, capture_output=True, encoding="utf-8", timeout=45)
    assert result.returncode == 0, result.stderr
    assert "覆盖 2/3 个 WAV" in result.stdout
    assert source.read_bytes() == original
    assert a.read_bytes() == b"do not decode or modify"
    assert source.with_suffix(".overlap.jsonl").read_bytes() == b"\n".join(
        [first, relative, many, first, b""])
    assert source.with_suffix(".overlap.candidates.jsonl").read_bytes() == sibling + b"\n" + clip + b"\n"
    assert source.with_suffix(".overlap.unmatched.txt").read_text(encoding="utf-8").splitlines() == [str(c)]


def test_order_across_batches_and_background_mapping(tmp_path, monkeypatch):
    root = tmp_path / "overlap"
    a = wav(root / "a.wav")
    src = tmp_path / "timestamped.background.jsonl"
    original = {"original_synthesis": {"clips": [{"audio": str(a)}]}, "audios": ["other.wav"]}
    mapped = {"audios": ["clean.wav"], "_bc_audio": {"background_audio": str(a), "original_line": 9}}
    rows = [line({"audios": [str(a)], "row": n}) for n in range(15)]
    src.write_bytes(b"\n".join([line(original), b"{}", line(mapped), *rows]))
    monkeypatch.setattr(overlap, "BATCH_BYTES", 32)
    for workers in (1, 3):
        counts = overlap.run(src, root, workers)
        assert counts["matched"] == 16 and counts["covered"] == 1
        assert counts["clip_only"] == counts["no_wav"] == 1
        assert src.with_suffix(".overlap.jsonl").read_bytes().splitlines() == [line(mapped), *rows]
        assert src.with_suffix(".overlap.candidates.jsonl").read_bytes().splitlines() == [line(original)]
        assert not src.with_suffix(".overlap.unmatched.txt").read_bytes()


def test_invalid_input_keeps_previous_outputs_and_reports_physical_line(tmp_path, monkeypatch):
    root = tmp_path / "overlap"
    a = wav(root / "a.wav")
    src = tmp_path / "timestamps.jsonl"
    src.write_bytes(b'{"audio":"elsewhere/other.wav"}')
    assert not overlap.run(src, root, 1)["matched"]
    before = {p: p.read_bytes() for p in tmp_path.glob("timestamps.overlap.*")}
    assert not src.with_suffix(".overlap.jsonl").read_bytes()
    monkeypatch.setattr(overlap, "BATCH_BYTES", 1)
    src.write_bytes(line({"audio": str(a)}) + b"\n\ninvalid")
    with pytest.raises(ValueError, match="第 3 行"):
        overlap.run(src, root, 2)
    assert {p: p.read_bytes() for p in before} == before
    assert not list(tmp_path.glob(".overlap-*"))
    folder = tmp_path / "empty"
    folder.mkdir()
    with pytest.raises(ValueError, match="没有 WAV"):
        overlap.run(src, folder, 1)
