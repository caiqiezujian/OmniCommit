"""Worker scheduling and byte boundaries must not change a seeded plan."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_plan_translation import DIRECT, SPK_CHANGE, WAIT, lines, stamps, train
import translate_pipeline as p


def write_mixed(path, rows):
    # Include a BOM, blank/invalid physical rows, both line endings and no final LF.
    chunks = [b"\xef\xbb\xbf"]
    for i, row in enumerate(rows):
        if i:
            chunks.append(b"\r\n" if i % 2 else b"\n")
        chunks.append((row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)).encode())
    path.write_bytes(b"".join(chunks))


@pytest.mark.parametrize("percent,requested,selected", [(15, 3, 3), (100, 22, 17)])
def test_parallel_sampling_matches_serial_across_blocks(tmp_path, monkeypatch, percent, requested, selected):
    monkeypatch.setattr(p, "ALIGNED_HISTORY", False)
    def pair(path, lang="zh"):
        parts = ["交接记录" * 400 if path.name == "0.wav" else "你好，", "明天", "几点", "开会？"]
        row = train(path, [DIRECT + parts[0], WAIT, DIRECT + SPK_CHANGE + parts[1],
                           DIRECT + parts[2], DIRECT + parts[3]])
        return row, stamps(path, *((lang, text) for text in parts))

    clean, refs = zip(*(pair(tmp_path / f"{i}.wav") for i in range(17)))
    noisy = train(tmp_path / "noise" / "acoustic_0.wav",
                  [msg["content"] for msg in clean[0]["messages"][2:-2:2]])
    ambiguous, duplicate = pair(tmp_path / "duplicate.wav")
    arabic, excluded = pair(tmp_path / "ar.wav", "ar")
    unsupported, unknown = pair(tmp_path / "nl.wav", "nl")
    rows = [clean[0], "", "{", arabic, ambiguous, unsupported, pair(tmp_path / "missing.wav")[0],
            *clean[1:9], noisy, *clean[9:]]
    annotations = [refs[0], "  ", "{", excluded, duplicate, unknown, *reversed(refs[1:]), duplicate]
    training, timestamps = tmp_path / "train.jsonl", tmp_path / "stamps.jsonl"
    write_mixed(training, rows)
    write_mixed(timestamps, annotations)
    monkeypatch.setattr(p, "TRAIN_JSONL", training)
    monkeypatch.setattr(p, "TIMESTAMP_JSONL", timestamps)
    monkeypatch.setattr(p, "DRY_RUN", True)
    monkeypatch.setattr(p, "PERCENT", percent)
    monkeypatch.setattr(p, "SEED", 307)
    # Split inside the first multibyte character. The long first row spans several whole blocks.
    boundary = training.read_bytes().index("交".encode()) + 1
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    for out, workers, block in ((serial, 1, 2**21), (parallel, 3, boundary)):
        monkeypatch.setattr(p, "OUTPUT_DIR", out)
        monkeypatch.setattr(p, "SAMPLE_WORKERS", workers)
        monkeypatch.setattr(p, "SAMPLE_BLOCK_BYTES", block)
        assert p.main() == 0

    for name in ["input.txt", "sampled_train.jsonl", "skipped.jsonl", "stats.json", "manifest.json",
                 *(f"shards/part-{i:02d}/input.txt" for i in range(16))]:
        assert (serial / name).read_bytes() == (parallel / name).read_bytes()
    report = json.loads((parallel / "stats.json").read_text(encoding="utf-8"))
    assert (report["timestamp_rows"], report["unindexable_timestamp_rows"]) == (22, 1)
    assert (report["train_rows"], report["eligible"], report["excluded_by_translation_check"]) == (23, 19, 1)
    assert (report["seed"], report["requested"], report["eligible_timestamps"]) == (307, requested, 17)
    assert (report["selected"], report["shortfall"]) == (selected, requested - selected)
    assert [(r["train_line"], r["reason"]) for r in lines(parallel / "skipped.jsonl")] == [
        (3, "invalid_record"), (4, "contains_ar_or_th"), (5, "ambiguous_timestamp"), (7, "missing_timestamp")]
    plans = lines(parallel / "input.txt")
    assert len(plans) == len({r["timestamp_line"] for r in plans}) == selected
    assert [r["sample_id"] for r in plans] == list(range(1, selected + 1))
    assert lines(parallel / "sampled_train.jsonl") == [rows[r["train_line"] - 1] for r in plans]
    for row in plans:
        path = Path(row["source_audio"])
        assert Path(annotations[row["timestamp_line"] - 1]["audios"][0]).name == path.name.removeprefix("acoustic_")

    # Performance settings are not a reason to discard a valid checkpoint.
    monkeypatch.setattr(p, "SAMPLE_WORKERS", 2)
    monkeypatch.setattr(p, "SAMPLE_BLOCK_BYTES", 4096)
    monkeypatch.setattr(p, "prepare_inputs", lambda *_: pytest.fail("unexpected resampling"))
    assert p.main() == 0
