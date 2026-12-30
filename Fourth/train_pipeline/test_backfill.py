"""Round-trip the third batch after a real 2% mix and silence append."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "Data-Scripts")]
import append_silence
import backfill
import checkpoints as cp
import sources
from stages import line
from test_append_silence import _publish, _silence

from fourth_asr.chunk_refs import encode_chunk_ref
from fourth_asr.sft_checks import read_tokens, validate_row
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS, LEGACY_SPEAKER_DIGITS


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    # The first row already has a 2s mixed turn with a hint. Row 2 is plain.
    convert = sources.convert

    def paired(source, raw, n, root):
        data, info, error = convert(source, raw, n, root)
        if n == 1:
            info.update(source_batch="1230/new_data", source_batch_line=6)
        return data, info, error

    monkeypatch.setattr(sources, "convert", paired)
    _publish(tmp_path, count=99)
    silence = tmp_path / "silence.jsonl"
    silence.write_bytes(line(_silence(tmp_path / "quiet.wav")))
    append_silence.append(tmp_path, silence, 1)
    base = tmp_path / "v2/final_with_silence"
    origins = (base / "origins.jsonl").read_bytes().splitlines()
    mapping = [
        dict(json.loads(origins[i]), subset_line=i + 1, has_hint=i == 0)
        for i in range(2)
    ]
    rows = list(map(json.loads, (base / "train.jsonl").read_bytes().splitlines()[:2]))
    rows[0]["messages"][1]["content"] = "Entity Reference: 云端, 云盘\n<audio>"
    rows[1]["messages"][1]["content"] = "Entity Reference: 云端, 华为云\n<audio>"
    rows[1]["messages"][0]["content"] = LEGACY_SPEAKER_DIGITS
    (tmp_path / "v2/new_data").mkdir()
    return base, mapping, rows


def _run(base, mapping, rows, *, fail=False):
    src = base.parent / "new_data"
    # No pristine subset remains. The edited file can be in a different order.
    (src / "mapping.jsonl").write_bytes(b"".join(map(line, mapping)))
    hints = src / "train.jsonl"
    hints.write_bytes(b"".join(map(line, reversed(rows))))
    cmd = [
        sys.executable,
        "-B",
        str(HERE / "run.py"),
        "backfill",
        "--root",
        str(base.parents[1]),
        "--input",
        str(hints),
        "--workers",
        "2",
    ]
    output = base.parent / "final_with_hints"
    result = subprocess.run(cmd, check=False, capture_output=True, timeout=90)
    assert (result.returncode != 0) == fail, (result.stdout, result.stderr)
    if fail:
        assert not output.exists()
    else:
        stamp = cp.identity(output / "train.jsonl")
        subprocess.run(cmd, check=True, timeout=90)
        assert cp.identity(output / "train.jsonl") == stamp
    return output


@pytest.mark.parametrize("blank_existing", [True, False])
def test_backfill_mapped_hints_and_preflight(corpus, blank_existing):
    base, mapping, rows = corpus
    before = (base / "train.jsonl").read_bytes().splitlines(keepends=True)
    if blank_existing:
        rows[0]["messages"][1]["content"] = "<audio>"
    output = _run(base, mapping, rows)
    train = output / "train.jsonl"
    after = train.read_bytes().splitlines(keepends=True)
    assert after[2:] == before[2:]  # Includes residual audio and mixed silence.
    assert (base / "train.jsonl").read_bytes() == b"".join(before)
    assert (base / "origins.jsonl").read_bytes() == (
        output / "origins.jsonl"
    ).read_bytes()
    tokens = read_tokens(output / "train.jsonl.tokens.txt")
    for i, row in enumerate(rows):
        expected = json.loads(before[i])
        if i or not blank_existing:
            expected["messages"][1]["content"] = row["messages"][1]["content"]
        assert json.loads(after[i]) == expected
        validate_row(expected, tokens, check_headers=True)
    summary = cp.read(output / "summary.json")
    cp.require_files(output, summary["files"])
    assert summary["mix"] == cp.read(base / "summary.json")["mix"]
    assert summary["counts"]["mixed"] == 2
    assert (output / "report.md").stat().st_size
    audit = cp.read(output / "train.jsonl.preflight.json")
    assert audit["source"] == str(train) and audit["rows"] == 100
    assert [audit["source_size"], audit["source_mtime_ns"]] == cp.identity(train)
    assert audit["prompt"] == ENTITY_SPEAKER_DIGITS
    assert audit["entity_rows"] == audit["entity_turns"] == 2
    assert audit["first_offsets"] == {"entity": 0, "plain": len(after[0] + after[1])}


def test_cache_routes_to_backfilled_train(corpus, tmp_path):
    output = _run(*corpus)
    cache = output / "train.cache"
    cache.mkdir()
    for name in ("tokens.txt", "check.jsonl", "state.json", "dataset_info.json"):
        (cache / name).touch()
    info = cp.read(output / "train.jsonl.preflight.json")
    info.update(
        hf_model=str(tmp_path.resolve()), entity_probe_verified=True, over_limit=0
    )
    cp.save(cache / "fourth_cache.json", info)
    cmd = [
        sys.executable,
        "-B",
        str(HERE / "run.py"),
        "cache",
        "--with-hints",
        "--root",
        str(tmp_path),
        "--model",
        str(tmp_path),
    ]
    assert str(cache).encode() in subprocess.check_output(cmd, timeout=30)


def test_resume_after_changing_row_length(corpus, monkeypatch):
    base, mapping, rows = corpus
    folder = base.parent / "new_data"
    src = folder / "train.jsonl"
    src.write_bytes(b"".join(map(line, rows)))
    (folder / "mapping.jsonl").write_bytes(b"".join(map(line, mapping)))
    original = (base / "train.jsonl").read_bytes().splitlines(keepends=True)
    # A complete edit ends exactly where the next mapped row starts.
    monkeypatch.setattr(backfill, "CHECKPOINT", len(original[0]))
    checkpoint = base.parent / ".backfilling"
    save = cp.save

    def interrupt(path, data):
        save(path, data)
        if path == checkpoint / "progress.json":
            raise KeyboardInterrupt

    monkeypatch.setattr(cp, "save", interrupt)
    with pytest.raises(KeyboardInterrupt):
        backfill.run(base.parents[1], src, 1)
    state = cp.read(checkpoint / "progress.json")
    assert state["read"] == len(original[0]) < state["written"]
    with (checkpoint / "train.jsonl").open("ab") as stream:
        stream.write(b'{"incomplete":')
    monkeypatch.setattr(cp, "save", save)
    monkeypatch.setattr(backfill, "_prepare", lambda *args: pytest.fail("replanned"))
    monkeypatch.setattr(backfill, "CHECKPOINT", 4096)
    backfill.run(base.parents[1], src, 1)
    output = base.parent / "final_with_hints"
    rows[1]["messages"][0]["content"] = ENTITY_SPEAKER_DIGITS
    assert (output / "train.jsonl").read_bytes() == b"".join(
        [line(rows[0]), line(rows[1]), *original[2:]]
    )
    with src.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="未覆盖"):
        backfill.run(base.parents[1], src, 1)


@pytest.mark.parametrize(
    "fault",
    [
        "mapping",
        "omitted",
        "audio",
        "cut",
        "reply",
        "duplicate",
        "missing",
        "empty",
        "invalid_hint",
        "unchanged",
    ],
)
def test_reject_invalid_backfill(corpus, fault):
    base, mapping, rows = corpus
    if fault == "mapping":
        mapping[1]["source_batch_line"] += 1
    elif fault == "omitted":
        mapping.pop()
        rows.pop()
    elif fault == "audio":
        rows[1]["audios"] = json.loads(
            (base / "train.jsonl").read_bytes().splitlines()[2]
        )["audios"]
    elif fault == "cut":
        rows[0]["audios"] = [
            encode_chunk_ref(rows[0]["recast"]["source_audio"], 0, 1, 1)
        ]
    elif fault == "reply":
        rows[1]["messages"][2]["content"] += "改写"
    elif fault == "duplicate":
        rows[1] = rows[0]
    elif fault == "missing":
        rows.pop()
    elif fault == "invalid_hint":
        rows[0]["messages"][1]["content"] = "Entity Reference: <|WAIT|>\n<audio>"
    elif fault == "unchanged":
        rows = list(
            map(json.loads, (base / "train.jsonl").read_bytes().splitlines()[:2])
        )
    else:
        for row in rows:
            row["messages"][1]["content"] = "<audio>"
    _run(base, mapping, rows, fail=True)
    cp.require_files(base, cp.read(base / "summary.json")["files"])
