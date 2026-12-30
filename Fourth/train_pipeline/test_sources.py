"""Exercise real audio headers, paired source formats and the production recast."""

import hashlib
import json
import sys
import wave
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "Data-Scripts")]
import sources

from fourth_asr.protocol import DIRECT, WAIT
from fourth_asr.sft_checks import validate_row


def wav(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(64000))


def tts(term, *, second=False):
    text = term.strip() + "。"
    fields = (
        {"term": term, "text": text, "split_text": text}
        if second
        else {"术语": term, "句子": text}
    )
    return {
        **fields,
        "audio": "term.wav",
        "timestamps": [{"start_ms": 0, "end_ms": 1500, "text": text}],
    }


def write(path, *rows):
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
    )


def recast(kind, raw, n, root):
    payload, meta, error = sources.convert(kind, raw, n, root)
    assert error is None and payload.endswith(b"\n")
    assert meta["train_sha256"] == hashlib.sha256(payload.rstrip()).hexdigest()
    row = json.loads(payload)
    validate_row(row, decode=True)
    return row, meta


def test_terms_and_residual(tmp_path):
    first, second = [tmp_path / name / "stamps.jsonl" for name in ("old", "new")]
    for path in (first, second):
        wav(path.parent / "term.wav")
    write(first, tts("SPDT"), tts("SPDT"), tts("spdt"), tts("PostgreSQL"))
    bad = tts("PostgreSQL", second=True)
    bad["text"] += " @>"
    write(
        second,
        bad,
        tts(" SPDT ", second=True),
        tts("SPDT", second=True),
        tts("5G", second=True),
    )
    residual = tmp_path / "residual"
    wav(residual / "nested/res.WAV")
    counts = sources.prepare_sources(first, second, residual, tmp_path, 2)
    assert counts["tts1"] == counts["tts1_replaced"] == 2
    assert (
        counts["tts2"] == 3 and counts["tts2_filtered"] == counts["shared_terms"] == 1
    )
    assert (
        json.loads((tmp_path / "tts_filtered.jsonl").read_bytes())["source_line"] == 1
    )
    for name, path, expected in [
        ("tts1", first, [(3, "spdt"), (4, "PostgreSQL")]),
        ("tts2", second, [(2, "SPDT"), (3, "SPDT"), (4, "5G")]),
    ]:
        lines = (tmp_path / f"{name}.jsonl").read_bytes().splitlines()
        for i, (raw, (n, term)) in enumerate(zip(lines, expected, strict=True), 1):
            row, meta = recast(name, raw, i, path.parent)
            assert row["recast"]["source_audio"] == str(path.parent / "term.wav")
            assert meta["source"] == "terms" and meta["terms_batch"] == int(name[-1])
            assert (
                meta["term"] == term
                and meta["source_line"] == meta["timestamp_line"] == n
            )
            assert meta["turn_languages"] == [None, "zh"]
            assert row["messages"][-1]["content"].removeprefix(DIRECT).strip() == term
    row, meta = recast(
        "residual", (tmp_path / "residual.jsonl").read_bytes(), 1, tmp_path
    )
    assert all(m["content"] == WAIT for m in row["messages"][2::2])
    assert meta["source"] == "residual" and meta["timestamp_line"] is None


def test_main_trim_and_short_wait(tmp_path):
    wav(tmp_path / "test.wav")
    labels = ["<zh><spk1>我", "<zh><spk1>明天上午", "<zh><spk1>去北京。"]
    original = {
        "audios": ["test.wav"],
        "messages": [{"role": "assistant", "content": "".join(labels)}],
        "output": {"segments": [{"source_text": label} for label in labels]},
        "timestamps": [
            {"start_ms": a, "end_ms": b}
            for a, b in [(0, 300), (320, 1200), (1210, 1800)]
        ],
        "edge_triage": {
            "bucket": "usable",
            "action": "trim_tail",
            "keep_blocks": 3,
            "keep_audio_ms": [0, 1800],
        },
        "source_batch": "test",
        "source_batch_line": 7,
    }
    row, meta = recast("main", json.dumps(original).encode(), 51, tmp_path)
    assert meta["source_line"] == meta["timestamp_line"] == 51
    assert meta["source_batch_line"] == 7 and meta["source_batch"] == "test"
    assert meta["edge_triage"] == original["edge_triage"]
    assert row["recast"]["supervised_frames"] == 1800 * 16
    assert [m["content"] for m in row["messages"][2::2]] == [
        WAIT,
        DIRECT + "我明天上午去北京",
    ]
    assert {"turn": 1, "kind": "short_deferred"} in row["recast"]["events"]


def test_bad_manifest_and_missing_tts_audio_are_reported(tmp_path):
    write(tmp_path / "bad.jsonl", tts("good", second=True), {"term": "bad"})
    with pytest.raises(ValueError, match="第 2 行"):
        sources.prepare_sources(
            tmp_path / "first", tmp_path / "bad.jsonl", tmp_path, tmp_path, 1
        )
    raw = json.dumps({**tts("missing", second=True), "_source_line": 40}).encode()
    payload, meta, error = sources.convert("tts2", raw, 1, tmp_path)
    assert payload is meta is None and "40" in error and "term.wav" in error
