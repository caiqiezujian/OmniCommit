"""Merge three generations of decisions without reading the initial timestamp file."""

from __future__ import annotations

import hashlib
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import orjson
import pytest

FOURTH = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]
from recast_1s import recast_record

from data_studio.tests.sample import dump, sample_row
from data_studio.triage_export import apply_decision
from edge_recheck.timestamp_final import merge
from fourth_asr.chunk_refs import decode_chunk_ref
from paired_speech import align


def _read(path):
    return [orjson.loads(line) for line in path.read_bytes().splitlines()]


def _stamp(wav, line, action):
    end = 3456.5 if line == 8 else 4000
    row = sample_row(
        wav,
        [
            ("早上出发，", 0, 1900, "zh", "spk1"),
            ("下午到达。", 2000, end, "zh", "spk1"),
            ("晚上返回。", 4300, 6000, "zh", "spk1"),
        ],
    )
    row["record_id"] = line
    if line % 2 == 0:
        row["output"] = orjson.dumps(row["output"]).decode()
    if action is None:
        # Untouched usable rows have no source_line field.
        return row
    decision = {
        "action": action,
        "reason": "last_only" if action == "trim_tail" else action,
        "explanation": "测试样本",
        "bucket": {"drop": "filtered", "review": "review"}.get(action, "usable"),
    }
    if action == "trim_tail":
        decision["trim"] = {
            "remove_block": 3,
            "remove_text": "晚上返回。",
            "keep_blocks": 2,
            "keep_audio_ms": [0, end],
        }
    return apply_decision(row, decision, line)


@pytest.fixture
def batch(tmp_path):
    # Every recording intentionally has the very same path, even excluded ones.
    wav = tmp_path / "same.wav"
    with wave.open(str(wav), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        audio.writeframes(bytes(6 * 16000 * 2))
    triage = tmp_path / "triage"
    rejudge = tmp_path / "review_rejudge"
    qwen = tmp_path / "report"
    output = tmp_path / "result"
    output.mkdir()
    for folder, groups in (
        (
            triage,
            {
                "usable": [(1, None), (5, "trim_tail"), (9, "keep"), (12, None)],
                "filtered": [(2, "drop")],
                "review": [(n, "review") for n in (3, 4, 6, 7, 8, 10, 11)],
            },
        ),
        (
            rejudge,
            {
                "keep": [(3, "keep")],
                "drop": [(6, "drop")],
                "trim_tail": [(8, "trim_tail")],
                "review": [(n, "review") for n in (4, 7, 10, 11)],
            },
        ),
        (
            qwen,
            {
                "keep": [(7, "keep")],
                "drop": [(11, "drop")],
                "trim_tail": [(4, "trim_tail")],
                "review": [(10, "review")],
            },
        ),
    ):
        counts = {name: len(rows) for name, rows in groups.items()}
        summary = {"total": sum(counts.values()), "counts": counts}
        if folder == triage:
            summary.update(input=str(tmp_path / "absent.jsonl"), trimmed=1)
            stamps = folder
        else:
            stamps = folder / "timestamps"
            if folder == rejudge:
                summary.update(mode="triage", export_timestamps=True)
            else:
                summary.update(input=str(rejudge), pilot=False, policy="qwen")
        stamps.mkdir(parents=True)
        (folder / "summary.json").write_bytes(dump(summary))
        for name, rows in groups.items():
            (stamps / f"{name}.jsonl").write_bytes(
                b"".join(dump(_stamp(wav, n, act)) for n, act in rows)
            )
    return triage, rejudge, qwen, output


def test_merge_preserves_order_and_bounds_recast(batch, tmp_path):
    out = batch[-1]
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    merge(*batch)
    rows = _read(out / "timestamped.jsonl")
    summary = orjson.loads((out / "summary.json").read_bytes())
    assert summary["total"] == 12
    assert summary["counts"] == {"usable": 8, "filtered": 3, "review": 1, "trimmed": 3}
    assert [row["record_id"] for row in rows] == [1, 3, 4, 5, 7, 8, 9, 12]
    assert all(row["audios"] == [str(tmp_path / "same.wav")] for row in rows)
    expected = [
        (3, 4, "qwen", [0, 4000]),
        (4, 5, "triage", [0, 4000]),
        (6, 8, "rejudge", [0, 3456.5]),
    ]
    index = _read(out / "trim_tail.jsonl")
    assert [
        (r["final_line"], r["source_line"], r["stage"], r["keep_audio_ms"])
        for r in index
    ] == expected
    opts = SimpleNamespace(
        tail_policy="keep", continuation_gap_ms=300, number_format="normalized"
    )
    for final, source, stage, interval in expected:
        row = rows[final - 1]
        meta = row["edge_triage"]
        assert meta["trimmed"] is True and meta["stage"] == stage
        assert meta["action"] == "trim_tail" and meta["bucket"] == "usable"
        assert meta["source_line"] == source and meta["remove_block"] == 3
        assert meta["keep_blocks"] == len(row["timestamps"]) == 2
        assert meta["keep_audio_ms"] == interval
        assert "晚上返回" not in str(row["output"]) + str(row["messages"])
        train, _, _ = recast_record(row, out, opts)
        assert "晚上返回" not in str(train["messages"])
        assert train["recast"]["source_frames"] == 96000
        assert train["recast"]["supervised_frames"] == interval[1] * 16
        assert decode_chunk_ref(train["audios"][-1])["end"] == pytest.approx(
            interval[1] / 1000
        )
    for i in (1, 2, 5, 7, 8):
        assert "晚上返回" in rows[i - 1]["messages"][-1]["content"]
    assert all(p.read_bytes() == raw for p, raw in before.items())


@pytest.mark.parametrize(
    "stage,filename,index,edits",
    [
        (0, "usable", 2, {"source_line": 8}),
        (0, "usable", 1, {"keep_audio_ms": [0, 4200]}),
        (0, "filtered", 0, {"source_line": 3}),
        (1, "review", 1, {"source_line": 4}),
        (1, "trim_tail", 0, {"keep_blocks": 1}),
        (2, "keep", 0, {"source_line": 3}),
        (2, "keep", 0, {"action": "review", "bucket": "review"}),
        (2, "trim_tail", 0, {"keep_audio_ms": [100, 4000]}),
        (2, "trim_tail", 0, {"keep_audio_ms": [0, 6000]}),
    ],
)
def test_reject_misaligned_or_stale_metadata(batch, stage, filename, index, edits):
    path = batch[stage] / ("timestamps" if stage else "") / f"{filename}.jsonl"
    rows = _read(path)
    rows[index]["edge_triage"].update(edits)
    path.write_bytes(b"".join(map(dump, rows)))
    with pytest.raises(ValueError):
        merge(*batch)


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_wrong_count(batch, stage):
    path = batch[stage] / "summary.json"
    summary = orjson.loads(path.read_bytes())
    summary["total"] += 1
    path.write_bytes(dump(summary))
    with pytest.raises(ValueError):
        merge(*batch)


@pytest.mark.parametrize("change", [{"pilot": True}, {"policy": "strict"}])
def test_reject_old_or_pilot_report(batch, change):
    path = batch[2] / "summary.json"
    summary = orjson.loads(path.read_bytes())
    summary.update(change)
    path.write_bytes(dump(summary))
    with pytest.raises(ValueError):
        merge(*batch)


def test_foreign_audio_with_same_basename(batch, tmp_path):
    path = batch[2] / "timestamps/keep.jsonl"
    (row,) = _read(path)
    row["audios"] = [str(tmp_path / "different" / "same.wav")]
    path.write_bytes(dump(row))
    with pytest.raises(ValueError):
        merge(*batch)


def test_mixed_annotation_even_if_audio_and_line_match(batch):
    path = batch[2] / "timestamps/keep.jsonl"
    (row,) = _read(path)
    row["messages"][-1]["content"] = "<zh><spk1>其他批次。"
    path.write_bytes(dump(row))
    with pytest.raises(ValueError):
        merge(*batch)


@pytest.fixture
def paired(tmp_path):
    root = tmp_path / "1230" / "new_data"
    root.mkdir(parents=True)
    parts = ["欢迎使用", " Ascend P2。"]
    pairs, segmented, predictions = [], [], []
    for i in range(4):
        wav = root / ("same.wav" if i == 0 else f"{i}.wav")
        with wave.open(str(wav), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            audio.writeframes(bytes([i, 25]) * 48000)
        pair = {
            "id": str(i),
            "audio": str(wav),
            "text": "".join(parts),
            "audio_sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
            "source_text_path": str(wav.with_suffix(".txt")),
            "source_audio": str(tmp_path / "original" / wav.name),
            "duration_ms": 3000,
        }
        pairs.append(pair)
        if i == 1:  # failed segmentation
            continue
        row = dict(pair, segments=parts)
        segmented.append(row)
        if i == 2:
            predictions.append(dict(row, reason="alignment_failed"))
        else:
            predictions.append(
                align._timestamp(
                    row,
                    3000,
                    (
                        [(0, 920), (960, 2910)],
                        {"valid": True, "zero_words": 0, "max_move_ms": 0},
                    ),
                )
            )
    (root / "pairs.jsonl").write_bytes(b"".join(map(dump, pairs)))
    checkpoint = root / "batch.json"
    checkpoint.write_bytes(dump(predictions))
    align._publish(root, [(checkpoint, segmented)])
    return root


def test_paired_after_all_three_trim_stages(batch, paired, tmp_path):
    merge(*batch)
    old = batch[-1]
    out = tmp_path / "combined"
    out.mkdir()
    summary = merge(*batch[:-1], out, paired_dir=paired)
    assert summary["counts"] == {"usable": 10, "filtered": 3, "review": 1, "trimmed": 3}
    assert summary["total"] == 14
    assert summary["paired_speech"] == {
        "source_batch": "1230/new_data",
        "input": str(paired / "timestamped.jsonl"),
        "added": 2,
        "edge_policy": "edge_asr_direct_pass",
        "align_review": 1,
        "first_line": 9,
        "last_line": 10,
    }
    assert (out / "trim_tail.jsonl").read_bytes() == (
        old / "trim_tail.jsonl"
    ).read_bytes()
    assert (
        (out / "timestamped.jsonl")
        .read_bytes()
        .startswith((old / "timestamped.jsonl").read_bytes())
    )
    new = _read(out / "timestamped.jsonl")[8:]
    assert [r["id"] for r in new] == ["0", "3"]
    original = _read(paired / "timestamped.jsonl")
    for i, row in enumerate(new, 1):
        meta = row["edge_triage"]
        assert meta["stage"] == "paired_speech" and meta["source_line"] == i
        assert meta["bucket"] == "usable" and meta["action"] == "keep"
        assert meta["reason"] == "edge_asr_direct_pass"
        assert meta["trimmed"] is False and "keep_audio_ms" not in meta
        assert row == dict(
            original[i - 1],
            source_batch="1230/new_data",
            source_batch_line=i,
            edge_triage=meta,
        )
    opts = SimpleNamespace(
        tail_policy="keep", continuation_gap_ms=300, number_format="normalized"
    )
    train, _, _ = recast_record(new[0], out, opts)
    assert len(train["audios"]) == 3
    assert decode_chunk_ref(train["audios"][-1])["end"] == 3.0
    assert "Ascend P2" in str(train["messages"])


@pytest.mark.parametrize(
    "case",
    ["path", "original", "digest", "duplicate", "text", "order", "marked", "duration"],
)
def test_reject_paired_conflict(batch, paired, case):
    stamps = _read(paired / "timestamped.jsonl")
    pairs = _read(paired / "pairs.jsonl")
    usable = _read(batch[0] / "usable.jsonl")
    if case == "path":
        usable[0]["audios"] = stamps[0]["audios"]
    elif case == "original":
        pairs[0]["source_audio"] = usable[0]["audios"][0]
    elif case == "digest":
        usable[0]["audio_sha256"] = stamps[0]["audio_sha256"]
    elif case == "duplicate":
        stamps[-1]["audio_sha256"] = pairs[-1]["audio_sha256"] = pairs[0][
            "audio_sha256"
        ]
    elif case == "text":
        pairs[0]["text"] = "被改写的正文"
    elif case == "order":
        stamps.reverse()
    elif case == "marked":
        stamps[0]["edge_triage"] = {"action": "trim_tail"}
    else:
        pairs[0]["duration_ms"] = 2000
    for path, rows in [
        (paired / "timestamped.jsonl", stamps),
        (paired / "pairs.jsonl", pairs),
        (batch[0] / "usable.jsonl", usable),
    ]:
        path.write_bytes(b"".join(map(dump, rows)))
    with pytest.raises(ValueError, match="新批次"):
        merge(*batch, paired_dir=paired)
