"""Use a real Studio export and live index with repeated audio filenames."""

import sys
from pathlib import Path

import orjson
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_studio.sources import load
from data_studio.tests.sample import dump
from data_studio.tests.test_triage import setup_triage
from data_studio.triage import TriageStore
from data_studio.triage_export import export
from edge_recheck.review_input import open_reviews


def _read(path):
    return [orjson.loads(line) for line in path.read_bytes().splitlines()]


def _save(path, rows):
    path.write_bytes(b"".join(map(dump, rows)))


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / "bc_parallel_switch"
    root.mkdir()
    sources, old = setup_triage(root)
    audit = old.rename(tmp_path / "timestamp_audit")
    source = sources["final"]
    report = audit / "edge_recheck/report"
    # Line 3 is rejected by the zero-gap scan even if the edge scan wants a review.
    excluded, invalid = _read(report / "trim_tail.jsonl")
    excluded.pop("trim")
    excluded.update(action="review", reason="unstable_previous")
    invalid["offset"] = sum(
        map(len, source.path.read_bytes().splitlines(keepends=True)[:5])
    )
    invalid["trim"]["keep_audio_ms"][1] = 4300
    _save(report / "trim_tail.jsonl", [invalid])
    (normal,) = _read(report / "review.jsonl")
    normal.update(
        reason="head_number",
        itn={"head": {"matched": False}},
        head={"lang": "zh", "ref": "十", "text": "7"},
    )
    _save(report / "review.jsonl", [excluded, normal])
    summary = load(report / "summary.json")
    summary["counts"].update(review=2, trim_tail=1)
    (report / "summary.json").write_bytes(dump(summary))
    return source, audit, tmp_path / "triage"


def test_live_matches_export_without_audio(inputs, tmp_path):
    source, audit, triage = inputs
    (source.audio_root / "mixed.wav").unlink()
    info, rows = open_reviews(audit, triage)
    assert info["mode"] == "website" and info["total"] == 2
    live = list(rows)
    assert [row["line"] for row in live] == [6, 7]
    assert live[0]["reason"] == "invalid_prefix" and live[0]["action"] == "review"
    assert "trim" not in live[0] and "去尾" in live[0]["explanation"]
    assert live[1] == _read(audit / "edge_recheck/report/review.jsonl")[1]
    assert live[1]["second"]["detail"] == "hidden"
    export(source, TriageStore(audit, source, tmp_path / "state"), triage)
    source.path.unlink()
    (audit / "zero_asr/full/all.jsonl").unlink()
    original = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    info, rows = open_reviews(audit)
    assert info["mode"] == "triage" and info["total"] == 2
    orjson.dumps(info)
    assert list(rows) == live
    assert original == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_edge_only_explicit(inputs):
    source, audit, triage = inputs
    source.path.unlink()
    with pytest.raises(ValueError, match="--edge-only"):
        open_reviews(audit, triage)
    info, rows = open_reviews(audit, triage, edge_only=True)
    assert [r["line"] for r in rows] == [3, 7]
    assert info["mode"] == "edge_only" and info["total"] == 2


def test_no_export_only_seeks_trim_candidates(inputs, monkeypatch):
    source, audit, triage = inputs
    triage.mkdir()
    reads = []
    from data_studio import triage as studio

    original = studio.read_at

    def observe(f, pos):
        if Path(f.name) == source.path:
            reads.append(pos)
        return original(f, pos)

    monkeypatch.setattr(studio, "read_at", observe)
    info, rows = open_reviews(audit)
    assert info["mode"] == "website" and [r["line"] for r in rows] == [6, 7]
    assert reads == [_read(audit / "edge_recheck/report/trim_tail.jsonl")[0]["offset"]]


def test_empty_export_cannot_fall_back_to_edge_only(inputs, tmp_path):
    source, audit, triage = inputs
    report = audit / "edge_recheck/report"
    # Only the excluded zero-gap row remains in the edge review list.
    excluded, normal = _read(report / "review.jsonl")
    _save(report / "review.jsonl", [excluded])
    (trim,) = _read(report / "trim_tail.jsonl")
    trim["trim"]["keep_audio_ms"][1] = 4000
    _save(report / "trim_tail.jsonl", [trim])
    normal.update(action="keep", reason="itn_match")
    _save(report / "keep.jsonl", _read(report / "keep.jsonl") + [normal])
    s = load(report / "summary.json")
    s["counts"].update(keep=2, review=1)
    (report / "summary.json").write_bytes(dump(s))
    export(source, TriageStore(audit, source, tmp_path / "state"), triage)
    info, rows = open_reviews(audit)
    assert info["total"] == 0 and info["mode"] == "triage" and list(rows) == []
    (triage / "review.jsonl").unlink()
    with pytest.raises(ValueError, match="不完整"):
        open_reviews(audit)


@pytest.mark.parametrize(
    ("error", "match"),
    [
        ("audio", "音频"),
        ("duplicate", "重复"),
        ("missing", "数量"),
        ("wrong_line", "缺少对应"),
        ("summary", "来源"),
        ("evidence", "重复"),
        ("conflict", "重复"),
        ("reason", "原因"),
    ],
)
def test_corruption_rejected(inputs, tmp_path, error, match):
    source, audit, triage = inputs
    export(source, TriageStore(audit, source, tmp_path / "state"), triage)
    path = triage / "review.jsonl"
    rows = _read(path)
    if error == "audio":
        # Same name, wrong directory.
        rows[0]["audios"][0] = str(tmp_path / "mixed.wav")
    elif error == "duplicate":
        rows.append(rows[-1])
    elif error == "missing":
        rows.pop()
    elif error == "wrong_line":
        rows[-1]["edge_triage"]["source_line"] = 8
    elif error == "summary":
        s = load(triage / "summary.json")
        s["input"] = "wrong-file"
        (triage / "summary.json").write_bytes(dump(s))
    elif error == "evidence":
        path = audit / "edge_recheck/report/review.jsonl"
        rows = _read(path)
        rows.append(rows[-1])
    elif error == "conflict":
        path = audit / "edge_recheck/report/review.jsonl"
        rows = _read(path)
        rows[0]["line"] = 6
    elif error == "reason":
        rows[-1]["edge_triage"]["reason"] = "other"
    _save(path, rows)
    with pytest.raises(ValueError, match=match):
        list(open_reviews(audit, triage)[1])
