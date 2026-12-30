"""Round trip from the three-way review to supervised audio references."""

import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import orjson
import pytest

FOURTH = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]
from recast_1s import recast_record

from data_studio import run
from data_studio.sources import load
from data_studio.tests.sample import sample_row
from data_studio.tests.test_triage import setup_triage
from data_studio.triage import TriageStore
from data_studio.triage_export import export, retained_record
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.timestamped_source import parse_record


def test_export_full_rows_and_recast(tmp_path):
    sources, folder = setup_triage(tmp_path)
    audio = tmp_path / "mixed.wav"
    source = sources["final"]
    originals = {
        p: p.read_bytes() for p in (audio, source.path, *folder.rglob("*.jsonl"))
    }
    out = tmp_path / "classification"
    args = [
        "--triage",
        str(folder),
        "--root",
        str(tmp_path),
        "--audio-root",
        str(tmp_path),
        "--state-dir",
        str(tmp_path / "cache"),
        "--export-triage",
        str(out),
    ]
    run.main(args)

    def rows(name):
        return list(
            map(orjson.loads, (out / (name + ".jsonl")).read_bytes().splitlines())
        )

    usable, filtered, review = map(rows, ("usable", "filtered", "review"))
    summary = load(out / "summary.json")
    assert summary["counts"] == {"usable": 4, "filtered": 3, "review": 1}
    assert summary["total"] == 8 and summary["trimmed"] == 1
    assert [row.get("edge_triage", {}).get("action") for row in usable] == [
        None,
        "keep",
        "trim_tail",
        None,
    ]
    assert [r["edge_triage"]["source_line"] for r in filtered] == [1, 3, 5]
    assert review[0]["edge_triage"]["source_line"] == 7
    assert all(len(r["timestamps"]) == 3 for r in filtered + review)
    assert all(r["audios"] == [str(audio)] for r in usable + filtered + review)
    trimmed = usable[2]
    assert len(trimmed["timestamps"]) == len(trimmed["output"]["segments"]) == 2
    assert trimmed["edge_triage"]["keep_audio_ms"] == [0, 4000]
    assert "下班" not in trimmed["messages"][-1]["content"]
    assert "下班" in usable[0]["messages"][-1]["content"]
    assert parse_record(trimmed, 4000)[-1].end_ms == 4000
    for policy in ("keep", "short-open"):
        opts = SimpleNamespace(
            tail_policy=policy, continuation_gap_ms=300, number_format="normalized"
        )
        for row, end in zip(usable, (6, 6, 4, 6)):
            train, _, _ = recast_record(row, out, opts)
            assert decode_chunk_ref(train["audios"][-1])["end"] == end
            if end == 4:
                assert train["recast"]["source_frames"] == 96000
                assert train["recast"]["supervised_frames"] == 64000
                assert "下班" not in str(train["messages"])
        for row in filtered + review:
            with pytest.raises(ValueError, match="仅可用"):
                recast_record(row, out, opts)
        bad = deepcopy(trimmed)
        bad["edge_triage"]["keep_audio_ms"][-1] = 4200
        with pytest.raises(ValueError, match="去尾"):
            recast_record(bad, out, opts)
    before = (out / "usable.jsonl").read_bytes()
    with pytest.raises(SystemExit):
        run.main(args)
    assert before == (out / "usable.jsonl").read_bytes()
    assert originals == {p: p.read_bytes() for p in originals}


def test_prefix_preserves_tags_and_children():
    row = sample_row(
        "clip.wav",
        [
            ("上午", 0, 1200, "zh", "spk1"),
            ("开会", 1580, 3120.5, "zh", "spk1"),
            ("散会", 3360, 5200, "zh", "spk1"),
        ],
    )
    row["output"] = orjson.dumps(row["output"]).decode()
    row["messages"][0].update(
        content="<zh><spk1>上午开会散会", content_original="<zh><spk1>上午开会散会"
    )
    row["timestamps"].reverse()
    trim = {
        "keep_audio_ms": [0, 3120.5],
        "keep_blocks": 2,
        "remove_block": 3,
        "remove_text": "散会",
    }
    prefix = retained_record(row, trim)
    assert prefix["timestamps"][-1]["spans"][0]["end_ms"] == 3120.5
    assert len(orjson.loads(prefix["output"])["segments"]) == 2
    assert prefix["messages"][0]["content"] == prefix["messages"][0]["content_original"]
    assert "".join(u.text for u in parse_record(prefix, 3120.5)) == "上午开会"
    assert len(row["timestamps"]) == 3
    with pytest.raises(ValueError, match="边界"):
        retained_record(row, dict(trim, keep_audio_ms=[0, 3300]))
    with pytest.raises(ValueError, match="块数"):
        retained_record(row, dict(trim, keep_blocks=1))


def test_export_stale_decision_never_publishes(tmp_path):
    sources, folder = setup_triage(tmp_path)
    path = folder / "edge_recheck/report/trim_tail.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    lines[-1] = (
        orjson.dumps(dict(orjson.loads(lines[-1]), source_sha256="a" * 64)) + b"\n"
    )
    path.write_bytes(b"".join(lines))
    src = sources["final"]
    store = TriageStore(folder, src, tmp_path / "cache")
    with pytest.raises(ValueError, match="第 6 行"):
        export(src, store, tmp_path / "result")
    assert not (tmp_path / "result").exists()


@pytest.mark.parametrize("safe", [True, False])
def test_report_with_rerun_offset_is_checked_before_classifying(tmp_path, safe):
    sources, folder = setup_triage(tmp_path)
    src = sources["final"]
    path = folder / "edge_recheck/report/trim_tail.jsonl"
    records = list(map(orjson.loads, path.read_bytes().splitlines()))
    records[-1]["offset"] = sum(map(len, src.path.read_bytes().splitlines(keepends=True)[:5]))
    if not safe:
        records[-1]["trim"]["keep_audio_ms"][1] = 4300
    path.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in records))
    store = TriageStore(folder, src, tmp_path / "cache")
    decision = dict(store.decisions())[6]
    assert decision["bucket"] == ("usable" if safe else "review")
    assert ("trim" in decision) == safe
    out = tmp_path / "result"
    summary = export(src, store, out)
    assert summary["trimmed"] == int(safe)
    if not safe:
        row = orjson.loads((out / "review.jsonl").read_bytes().splitlines()[0])
        assert row["edge_triage"]["reason"] == "invalid_prefix"
        assert len(row["timestamps"]) == 3
