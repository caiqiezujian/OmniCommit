"""Only decisions and comparisons enter the report. No audio or GPU needed."""

import sys
from pathlib import Path

import orjson
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edge_recheck.rejudge_report import ACTIONS, publish


def _info(n):
    return {
        "scope": "三类导出",
        "mode": "triage",
        "total": n,
        "workers": 32,
        "min_keep_ms": 3000,
        "export_timestamps": True,
        "report_dir": "/private/recheck",
    }


def _row(n, action="keep", lang="zh", reason=None):
    proof = {
        "state": "exact",
        "reason": "same",
        "itn_resolved": True,
        "ref_numbers": ["1"],
        "asr_numbers": ["1"],
    }
    row = {
        "line": n,
        "audio": "/private/repeat.wav",
        "reason": reason or f"{action}_reason",
        "action": action,
        "explanation": f"建议{ACTIONS[action]}",
        "head": {"ref": "第1名", "text": "第一名", "lang": lang},
        "tail": {"ref": "我是第三名", "text": "我是第", "detail": "/private/wav"},
        "second": {
            "lang": lang,
            "text": "你是第一名我是第",
            "blocks": ["你是第一名", "我是第三名"],
            "first_start_ms": 500,
            "last_start_ms": 4500,
            "previous_end_ms": 3900,
            "block_count": 4,
            "has_previous": True,
            "duration_ms": 6700,
        },
        "rejudge": {
            "lang": lang,
            "previous_reason": "numeric",
            "head": {**proof, "detail": "/private/thing"},
            "first_tail": {"state": "missing", "reason": "cut", "itn_resolved": True},
            "tail": proof,
        },
    }
    if action == "trim_tail":
        row["trim"] = {
            "remove_block": 4,
            "keep_blocks": 3,
            "remove_text": "我是第三名",
            "keep_audio_ms": [0, 3900],
        }
    return row


def _read(path):
    return [orjson.loads(r) for r in path.read_bytes().splitlines()]


def test_all_actions_sparse_lines_and_sampling(tmp_path):
    rows = [_row(1001, "keep"), _row(1248, "drop", "ko"), _row(1997, "trim_tail"), _row(2130, "review")]
    rows[-1]["rejudge"].update(previous_reason="read_error", head={}, tail={})
    rows[-1]["second"] = {"error": "read_error", "detail": "/private/io"}
    summary = publish(tmp_path, iter(rows), _info(len(rows)), 3)
    assert summary == orjson.loads((tmp_path / "summary.json").read_bytes())
    assert summary["counts"] == {"keep": 1, "drop": 1, "review": 1, "trim_tail": 1}
    assert summary["suggested_usable"] == 2
    assert summary["itn_resolved"] == 3
    assert summary["itn_resolved_by_action"]["review"] == 0
    assert sum(summary["itn_resolved_by_language"]["zh"].values()) == 2
    assert summary["by_language"]["ko"]["drop"] == 1
    assert summary["by_previous_reason"]["numeric"]["keep"] == 1
    assert summary["by_reason"]["trim_tail_reason"]["trim_tail"] == 1
    for row in rows:
        assert _read(tmp_path / f"{row['action']}.jsonl") == [row]
    for name in ("examples.jsonl", "examples.md", "report.md", "summary.json"):
        assert b"/private" not in (tmp_path / name).read_bytes()
    samples = _read(tmp_path / "examples.jsonl")
    assert len(samples) == summary["sample_rows"] == len(rows)
    example = next(s for s in samples if s["action"] == "trim_tail")
    assert example["trim"]["keep_audio_ms"] == [0, 3900]
    assert example["pairs"]["second"]["ref"] == "你是第一名我是第三名"
    assert example["pairs"]["tail"]["asr"] == "我是第"
    assert example["pairs"]["tail"]["comparison"]["state"] == "missing"
    assert example["pairs"]["second"]["comparison"]["state"] == "exact"
    assert "timestamps/" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_samples_grouped_and_stable(tmp_path):
    rows = [_row(i + 1, lang="zh" if i % 2 else "en", reason="itn" if i < 40 else "fuzzy") for i in range(80)]
    for name in ("first", "second"):
        dst = tmp_path / name
        dst.mkdir()
        summary = publish(dst, iter(rows), _info(len(rows)), 2)
        assert summary["sample_rows"] == 8
        samples = _read(dst / "examples.jsonl")
        assert len({s["line"] for s in samples}) == 8
        assert len({(s["lang"], s["reason"]) for s in samples}) == 4
    assert (tmp_path / "first/examples.jsonl").read_bytes() == (
        tmp_path / "second/examples.jsonl"
    ).read_bytes()


@pytest.mark.parametrize(
    "error", ["action", "duplicate", "count", "old_trim", "last", "end", "short", "overlap"]
)
def test_invalid_staging_data(tmp_path, error):
    rows = [_row(5), _row(7, "trim_tail")]
    if error == "action":
        rows[0]["action"] = "rerun"
    elif error == "duplicate":
        rows[1]["line"] = 5
    elif error == "count":
        rows.pop()
    elif error == "old_trim":
        rows[0]["trim"] = rows[1]["trim"]
    elif error == "last":
        rows[1]["trim"]["remove_text"] = "你是第一名"
    elif error == "end":
        rows[1]["trim"]["keep_audio_ms"] = [0, 300]
    elif error == "short":
        rows[1]["second"]["first_start_ms"] = 1200
    else:
        rows[1]["second"]["overlap"] = True
    with pytest.raises(ValueError):
        publish(tmp_path, iter(rows), _info(2), 3)
    assert not (tmp_path / "summary.json").exists()


def test_zero_reviews(tmp_path):
    summary = publish(tmp_path, iter(()), _info(0), 3)
    assert summary["total"] == 0 and summary["sample_rows"] == 0
    for key in (*ACTIONS, "examples"):
        assert (tmp_path / f"{key}.jsonl").read_bytes() == b""
