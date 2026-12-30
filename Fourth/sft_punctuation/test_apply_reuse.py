"""Apply an actual audit with simulated Qwen labels, without audio or a GPU."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import apply_reuse
import artifacts
import audit_reuse
import decisions
from test_audit_reuse import EN, KO, ZH, read, recording


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    current = tmp_path / "timestamped.jsonl"
    old, audit, out = (tmp_path / name for name in ("old", "audit", "out"))
    old.mkdir()
    mixed = recording("mix", ZH, KO, EN)
    mixed["edge_triage"] = {
        "action": "trim_tail",
        "trimmed": True,
        "keep_blocks": 3,
        "remove_block": 4,
        "keep_audio_ms": [0, 3600],
    }
    rows = [
        recording("mono", ZH),
        recording("keep", ZH, KO),
        mixed,
        recording("unknown", ZH, KO),
    ]
    current.write_bytes(b"".join(map(artifacts.encoded, rows)))
    artifacts.save(
        tmp_path / "trim_tail.jsonl", {"final_line": 3, "keep_audio_ms": [0, 3600]}
    )
    args = SimpleNamespace(
        timestamps=current,
        work_dir=old,
        workers=1,
        batch_size=8,
        seed=42,
        delete_percent=0,
    )
    plan = artifacts.plan(args)
    labels = [
        {"source_line": 2, "labels": {"B1": "COMPLETE"}},
        {"source_line": 3, "labels": {"B1": "UNCERTAIN", "B2": "INCOMPLETE"}},
        {"source_line": 4, "labels": {"B1": "UNCERTAIN"}},
    ]
    monkeypatch.setattr(decisions, "load_batch", lambda *_: {"rows": labels})
    artifacts.save(
        old / "inference.json",
        {"plan": plan["signature"], "signature": "a" * 64, "incomplete": [1]},
    )
    decisions.decide(args, plan)
    source = ["--timestamps", str(current)]
    audit_reuse.main(
        [*source, "--old-dir", str(old), "--output-dir", str(audit), "--workers", "1"]
    )
    argv = [
        *source,
        "--audit-dir",
        str(audit),
        "--output-dir",
        str(out),
        "--workers",
        "2",
    ]
    return current, audit, out, argv


def test_apply_only_matched_switches(prepared):
    current, audit, out, argv = prepared
    index = current.with_name("trim_tail.jsonl")
    original = {p: p.read_bytes() for p in (current, index, *audit.iterdir())}
    apply_reuse.main(argv)
    expected = read(current)
    expected[2].update(recording("mix", ZH, KO[:-1] + ",", EN))
    assert read(out / "timestamped.jsonl") == expected
    assert (out / index.name).read_bytes() == original[index]
    counts = artifacts.load(out / "summary.json")["counts"]
    assert counts["rows"] == 4 and counts["changed_rows"] == 1
    assert counts["reusable_points"] == counts["unmatched_points"] == 2
    assert counts["kept"] == counts["applied_comma"] == 1
    assert counts["applied_removal"] == counts["skipped_points"] == 0
    assert (out / "report.md").read_bytes()
    assert all(p.read_bytes() == data for p, data in original.items())


@pytest.mark.parametrize("name", ["reusable", "unmatched", "truncated", "wrong_mark"])
def test_bad_audit_never_published(prepared, name):
    _, audit, out, argv = prepared
    path = audit / ("unmatched.jsonl" if name == "unmatched" else "reusable.jsonl")
    rows = read(path)
    if name == "reusable":
        rows[0]["sha256"] = "0" * 64
    elif name == "truncated":
        rows.pop(0)
    elif name == "wrong_mark":
        rows[1]["boundaries"][0]["replacement"] = "!"
    else:
        rows[0]["boundaries"][0]["id"] = "B2"  # Already included in reusable.
    path.write_bytes(b"".join(map(artifacts.encoded, rows)))
    with pytest.raises(SystemExit):
        apply_reuse.main(argv)
    assert not out.exists()
