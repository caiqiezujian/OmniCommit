"""Exercise the real old plan and decisions with simulated labels, without WAVs or GPUs."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import artifacts
import audit_reuse
import decisions

ZH = "<zh><spk1>我们打算。"
KO = "<ko><spk2>바로 갑니다."
EN = "<en><spk3>We can"


def recording(name, *parts):
    return {
        "audios": [f"/data/{name}.wav"],
        "messages": [{"role": "assistant", "content": "".join(parts)}],
        "output": {"segments": [{"source_text": part} for part in parts]},
        "timestamps": [
            {"start_ms": i * 1200, "end_ms": (i + 1) * 1200} for i in range(len(parts))
        ],
    }


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


@pytest.fixture
def audit(tmp_path, monkeypatch):
    old = tmp_path / "old.jsonl"
    work = tmp_path / "review"
    work.mkdir()
    rows = [
        recording("failed", ZH, KO),
        recording("uncertain", ZH, KO),
        recording("split", ZH, KO),
        recording("conflict", ZH, KO),
        recording("conflict", ZH, KO),
        recording("trim", ZH, KO, EN, "<en><spk3> go now."),
        recording("period", ZH, KO),
    ]
    old.write_bytes(b"".join(map(artifacts.encoded, rows)))
    args = SimpleNamespace(
        timestamps=old,
        work_dir=work,
        workers=1,
        batch_size=4,
        delete_percent=50,
        seed=42,
    )
    plan = artifacts.plan(args)

    def load_batch(work, job, signature):
        labels = {2: "UNCERTAIN", 3: "INCOMPLETE", 5: "INCOMPLETE"}
        results = []
        for item in artifacts.read_candidates(work, job):
            n = item["source_line"]
            result = {"source_line": n}
            if n == 1:
                result["error"] = "模型未正常结束"
            else:
                result["labels"] = {
                    p["id"]: labels.get(n, "COMPLETE") for p in item["boundaries"]
                }
            results.append(result)
        return {"rows": results}

    monkeypatch.setattr(decisions, "load_batch", load_batch)
    artifacts.save(
        work / "inference.json",
        {"plan": plan["signature"], "signature": "a" * 64, "incomplete": [1, 1]},
    )
    decisions.decide(args, plan)
    # Removing the old audio manifest must not prevent auditing the saved decisions.
    old.unlink()
    current, out = tmp_path / "current.jsonl", tmp_path / "out"
    trimmed = recording("trim", ZH, KO, EN)
    trimmed["edge_triage"] = {
        "source_line": 6,
        "action": "trim_tail",
        "bucket": "usable",
        "trimmed": True,
        "keep_blocks": 3,
        "remove_block": 4,
        "keep_audio_ms": [0, 3600],
    }
    new = [
        recording("mono", ZH),
        recording("split", "<zh><spk1>我们", "<zh><spk1>打算。", KO),
        rows[1],
        rows[0],
        rows[3],
        recording("other/split", ZH, KO),
        recording("split", "<zh><spk1>他们打算。", KO),
        recording("no_period", "<zh><spk1>我们打算，", KO),
        trimmed,
        recording("period", ZH[:-1] + ".", KO),
    ]
    current.write_bytes(b"".join(map(artifacts.encoded, new)) + b"broken\n")
    argv = [
        "--timestamps",
        str(current),
        "--old-dir",
        str(work),
        "--output-dir",
        str(out),
        "--workers",
        "2",
    ]
    return current, work, out, argv


def test_reuse_reordered_resegmented_and_trimmed(audit):
    current, work, out, argv = audit
    before = {p: p.read_bytes() for p in [current, *work.iterdir()]}
    audit_reuse.main(argv)
    ok = read(out / "reusable.jsonl")
    bad = read(out / "unmatched.jsonl")
    assert [r["source_line"] for r in ok] == [2, 9]
    assert [r["source_line"] for r in bad] == [3, 4, 5, 6, 7, 9, 10]
    assert all(r["source_audio"] and "[B1]" in r["text"] for r in ok + bad)
    assert all(len(r["boundaries"]) == 1 for r in ok + bad)
    first, prefix = (r["boundaries"][0] for r in ok)
    old = read(work / "decisions.jsonl")[2]["boundaries"][0]
    assert (first["match"], first["decision"], first["replacement"]) == (
        "exact",
        "INCOMPLETE",
        old["replacement"],
    )
    assert (prefix["match"], prefix["id"]) == ("trim_prefix", "B1")
    rejected = {r["source_line"]: r["boundaries"][0] for r in bad}
    assert [rejected[n]["reason"] for n in (3, 4, 5, 6, 7, 9, 10)] == [
        "uncertain",
        "old_failed",
        "ambiguous",
        "audio_not_found",
        "context_changed",
        "trim_context_changed",
        "boundary_changed",
    ]
    assert rejected[9]["id"] == "B2"
    assert len(read(out / "scan_errors.jsonl")) == 1
    counts = artifacts.load(out / "summary.json")["counts"]
    assert (counts["rows"], counts["multilingual"], counts["candidates"]) == (11, 9, 8)
    assert (counts["full_rows"], counts["partial_rows"], counts["no_reuse_rows"]) == (
        1,
        1,
        6,
    )
    assert (
        counts["periods"],
        counts["reusable_points"],
        counts["unmatched_points"],
    ) == (9, 2, 7)
    assert counts["scan_errors"] == 1
    report = (out / "report.md").read_bytes()
    assert report
    with pytest.raises(SystemExit):
        audit_reuse.main(argv)
    assert (out / "report.md").read_bytes() == report
    assert all(p.read_bytes() == raw for p, raw in before.items())


@pytest.mark.parametrize(
    "filename", ["candidates.jsonl", "decisions.jsonl", "failed.jsonl"]
)
def test_reject_incomplete_archive(audit, filename):
    _, work, out, argv = audit
    path = work / filename
    path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[1:]))
    with pytest.raises(SystemExit):
        audit_reuse.main(argv)
    assert not out.exists()


def test_trim_loses_last_switch_and_scans_across_utf8_blocks(audit, monkeypatch):
    current, _, out, argv = audit
    # B2 no longer exists. Restore its original period before comparing the
    # two complete runs around B1. The same prefix without a trim is unsafe.
    prefix = recording("trim", ZH, KO)
    new = [
        dict(
            prefix,
            edge_triage={
                "action": "trim_tail",
                "trimmed": True,
                "bucket": "usable",
                "keep_audio_ms": [0, 2400],
                "keep_blocks": 2,
                "remove_block": 3,
            },
        ),
        prefix,
        recording("split", ZH, KO.replace("spk2", "spk3")),
        recording("trim", ZH, KO, EN, "<en><spk3> go now."),
        recording("mono", "<zh><spk1>这是 Ascend P2。"),
    ]
    current.write_bytes(b"".join(map(artifacts.encoded, new)).rstrip(b"\n"))
    monkeypatch.setattr(artifacts, "BLOCK_BYTES", 123)
    result = audit_reuse.main(argv)
    assert result["counts"]["rows"] == 5
    assert result["counts"]["trim_prefix"] == 1
    assert result["counts"]["reusable_points"] == 3
    assert result["reasons"] == {"context_changed": 2}
    assert [r["source_line"] for r in read(out / "reusable.jsonl")] == [1, 4]
    assert [r["source_line"] for r in read(out / "unmatched.jsonl")] == [2, 3]
    assert result["by_language_pair"]["zh->ko"]["periods"] == 4
    assert result["by_language_pair"]["ko->en"]["kept"] == 1
    single = out.with_name("serial")
    audit_reuse.main([*argv, "--workers", "1", "--output-dir", str(single)])
    for path in out.glob("*.jsonl"):
        assert path.read_bytes() == (single / path.name).read_bytes()


def test_no_candidates(audit):
    current, _, out, argv = audit
    current.write_bytes(artifacts.encoded(recording("mono", ZH)))
    totals = audit_reuse.main(argv)["counts"]
    assert totals["rows"] == 1 and totals["periods"] == 0
    assert not read(out / "reusable.jsonl") and not read(out / "unmatched.jsonl")
