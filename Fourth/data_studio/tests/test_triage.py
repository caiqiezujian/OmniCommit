"""Combined review classes use the exact physical line in the full timestamp file."""

import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import orjson
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_studio.sources import discover, fingerprint, load, sha
from data_studio.tests.sample import dump
from data_studio.triage import TriageStore
from zero_asr import infer, run
from zero_asr.tests.test_pipeline import Fake, fixture


def setup_triage(root):
    """Eight copies of one path. The classes must depend on line, never basename."""
    folder = root / "timestamp_audit"
    final = root / "final"
    final.mkdir()
    filename = final / "timestamped.jsonl"
    argv = fixture(root, 8)
    (root / "timestamped.jsonl").rename(filename)
    argv += [
        "--timestamps",
        str(filename),
        "--audio-root",
        str(root),
        "--output-dir",
        str(folder / "zero_asr"),
    ]
    args = run.parse(argv + ["--prepare-only"])
    run.run(args)
    dest = args.output_dir
    (dest / "blocks").mkdir()
    jobs = list(map(orjson.loads, (dest / "jobs.jsonl").read_bytes().splitlines()))
    first = infer.evaluate(Fake(), [infer.load(job, root, 320) for job in jobs[:2]])
    rows = list(first)
    for job in jobs[2:]:
        n, i = job["line"], job["index"]
        if (n, i) == (3, 2):
            rows.append(infer.load(dict(job, error="短语太长"), root, 320))
        else:
            key = ("review", "uncertain")[i - 1] if n == 2 else "consistent"
            rows.append(dict(first[i - 1], line=n, category=key, reasons=[]))
    (dest / "blocks/0000000.jsonl").write_bytes(b"".join(map(dump, rows)))
    run.run(run.parse(argv + ["--report-only"]))

    report = folder / "edge_recheck/report"
    report.mkdir(parents=True)
    actions = {"keep": [4], "drop": [5], "trim_tail": [3, 6], "review": [7]}
    counts = {k: len(v) for k, v in actions.items()}
    summary = {
        "total": 8,
        "candidates": 5,
        "untouched": 3,
        "counts": counts,
        "source": fingerprint(filename),
    }
    (report / "summary.json").write_bytes(dump(summary))
    raw = filename.read_bytes().splitlines(keepends=True)[0]
    last = orjson.loads(raw)["timestamps"][-1]["text_plain"]
    for action, numbers in actions.items():
        with (report / (action + ".jsonl")).open("wb") as f:
            for n in numbers:
                hyp = last if action == "keep" else last[:-3]
                rec = {
                    "line": n,
                    "action": action,
                    "audio": "mixed.wav",
                    "source_sha256": sha(raw),
                    "explanation": {
                        "keep": "末尾匹配",
                        "drop": "多块不一致",
                        "trim_tail": "仅影响末块",
                        "review": "仍需复核",
                    }[action],
                    "tail": {
                        "ref": last,
                        "text": hyp,
                        "start_ms": 4000,
                        "end_ms": 6000,
                        "track": "source",
                    },
                    "second": {
                        "blocks": [last],
                        "text": hyp,
                        "start_ms": 4000,
                        "end_ms": 6000,
                        "block_count": 3,
                        "previous_end_ms": 4000,
                        "track": "source",
                        "detail": "hidden",
                    },
                }
                if action == "trim_tail":
                    rec["trim"] = {
                        "keep_blocks": 2,
                        "remove_block": 3,
                        "keep_audio_ms": [0, 4000],
                        "remove_text": last,
                    }
                f.write(dump(rec))
    return discover(root, audio_root=root)[0], folder


def test_overlay_source_order_and_cache(tmp_path, monkeypatch):
    sources, folder = setup_triage(tmp_path)
    source = sources["final"]
    inputs = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    args = folder, source, tmp_path / "三类 # cache"
    store = TriageStore(*args)
    assert store.status == {
        "available": True,
        "total": 8,
        "counts": {"usable": 4, "filtered": 3, "review": 1},
        "trimmed": 1,
    }
    result = dict(store.decisions())
    assert list(result) == [1, 3, 4, 5, 6, 7]
    assert result[1]["zero"]["category"] == "suspect_early" and result[1]["source_sha256"] is None
    assert result[3]["zero"]["category"] == "invalid_window"
    assert result[3]["action"] == "drop" and "trim" not in result[3]
    assert result[6]["trim"]["keep_audio_ms"] == [0, 4000]
    assert all(row["audio"] == "mixed.wav" for row in result.values())

    raw = source.path.read_bytes().splitlines(keepends=True)[0]
    item = store.decision(6, "mixed.wav", raw)
    assert item["tail"]["ref"] == item["second"]["blocks"][-1]
    assert "detail" not in item["second"] and "source_sha256" not in item
    assert store.decision(2, "mixed.wav", raw)["action"] == "untouched"  # Weak switch evidence only.
    assert store.decision(1, "mixed.wav", raw)["bucket"] == "filtered"
    with pytest.raises(ValueError, match="不匹配"):
        store.decision(6, "mixed.wav", raw + b" ")
    with pytest.raises(ValueError, match="不匹配"):
        store.decision(1, "different.wav", raw)
    with pytest.raises(ValueError, match="超出"):
        store.decision(9, "mixed.wav", raw)
    with closing(sqlite3.connect(store.uri, uri=True)) as db:
        assert db.execute("SELECT clip_id FROM decisions WHERE trimmed=1 ORDER BY clip_id").fetchall() == [
            (6,)
        ]
        with pytest.raises(sqlite3.OperationalError):
            db.execute("DELETE FROM decisions")
    monkeypatch.setattr(
        "data_studio.triage._entries",
        lambda *_: pytest.fail("rebuilding completed cache"),
    )
    assert dict(TriageStore(*args).decisions()) == result
    assert all(p.read_bytes() == data for p, data in inputs.items())
    (folder / "edge_recheck/report/keep.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="已改变"):
        store.check()


@pytest.mark.parametrize(
    "case",
    [
        "truncated",
        "wrong_source",
        "wrong_count",
        "duplicate",
        "wrong_id",
        "wrong_audio",
        "wrong_class",
        "wrong_trim",
        "bad_sha",
        "no_zero",
    ],
)
def test_refuse_wrong_reports(tmp_path, case):
    sources, folder = setup_triage(tmp_path)
    report = folder / "edge_recheck/report"
    if case == "truncated":
        (report / "review.jsonl").write_bytes(b"")
    elif case in ("wrong_source", "wrong_count"):
        meta = report / "summary.json"
        s = load(meta)
        if case == "wrong_source":
            s["source"][1] += 1
        else:
            s["untouched"] -= 1
        meta.write_bytes(dump(s))
    elif case == "no_zero":
        (folder / "zero_asr/full/all.jsonl").write_bytes(b"")
    else:
        path = report / "trim_tail.jsonl"
        first, second = map(orjson.loads, path.read_bytes().splitlines())
        if case == "duplicate":
            second["line"] = 7
        elif case == "wrong_id":
            second["line"] = 9
        elif case == "wrong_audio":
            first["audio"] = "elsewhere.wav"
        elif case == "wrong_class":
            first["action"] = "keep"
        elif case == "wrong_trim":
            first["trim"]["keep_audio_ms"] = [0, 0]
        elif case == "bad_sha":
            second["source_sha256"] = "NOT A HASH"
        path.write_bytes(dump(first) + dump(second))
    with pytest.raises(ValueError):
        TriageStore(folder, sources["final"], tmp_path / "cache")
