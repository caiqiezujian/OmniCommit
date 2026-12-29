"""Read the exact zero_asr export format; only model predictions are synthetic."""
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import sqlite3
import sys

import orjson
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_studio import zero_store
from data_studio.sources import discover, load
from data_studio.tests.sample import dump
from data_studio.zero_store import TOPICS, ZeroStore
from zero_asr import infer, run
from zero_asr.tests.test_pipeline import Fake, fixture


def exported(root, repeat=1):
    argv = fixture(root, repeat)
    args = run.parse(argv + ["--prepare-only"])
    run.run(args)
    dest = args.output_dir
    (dest/"blocks").mkdir()
    jobs = list(map(orjson.loads, (dest/"jobs.jsonl").read_bytes().splitlines()))
    rows = infer.evaluate(Fake(), [infer.load(j, root, 320) for j in jobs[:2]])
    if repeat > 1:
        rows += [dict(rows[0], line=2, category="review"), dict(rows[1], line=2, category="uncertain")]
    if repeat > 2:
        rows += [dict(rows[0], line=3, category="consistent", reasons=[]),
                 infer.load(dict(jobs[5], audio="mixed.wav", error="短语太长"), root, 320)]
    (dest/"blocks/0000000.jsonl").write_bytes(b"".join(map(dump, rows)))
    run.run(run.parse(argv + ["--report-only"]))
    source = discover(root, args.timestamps)[0]["file"]
    return dest, source, root / "审听 # cache"


def test_topics_offsets_and_read_only(tmp_path, monkeypatch):
    args = exported(tmp_path, 3)
    root, src, _ = args
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    store = ZeroStore(*args)
    assert store.status == dict(available=True, events=6, rows=3,
        counts=dict(zip(TOPICS, (3, 1, 1, 1, 1, 1, 1, 1))),
        points=dict(zip(TOPICS, (6, 2, 1, 1, 1, 1, 1, 1))))
    with closing(sqlite3.connect(store.uri, uri=True)) as db:
        assert db.execute("SELECT clip_id FROM hits WHERE topic='zero_suspect'").fetchall() == [(1,)]
        with pytest.raises(sqlite3.OperationalError):
            db.execute("DELETE FROM hits")
    first, second = store.points(1, "mixed.wav")
    assert first["track"] == "clean" and "path" not in first and "clean_audio" not in first
    assert first["left"]["last"] == 1 and first["right"]["first"] == 2
    assert first["index"] == 1 and second["index"] == 2
    assert first["cut_ms"] == 2000 and second["cut_ms"] == 4000
    assert "左侧" in first["reason_text"] and "320" in first["probe_asr"]
    assert first["zero_topics"] == ["zero_all", "zero_suspect", "zero_early"]
    assert "zero_late" in second["zero_topics"]
    assert [p["zero_topics"][-1] for p in store.points(2, "mixed.wav")] == ["zero_review", "zero_uncertain"]
    ok, error = store.points(3, "mixed.wav")
    assert ok["reason_text"] and error["track"] == "unavailable" and "text" not in error["left"]
    assert store.points(4, "unused.wav") == []
    with pytest.raises(ValueError, match="不匹配"):
        store.points(1, "wrong.wav")
    monkeypatch.setattr(zero_store, "_scan", lambda *_: pytest.fail("rebuilt complete index"))
    assert ZeroStore(*args).points(1, "mixed.wav") == [first, second]
    assert all(p.read_bytes() == data for p, data in before.items())
    src.path.write_bytes(b"other\n")
    with pytest.raises(ValueError, match="已改变"):
        store.check()
    with pytest.raises(ValueError, match="不匹配"):
        ZeroStore(*args)


def test_resume_after_complete_recording(tmp_path, monkeypatch):
    args = exported(tmp_path, 3)
    monkeypatch.setattr(zero_store, "CHECKPOINT_ROWS", 1)
    validate = zero_store._validate
    def interrupt(row):
        if (row["line"], row["index"]) == (2, 2):
            raise KeyboardInterrupt
        return validate(row)
    monkeypatch.setattr(zero_store, "_validate", interrupt)
    with pytest.raises(KeyboardInterrupt):
        ZeroStore(*args)
    visited = []
    def collect(row):
        visited.append(row["line"])
        return validate(row)
    monkeypatch.setattr(zero_store, "_validate", collect)
    store = ZeroStore(*args)
    assert visited == [2, 2, 3, 3]
    assert len(store.points(1, "mixed.wav")) == 2 and store.status["events"] == 6


@pytest.mark.parametrize("case", ["duplicate", "truncated", "track", "window", "pilot", "missing_text"])
def test_invalid_outputs(tmp_path, case):
    args = exported(tmp_path)
    path = args[0] / "full/all.jsonl"
    first, second = map(orjson.loads, path.read_bytes().splitlines())
    if case == "duplicate":
        second["index"] = first["index"]
    elif case == "track":
        first["track"] = "/unexpected.wav"
    elif case == "window":
        second["right"]["start_ms"] += 1
    elif case == "pilot":
        report = path.with_name("summary.json")
        report.write_bytes(dump(dict(load(report), pilot=True)))
    elif case == "missing_text":
        second["right"]["text"] = None
    path.write_bytes(dump(first) + (b"" if case == "truncated" else dump(second)))
    with pytest.raises(ValueError):
        ZeroStore(*args)


def test_empty_audit(tmp_path):
    src, events = tmp_path/"rows.jsonl", tmp_path/"zero.jsonl"
    src.touch()
    events.touch()
    args = run.parse(["--timestamps", str(src), "--events", str(events)])
    run.run(args)
    store = ZeroStore(args.output_dir, discover(tmp_path, src)[0]["file"], tmp_path/"index")
    assert store.status["rows"] == store.status["events"] == 0
    assert store.status["counts"] == store.status["points"] == dict.fromkeys(TOPICS, 0)


def test_audio_root_change_requires_absolute_tracks_and_keeps_clean_warning(tmp_path):
    root, src, state = exported(tmp_path)
    moved = replace(src, audio_root=tmp_path/"other")
    ZeroStore(root, src, state)  # The check also applies when the index is reused.
    with pytest.raises(ValueError, match="相对路径"):
        ZeroStore(root, moved, state)
    path = root/"full/all.jsonl"
    rows = list(map(orjson.loads, path.read_bytes().splitlines()))
    for r in rows:
        r.update(audio=str(tmp_path/r["audio"]), warning="主音轨不可用，按审听时长校验干声")
    path.write_bytes(b"".join(map(dump, rows)))
    with pytest.raises(ValueError, match="相对路径"):
        ZeroStore(root, moved, state)
    for r in rows:
        r.update(clean_audio=str(tmp_path/r["clean_audio"]))
    path.write_bytes(b"".join(map(dump, rows)))
    store = ZeroStore(root, moved, state)
    assert store.points(1, rows[0]["audio"])[0]["warning"] == rows[0]["warning"]
