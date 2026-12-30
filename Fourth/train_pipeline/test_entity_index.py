"""Index ordering, ambiguous paths and atomic checkpoint recovery."""

import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "Data-Scripts")]
import entity_index as index
from entity_match import extract_old

from fourth_asr.chunk_refs import encode_chunk_ref
from fourth_asr.protocol import DIRECT
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS


def test_two_process_index_matches_one_process(tmp_path, monkeypatch):
    src = tmp_path / "old.jsonl"
    with src.open("wb") as stream:
        for i in (3, 2, 1, 2, 4):
            row = {
                "audios": [encode_chunk_ref(f"/test/{i}.wav", 0, 1, 1)],
                "messages": [
                    {"role": "system", "content": ENTITY_SPEAKER_DIGITS},
                    {
                        "role": "user",
                        "content": "Entity Reference: 云端, 终端\n<audio>",
                    },
                    {"role": "assistant", "content": DIRECT + "在云端更新。"},
                ],
            }
            stream.write(json.dumps(row, ensure_ascii=False).encode() + b"\n")
    expected_last = json.loads(json.dumps(extract_old(row)))
    monkeypatch.setattr(index, "BLOCK_BYTES", 255)
    results = []
    for workers in (1, 2):
        dest = tmp_path / str(workers)
        stats = index.build_index(src, dest, workers)
        with closing(sqlite3.connect(dest / index.DB_NAME)) as db:
            records = db.execute(
                "SELECT line,path,n,hints FROM old ORDER BY line"
            ).fetchall()
        assert stats["old_rows"] == stats["old_hint_rows"] == 5
        assert records[1] == (2, "/test/2.wav", 2, None)
        assert json.loads(records[-1][3]) == expected_last
        results.append((stats, records))
    assert results[0] == results[1]


@pytest.fixture
def old_train(tmp_path, monkeypatch):
    calls = []

    def extract(row):
        calls.append(row["path"])
        if not row["n"]:
            return None
        return {"path": row["path"], "hints": [{"user": row["user"]}] * row["n"]}

    monkeypatch.setitem(
        sys.modules, "entity_match", SimpleNamespace(extract_old=extract)
    )
    monkeypatch.setattr(index, "BLOCK_BYTES", 77)
    dest = tmp_path / "index"
    db = dest / index.DB_NAME
    yield tmp_path / "train.jsonl", dest, db, calls
    if index._reader.cache_info().currsize:
        index._reader(db, os.getpid()).close()
        index._reader.cache_clear()


def _row(path, n=1):
    user = "Entity Reference: 词表\n<audio>" if n else "Entity Reference list"
    return json.dumps({"path": path, "n": n, "user": user}, ensure_ascii=False).encode()


def test_v2_reindexes_beside_complete_v1(old_train, monkeypatch):
    src, dest, db, calls = old_train
    path = "/one.wav"
    src.write_bytes(_row(path))
    legacy = dest / "hints.sqlite3"
    with monkeypatch.context() as v1:
        v1.setattr(index, "INDEX_VERSION", 1)
        v1.setattr(index, "DB_NAME", legacy.name)
        index.build_index(src, dest, 1)
    original = legacy.read_bytes()
    calls.clear()

    assert db.name == "hints_v2.sqlite3"
    with pytest.raises(ValueError, match="索引版本"):
        index.lookup(legacy, path)
    assert index.build_index(src, dest, 1)["old_hint_rows"] == 1
    assert calls == [path]
    assert index.lookup(db, path)[0] == 1
    assert legacy.read_bytes() == original


def test_resume_and_ambiguity(old_train):
    src, dest, db, calls = old_train
    first = "/one/a.wav"
    other = "/two/a.wav"
    src.write_bytes(
        b"\xef\xbb\xbf"
        + b"\r\n".join(
            [
                _row(first, 2),
                _row(first, 0),
                _row(other).replace(b"Entity", rb"\u0045ntity"),
                _row(first, 1),
            ]
        )
    )
    stats = index.build_index(src, dest, 1)
    assert stats == {
        "old_rows": 4,
        "old_hint_rows": 3,
        "old_hint_turns": 4,
        "duplicate_paths": 1,
        "duplicate_turns": 3,
    }
    assert index.build_index(src, dest, 1) == stats
    assert calls == [first, other, first]
    assert index.lookup(db, first) == (1, None, 3)
    line, data, count = index.lookup(db, other)
    assert (line, count) == (3, 1)
    assert data["hints"][0]["user"] == "Entity Reference: 词表\n<audio>"
    assert index.lookup(db, "/third/a.wav") is None
    src.write_bytes(src.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="旧训练集路径"):
        index.build_index(src, dest, 1)


def test_failed_transaction_retries_whole_group(old_train, monkeypatch):
    src, dest, db, calls = old_train
    paths = [f"/{i}.wav" for i in range(4)]
    lines = [_row(p) + b"\n" for p in paths]
    src.write_bytes(b"".join(lines))
    monkeypatch.setattr(index, "BLOCK_BYTES", len(lines[0]))
    monkeypatch.setattr(index, "COMMIT_BLOCKS", 2)
    module = sys.modules["entity_match"]
    real = module.extract_old

    def fail(row):
        if row["path"] == paths[-1]:
            raise ValueError("invalid hint")
        return real(row)

    monkeypatch.setattr(module, "extract_old", fail)
    with pytest.raises(ValueError, match="第 4 行"):
        index.build_index(src, dest, 1)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT count(*) FROM old").fetchone()[0] == 2
        source, pos, rows = conn.execute(
            "SELECT source,pos,rows FROM progress"
        ).fetchone()
        assert (json.loads(source)[0], pos, rows) == (2, len(lines[0]) * 2, 2)
    with pytest.raises(ValueError, match="尚未完成"):
        index.lookup(db, paths[0])
    monkeypatch.setattr(module, "extract_old", real)
    calls.clear()
    assert index.build_index(src, dest, 1)["old_hint_rows"] == 4
    assert calls == paths[2:]
    assert index.lookup(db, paths[2])[0] == 3


def test_system_prompt_alone_is_not_a_hint(old_train):
    src, dest, _, _ = old_train
    src.write_bytes(_row("/a.wav", 0))
    with pytest.raises(ValueError, match="没有 Entity Reference"):
        index.build_index(src, dest, 1)
