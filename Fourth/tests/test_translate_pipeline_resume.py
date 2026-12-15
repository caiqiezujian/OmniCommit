"""Upgrade the JSON translator's SQLite checkpoint without changing an existing plan."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_translate_pipeline import dataset, lines, stats, translated
import translate_pipeline as p


@pytest.fixture
def plan(tmp_path, monkeypatch):
    settings = dict(TRAIN_JSONL=tmp_path / "train.jsonl", TIMESTAMP_JSONL=tmp_path / "timestamps.jsonl",
                    OUTPUT_DIR=tmp_path / "output", MODEL_NAME="test-local", API_KEY="local-test-key",
                    API_URL="http://127.0.0.1:9307/v1", EXTRA_PARAMS={}, DRY_RUN=False,
                    ALIGNED_HISTORY=False, PERCENT=100, LENGTH_WEIGHTS={2: 1}, SEED=17, SAMPLE_WORKERS=1)
    for key, value in settings.items():
        monkeypatch.setattr(p, key, value)
    monkeypatch.setattr(p, "detector", lambda: None)
    dataset(4)
    manifest = p.prepare(p.OUTPUT_DIR)
    monkeypatch.setattr(p, "prepare_inputs", lambda *_: pytest.fail("unexpected resampling"))
    rows = lines(p.OUTPUT_DIR / "input.txt")
    assert len(rows) == 4 and all(len(row["texts"]) == 2 for row in rows)
    # Recorded with b81a437 for the model, URL and generation settings above.
    old_hash = "abdf855a781625c8d4602f7af90860cb0222187c532823b9a934f911e2638ebc"
    with closing(sqlite3.connect(p.OUTPUT_DIR / "state.sqlite3")) as db, db:
        db.execute("CREATE TABLE settings (id INTEGER PRIMARY KEY, signature TEXT)")
        db.execute("CREATE TABLE results (sample INTEGER PRIMARY KEY, status TEXT, data TEXT)")
        db.execute("INSERT INTO settings VALUES (1,?)", (p.dumps([manifest["checksums"][0], old_hash]),))
        db.execute("INSERT INTO results VALUES (1, 'ok', ?)",
                   (p.dumps(dict(attempts=1, translations=["saved1", "saved2"], issues=[])),))
        db.execute("INSERT INTO results VALUES (2, 'timeout', ?)", (p.dumps(dict(attempts=1, reason="timeout")),))
        db.execute("INSERT INTO results VALUES (3, 'failed', ?)", (p.dumps(dict(attempts=2, reason="invalid_json")),))
    (p.part(p.OUTPUT_DIR, 1) / "timeouts.jsonl").write_text('{"sample_id":2}\n', encoding="utf-8")
    return rows


def test_upgrade_only_retries_legacy_skips_once(plan, monkeypatch):
    calls = []

    async def translate(client, dst, text):
        calls.append(text)
        if text == plan[2]["texts"][1]:
            raise p.Rejected("http_504")
        return translated(dst, text), []

    monkeypatch.setattr(p, "translate_one", translate)
    with monkeypatch.context() as m:
        m.setattr(p, "MODEL_NAME", "different-model")
        assert p.main() == 2 and not calls
    assert p.main() == 0
    assert sorted(calls) == sorted(t for row in plan[1:] for t in row["texts"])
    out = p.OUTPUT_DIR
    saved, retried, new = lines(out / "translated.jsonl")
    assert saved == dict(plan[0], translations=["saved1", "saved2"])
    for actual, row in [(retried, plan[1]), (new, plan[3])]:
        assert actual == dict(row, translations=[translated(row["target_lang"], t) for t in row["texts"]])
    assert not lines(p.part(out, 1) / "timeouts.jsonl")
    timeout, = lines(out / "timeouts.jsonl")
    assert (timeout["sample_id"], timeout["failed_turn"]) == (3, plan[2]["translation_turns"][1])
    assert stats()["api_attempts"] == 6 and stats()["cumulative_attempts"] == 10
    assert p.main() == 0 and len(calls) == 6
    assert lines(out / "timeouts.jsonl") == [timeout]


def test_interrupted_second_fragment_resumes_at_that_fragment(plan, monkeypatch):
    calls = []
    first, second = plan[1]["texts"]

    async def translate(client, dst, text):
        calls.append(text)
        if text == second and calls.count(text) == 1:
            raise p.Problem("interrupt after first fragment")
        return translated(dst, text), ["language_uncertain"]

    monkeypatch.setattr(p, "translate_one", translate)
    assert p.main() == 2
    assert p.main() == 0
    assert calls.count(first) == 1 and calls.count(second) == 2
    assert stats()["succeeded_rows"] == 4
    row = lines(p.OUTPUT_DIR / "translated.jsonl")[1]
    assert row["translations"] == [translated(row["target_lang"], t) for t in (first, second)]
    review = next(x for x in lines(p.OUTPUT_DIR / "review.jsonl") if x["sample_id"] == 2)
    assert [v["turn"] for v in review["issues"]] == row["translation_turns"]


def test_plain_response_preserves_original_spaces_and_rejects_json():
    assert p.parse_translation(" \n你好。\n", "  Hi! ", "zh")[0] == "  你好。 "
    for value in (None, "  ", "<|WAIT|>", "译文\n备注", json.dumps({"items": []})):
        with pytest.raises(p.Rejected):
            p.parse_translation(value, "Hi.", "zh")
