"""Exercise a live Studio reader while edge_asr owns its workspace lock."""
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
import threading
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_studio.live_edges import LiveEdgeStore
from data_studio.sources import discover
from edge_asr import plan, report
from zero_asr.checkpoint import line, result_file, save


@pytest.fixture
def job(tmp_path):
    src = tmp_path / "timestamped.jsonl"
    src.write_bytes(b"".join(line(dict(audio=f"{n}.wav")) for n in range(1, 6)))
    source = discover(tmp_path, src)[0]["file"]
    root = tmp_path / "任务 #1"
    args = SimpleNamespace(output_dir=root, asr_model=tmp_path/"model", state_dir=tmp_path/"cache",
                           block_rows=2, context_ms=3000, pad_ms=200)
    with plan.workspace(args, source) as identity:
        parts = plan.prepare(args, source, identity)["parts"]
        (root/"blocks").mkdir()
        yield root, source, args.state_dir, parts


def block(root, part, head="suspect", tail="consistent"):
    rows = []
    for n in range(part["first"], part["first"] + part["count"]):
        edges = [dict(side=side, category=category, gap_ms=3100, track="source",
                      start_ms=2900, end_ms=6100, ref="开头第"+str(n)+"行", text="转录")
                 for side, category in (("head", head), ("tail", tail))]
        rows.append(line(dict(line=n, audio=f"{n}.wav", edges=edges)))
    path = result_file(root, part)
    save(path, b"".join(rows))
    return path


def ids(store, topic="edge_all"):
    store.check()
    with closing(sqlite3.connect("file::memory:", uri=True)) as db:
        db.execute("ATTACH DATABASE ? AS edge_asr", (store.uri,))
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("DELETE FROM edge_asr.hits")
        return [x[0] for x in db.execute(
            "SELECT clip_id FROM edge_asr.hits WHERE topic=? ORDER BY clip_id", (topic,))]


def test_out_of_order_blocks_cache_and_audio_guard(job, monkeypatch):
    root, source, state, parts = job
    store = LiveEdgeStore(root, source, state)
    assert store.status["live"] and not store.status["done"] and store.status["total"] == 5
    # Simulate an in-progress atomic write and a pilot finishing block 1 first.
    stage = root / "blocks/tmp"
    stage.mkdir()
    (stage / "0000000.jsonl").write_bytes(b"incomplete")
    block(root, parts[1], "consistent", "suspect")
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    store.refresh()
    assert ids(store) == [3,4] and store.status["rows"] == 2
    assert ids(store, "edge_tail") == ids(store, "edge_leading") == ids(store, "edge_trailing") == [3,4]
    assert not store.status["error"]
    assert store.points(4, "4.wav")[0]["ref"] == "开头第4行"
    assert store.points(2, "2.wav") == []
    with pytest.raises(ValueError, match="音频"):
        store.points(3, "4.wav")
    store.close()
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    store = LiveEdgeStore(root, source, state)
    assert store.status["rows"] == 2
    called = []
    results = report.results

    def watch(directory, part):
        called.append(part["id"])
        yield from results(directory, part)

    monkeypatch.setattr(report, "results", watch)
    block(root, parts[2], "error", "uncertain")
    block(root, parts[0], "consistent")
    store.refresh()
    store.refresh()
    assert called == [0, 2]
    assert store.status["done"] and store.status["rows"] == 5
    assert ids(store, "edge_ok") == [1, 2]
    assert ids(store, "edge_review") == ids(store, "edge_error") == [5]
    assert store.status["counts"]["edge_tail"] == 2
    store.close()


def test_incomplete_changed_and_removed(job):
    root, source, state, parts = job
    path = block(root, parts[0])
    path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
    block(root, parts[2])
    store = LiveEdgeStore(root, source, state)
    store.refresh()
    assert store.status["error"] and ids(store) == [5]
    block(root, parts[0])
    store.refresh()
    assert not store.status["error"] and ids(store, "edge_head") == [1, 2, 5]
    block(root, parts[0], "consistent")
    with pytest.raises(ValueError, match="变动"):
        store.points(1, "1.wav")
    store.refresh()
    assert ids(store, "edge_head") == [5] and store.status["counts"]["edge_ok"] == 2
    path.unlink()
    store.refresh()
    assert ids(store) == [5] and store.status["counts"]["edge_ok"] == 0
    store.close()


def test_close_mid_block_and_resume(job, monkeypatch):
    root, source, state, parts = job
    block(root, parts[0])
    block(root, parts[1])
    ready = threading.Event()
    store = LiveEdgeStore(root, source, state)
    results = report.results

    def pause(directory, part):
        for raw, row in results(directory, part):
            if row["line"] == 4:
                ready.set()
                store.stop.wait(3)
            yield raw, row

    with monkeypatch.context() as m:
        m.setattr(report, "results", pause)
        store.start()
        assert ready.wait(3)
        store.close()
        assert not store.thread.is_alive()
    resumed = LiveEdgeStore(root, source, state)
    assert ids(resumed) == [1, 2] and resumed.status["rows"] == 2
    resumed.refresh()
    assert ids(resumed) == [1, 2, 3, 4]
    resumed.close()


def test_source_and_plan_guard(job):
    root, source, state, _ = job
    with pytest.raises(ValueError, match="state-dir"):
        LiveEdgeStore(root, source, root/"cache")
    store = LiveEdgeStore(root, source, state)
    original = (root/"plan.json").read_bytes()
    (root/"plan.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="计划"):
        store.check()
    with pytest.raises(ValueError, match="计划"):
        LiveEdgeStore(root, source, state)
    store.close()
    (root/"plan.json").write_bytes(original)
    source.path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="不匹配"):
        LiveEdgeStore(root, source, state)
