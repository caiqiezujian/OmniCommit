"""Read-only joins to head/tail ASR results, independent of the audit index."""
from contextlib import closing
from pathlib import Path
import sqlite3
import sys

from fastapi.testclient import TestClient
import orjson
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_studio import run
from data_studio.edge_store import EdgeStore, TOPICS
from data_studio.server import create_app
from data_studio.sources import discover, fingerprint
from data_studio.tests.sample import make


def sidecar(root, *, mismatch=False):
    ts = root/"final/timestamped.jsonl"
    target = root/"首尾 #1.sqlite3"
    recordings = [orjson.loads(x)["audios"][0] for x in ts.read_bytes().splitlines()]
    counts = dict.fromkeys(TOPICS, 0)
    rows = {
        1: ("suspect", "review"), 2: ("consistent", "suspect"),
        3: ("consistent", "consistent"), 4: ("error", "uncertain"),
        5: ("suspect", "suspect"),
    }
    with closing(sqlite3.connect(target)) as db, db:
        db.executescript("""
            CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT);
            CREATE TABLE results(id INTEGER PRIMARY KEY,data BLOB);
            CREATE TABLE hits(topic TEXT,clip_id INTEGER,PRIMARY KEY(topic,clip_id)) WITHOUT ROWID;
        """)
        for n, both in rows.items():
            topics = {"edge_all"}
            if both == ("consistent", "consistent"):
                topics.add("edge_ok")
            edges = []
            for side, category in zip(("head", "tail"), both):
                if category == "suspect":
                    topics.add("edge_" + side)
                elif category in ("review", "uncertain"):
                    topics.add("edge_review")
                elif category == "error":
                    topics.add("edge_error")
                edge = dict(side=side, category=category)
                if category != "error":
                    edge.update(start_ms=40, end_ms=1980, anchor_ms=240, ref="我们今天",
                                text="们今天", missing="我", extra="", lang="zh", language="Chinese",
                                track="clean" if n == 1 else "source", reason="开头缺字", warning="")
                edges.append(edge)
            for k in topics:
                counts[k] += 1
                db.execute("INSERT INTO hits VALUES (?,?)", (k,n))
            result = dict(audio="other.wav" if mismatch else recordings[n-1], edges=edges)
            db.execute("INSERT INTO results VALUES (?,?)", (n, orjson.dumps(result)))
        summary = dict(version=1, source=fingerprint(ts), rows=len(rows), counts=counts, pilot=True)
        db.execute("INSERT INTO meta VALUES ('summary',?)", (orjson.dumps(summary).decode(),))
    return target


def site(root, path, audit=False):
    sources = discover(root)[0]
    app = create_app(sources, "final", root/"cache", 1, edges=path,
                     audit_dir=root/"reports" if audit else None)
    for cat in app.state.catalogs.values():
        cat.build()
        assert cat.done, cat.error
    return TestClient(app, base_url="http://127.0.0.1")


@pytest.mark.parametrize("audit", [True, False])
def test_edges_search_paging_and_review(tmp_path, audit):
    root = make(tmp_path, 4)
    path = sidecar(root)
    original = path.read_bytes()
    endpoint = "/api/final"
    with site(root, path, audit) as client:
        def ids(**params):
            response = client.get(endpoint+"/list", params=params)
            assert response.status_code == 200, response.text
            return [row["id"] for row in response.json()["rows"]]
        info = client.get(endpoint+"/overview").json()["edges"]
        cfg = client.get("/api/config").json()
        assert next(s for s in cfg["sources"] if s["key"] == "final")["edges"] == info
        assert info["available"] and info["pilot"] and info["rows"] == 5
        assert info["counts"]["edge_head"] == 2
        assert ids(edge="edge_head") == [1, 5]
        assert ids(edge="edge_tail") == [2, 5]
        assert ids(edge="edge_head", grade="B", flags="multi") == [1]
        assert ids(edge="edge_all", limit=2, cursor=2) == [3, 4]
        assert ids(edge="edge_all", limit=2, cursor=5, reverse=True) == [3, 4]
        assert ids(edge="edge_review", q="B:1") == [1]
        assert ids(edge="edge_ok", shuffle=True) == [3]
        assert ids(edge="edge_error") == [4]
        assert ids(edge="edge_head", audit="tail") == ([1,5] if audit else [])
        assert client.get(endpoint+"/list?edge=abc").status_code == 400
        assert client.get("/api/first/list?edge=edge_ok").status_code == 400
        assert "edges" not in client.get("/api/first/item/3").json()
        assert client.get(endpoint+"/item/6").json()["edges"] == []
        assert client.get(endpoint+"/item/4").json()["edges"][0]["category"] == "error"
        url = endpoint+"/item/1"
        point = client.get(url).json()["edges"][0]
        assert point["side"] == "head" and point["missing"] == "我"
        mark = dict(target="edge:head", label="extra", track="clean")
        for path_id, target in [(1, "edge:other"), (6, "edge:head")]:
            resp = client.put(f"{endpoint}/item/{path_id}/mark", headers={"X-Studio":"1"},
                              json=dict(mark, target=target, track=""))
            assert resp.status_code == 400
        result = client.put(url+"/mark", headers={"X-Studio":"1"}, json=mark).json()[0]
        assert result["context"] == dict(point,start=40,end=1980)
        assert result["listened_path"].endswith("cs_000210780.wav")
        assert ids(edge="edge_head",flags="problem") == [1]
        assert client.put(url+"/mark", headers={"X-Studio":"1"}, json=dict(mark, label="")).json() == []
    assert path.read_bytes() == original


def test_mismatched_result_and_source(tmp_path):
    root = make(tmp_path, 4)
    path = sidecar(root, mismatch=True)
    with site(root, path) as client:
        assert client.get("/api/final/item/1").status_code == 422
        assert client.get("/api/final/item/1/audio/other.wav").status_code == 404
        path.touch()
        assert client.get("/api/final/list?edge=edge_head").status_code == 422
    sources = discover(root)[0]
    with pytest.raises(ValueError, match="timestamped"):
        EdgeStore(path, sources["first"])
    with (root/"final/timestamped.jsonl").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="不匹配"):
        EdgeStore(path, sources["final"])


def test_invalid_track_cannot_override_catalog(tmp_path):
    root = make(tmp_path, 4)
    path = sidecar(root)
    with closing(sqlite3.connect(path)) as db, db:
        row = orjson.loads(db.execute("SELECT data FROM results WHERE id=1").fetchone()[0])
        row["edges"][0]["track"] = "/outside.wav"
        db.execute("UPDATE results SET data=? WHERE id=1", (orjson.dumps(row),))
    with site(root, path) as client:
        resp = client.get("/api/final/item/1")
        assert resp.status_code == 422 and "/outside.wav" not in resp.text


def test_cli_selects_final_with_edges(tmp_path, monkeypatch):
    root = make(tmp_path, 4)
    path = sidecar(root)
    def launch(app, **kwargs):
        with TestClient(app, base_url="http://127.0.0.1") as client:
            assert client.get("/api/config").json()["default"] == "final"
    monkeypatch.setattr("uvicorn.run", launch)
    run.main(["--root", str(root), "--state-dir", str(root/"cache"), "--workers", "1",
              "--edges", str(path)])
