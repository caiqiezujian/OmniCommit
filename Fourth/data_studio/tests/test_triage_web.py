"""The small listening desk and the full catalog must refer to the same original row."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_studio import run
from data_studio.server import create_app
from data_studio.tests.test_triage import setup_triage


def test_buckets_and_preview(tmp_path):
    sources, folder = setup_triage(tmp_path)
    app = create_app(sources, "final", tmp_path / "cache", 1, triage=folder)
    app.state.catalogs["final"].build()
    api = "/api/final/"
    with TestClient(app, base_url="http://127.0.0.1") as client:

        def get(path, **params):
            response = client.get(api + path, params=params)
            assert response.status_code == 200, response.text
            return response.json()

        def ids(**params):
            return [r["id"] for r in get("list", **params)["rows"]]

        status = get("overview")["triage"]
        assert status["total"] == 8 and status["trimmed"] == 1
        assert status["counts"] == {"usable": 4, "filtered": 3, "review": 1}
        assert ids() == list(range(1, 9))
        assert ids(bucket="usable") == [2, 4, 6, 8]
        assert ids(bucket="usable", trimmed=True) == [6]
        assert ids(bucket="filtered") == [1, 3, 5]
        assert ids(bucket="review") == [7]
        assert ids(bucket="filtered", limit=2, cursor=1) == [3, 5]
        assert ids(bucket="filtered", limit=2, cursor=5, reverse=True) == [1, 3]
        assert ids(bucket="filtered", q="6") == []
        assert ids(bucket="usable", q="6") == [6]
        assert ids(bucket="review", seed=10, shuffle=True) == [7]
        rows = get("list", bucket="usable")["rows"]
        assert [r["id"] for r in rows if r["trimmed"]] == [6]
        item = get("item/6")
        assert item["triage"]["trim"]["keep_audio_ms"] == [0, 4000]
        assert item["current"][-1]["end"] == 6000
        assert get("item/6/recast")["current"]["turns"][-1]["end"] == 4000
        assert get("item/2/recast")["current"]["turns"][-1]["end"] == 6000
        assert get("item/3")["triage"]["bucket"] == "filtered"
        assert not get("item/3")["triage"].get("trim")
        assert get("item/7")["triage"]["bucket"] == "review"
        assert client.get(api + "list?bucket=bad").status_code == 400
        assert client.get(api + "list?bucket=filtered&trimmed=true").status_code == 400

    plain = create_app(sources, "final", tmp_path / "cache", 1)
    with TestClient(plain, base_url="http://127.0.0.1") as client:
        assert "triage" not in client.get(api + "overview").json()
        assert client.get(api + "list?bucket=usable").status_code == 400
        assert "triage" not in client.get(api + "item/1").json()


def test_triage_cli(tmp_path, monkeypatch):
    _, folder = setup_triage(tmp_path)
    args = [
        "--root",
        str(tmp_path),
        "--state-dir",
        str(tmp_path / "cache"),
        "--workers",
        "1",
        "--audio-root",
        str(tmp_path),
        "--triage",
        str(folder),
    ]
    run.main([*args, "--index-only"])
    seen = []

    def launch(app, **kwargs):
        with TestClient(app, base_url="http://127.0.0.1") as client:
            cfg = client.get("/api/config").json()
            assert cfg["default"] == "final"
            assert next(s for s in cfg["sources"] if s["key"] == "final")["triage"][
                "available"
            ]
            seen.append(True)

    monkeypatch.setattr("uvicorn.run", launch)
    run.main(args)
    assert seen
    with pytest.raises(SystemExit):
        run.main([*args, "--triage", str(tmp_path / "missing")])
