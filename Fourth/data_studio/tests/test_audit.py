"""The full-data audit and the listening desk must refer to the same physical lines."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import sys

import numpy as np
import orjson
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_studio import audit, indexer
from data_studio.audit_store import points
from data_studio.indexer import Catalog, connect
from data_studio.server import create_app
from data_studio.sources import discover, sha, timed
from data_studio.tests.sample import dump, make, sample_row
from data_studio.tests.test_studio import HEADERS, ready


def cases(root):
    make(root, 2)
    target = root/"final/timestamped.jsonl"
    rows = [orjson.loads(r) for r in target.read_bytes().splitlines()]
    first = rows[0]
    for i in (2, 5, 9):
        first["timestamps"][i]["start_ms"] = first["timestamps"][i-1]["end_ms"]
        first["timestamps"][i]["spans"][0]["start_ms"] = first["timestamps"][i-1]["end_ms"]
    first["timestamps"][-1]["end_ms"] = 16420
    first["timestamps"][-1]["spans"][0]["end_ms"] = 16420
    first["synthesis"] = dict(
        sample_rate=16000, total_frames=16500*16,
        clips=[dict(language=lang, start_frame=start*16, end_frame=end*16)
               for lang, start, end in [("zh", 0, 3450), ("en", 3650, 7720),
                                        ("zh", 7900, 13650), ("en", 13700, 16500)]])
    mapping = root/"final/provenance.jsonl"
    prior = orjson.loads(mapping.read_bytes().splitlines()[-1])
    prior.update(shortened=True, check=dict(regions=[
        dict(language=lang, hint_ms=[a, b]) for lang, a, b in
        [("zh", 0, 3450), ("en", 3750, 7720), ("zh", 8000, 10000),
         ("zh", 10000, 13650), ("en", 13800, 16500)]]))
    mapping.write_bytes(dump(dict(pending_line=1))+dump(prior))
    rows[1] = sample_row("missing.wav", [("为什么。", 0, 300, "zh", "spk1"),
                                           ("Why?", 300, 700, "en", "spk2")])
    rows[2]["timestamps"][-1]["spans"][0]["end_ms"] = 16520
    target.write_bytes(b"".join(dump(r) for r in rows))
    return discover(root)[0]["final"]


def test_upgrade_in_place_audit_marks_and_exports(tmp_path, monkeypatch):
    src = cases(tmp_path)
    folder = tmp_path/"report"
    originals = {p: sha(p.read_bytes()) for p in tmp_path.rglob("*") if p.is_file()}
    with ready(tmp_path) as client:
        assert not client.get("/api/final/overview").json()["audit"]["available"]
        body = dict(target="record", label="ok", track="mix")
        assert client.put("/api/final/item/1/mark", headers=HEADERS, json=body).is_success
    cat = Catalog(src, tmp_path/"cache", 1, folder)
    assert not cat.done and cat.counts["rows"] == 4
    cat.build()
    assert cat.done, cat.error
    s = orjson.loads((folder/"summary.json").read_bytes())
    assert (s["total"], s["rows"], s["invalid"]) == (4, 4, 0)
    assert s["points"]["zero"] == 4 and s["counts"]["zero"] == 2
    assert s["points"]["short_zero"] == 3 and s["points"]["period_fast"] == 5
    assert s["points"]["short_zero_hint"] == 2 and s["counts"]["short_zero_hint"] == 1
    assert s["points"]["period_zh_fast"] == 5
    assert s["statistics"]["zero_clip_gap"] == 3
    assert s["counts"]["audio_error"] == s["counts"]["tail_over"] == 1
    assert s["counts"]["tail_close"] == 1
    assert (folder/"report.md").is_file()
    records = [orjson.loads(r) for r in (folder/"zero_switches.jsonl").read_bytes().splitlines()]
    assert [r["line"] for r in records] == [1,1,1,2]
    assert [r["old_hint_gap_ms"] for r in records] == [300,280,150,None]
    assert [r["clip_gap_ms"] for r in records] == [200,180,50,None]
    assert records[0]["track"] == "clean" and records[0]["clean_audio"].endswith("cs_000210780.wav")
    assert (records[0]["play_start_ms"],records[0]["play_end_ms"]) == (1450,5450)
    assert not records[-1]["audio_ok"] and records[-1]["shortened"] is None
    with ready(tmp_path) as client:
        def ids(**params):
            return [r["id"] for r in client.get("/api/final/list",params=params).json()["rows"]]
        assert ids(audit="zero") == [1,2]
        assert ids(audit="zero", grade="B", lang="zh>en") == [1]
        assert ids(audit="zero", cursor=2, limit=1, reverse=True) == [1]
        assert ids(audit="zero", cursor=1) == [2]
        assert ids(audit="audio_error", flags="unseen") == [2]
        assert ids(audit="tail_over") == [3]
        assert ids(audit="tail_safe") == [4]
        assert client.get("/api/final/list?audit=bad").status_code == 400
        assert client.get("/api/final/audit-export?audit=bad").status_code == 400
        out = client.get("/api/final/audit-export?audit=zero&limit=2").content
        assert [orjson.loads(x) for x in out.splitlines()] == records[:2]
        info = client.get("/api/final/overview").json()
        assert info["audit"]["done"] and info["audit"]["points"] == s["points"]
        item = client.get("/api/final/item/1").json()
        assert item["marks"][0]["target"] == "record"
        assert [p["left"] for p in item["events"]] == [2,5,9,11]
        last = item["events"][-1]
        assert last["gap_ms"] == 80 and last["play_start_ms"] == 12500 and last["play_end_ms"] == 16500
        assert client.get("/api/final/item/1/recast").json()["current"]["turns"]
        for target in ("audit:0", "audit:05", "audit:5", "audit:bad"):
            assert client.put("/api/final/item/1/mark", headers=HEADERS,
                              json=dict(target=target, label="cut")).status_code == 400
        for target, label in (("audit:1", "punct"), ("audit:4", "extra")):
            res = client.put("/api/final/item/1/mark", headers=HEADERS,
                             json=dict(target=target, label=label, track="clean"))
            assert res.is_success
        saved = client.get("/api/final/reviews").json()["rows"]
        assert len(saved) == 3
        assert saved[0]["context"]["kind"] == "tail" and saved[0]["context"]["end"] == 16500
        assert saved[1]["context"]["gap_ms"] == 0
    assert all(sha(f.read_bytes()) == v for f,v in originals.items())
    monkeypatch.setattr(audit, "measure", lambda *_a, **_k: pytest.fail("repeated WAV probe"))
    assert Catalog(src, tmp_path/"cache", 1, folder).done
    again = Catalog(src, tmp_path/"cache", 1, tmp_path/"reexport")
    again.build()
    assert again.done and (tmp_path/"reexport/zero_switches.jsonl").read_bytes() == (
        folder/"zero_switches.jsonl").read_bytes()


def test_unknowns_and_exact_boundaries(tmp_path):
    items = [
        ("你好。", 0, 200, "zh-CN", "spk1"), ("你。", 200, 500, "cmn", "spk2"),
        ("是。", 500, 600, "und", "spk2"), ("Dr.", 600, 710.25, "en", "spk2"),
        ("好", 710.25, 800, "zh", "spk2"), ("3.", 800.0001, 900, "en", "spk2"),
        ("14", 980, 1100, "zh", "spk1"), ("Hi.", 1300, 1450, "en", "spk2"),
        ("好。", 1850, 2100, "zh", "spk1"), ("。", 2501, 2550, "ja", "spk2"),
        ("Okay.", 2540, 2720, "en", "spk3"),
    ]
    row = sample_row("sound.wav", items)
    sf.write(tmp_path/"sound.wav", np.full(2720*16, .2), 16000)
    stats = Counter()
    blob, keys = audit.inspect(tmp_path, row, {}, timed(row), stats)
    hits = audit.unpack(blob)
    assert [x["keys"][1] for x in hits[:-1]] == [
        "zero", "gap80", "gap80", "gap200", "gap400", "gap_long", "overlap_switch"]
    assert hits[0]["left"] == 4 and not hits[0]["period"]
    assert not hits[2]["period"] and hits[4]["period"]
    assert stats["row:gap80"] == 1 and stats["event:gap80"] == 2
    assert stats["unknown_language"] == 1 and stats["event:zero"] == 1
    assert "tail_loud" in keys and hits[-1]["gap_ms"] == 0
    assert "zero_quiet" not in keys


@pytest.mark.parametrize("value,bucket", [
    (-.01,"<0"), (0,"[0,80]"), (80,"[0,80]"), (160,"(80,160]"), (320,"(160,320]"),
    (500,"(320,500]"), (999.99,"(500,1000)"), (1000,">=1000")])
def test_tail_bucket(value, bucket):
    assert audit._tail_gap(value) == bucket


def test_multiworker_resume_nested_spans_and_bad_json(tmp_path, monkeypatch):
    monkeypatch.setattr(indexer, "CHUNK", 16)
    sf.write(tmp_path/"a.wav", np.zeros(96000), 16000)
    record = sample_row("a.wav", [("好的。",100,3360,"zh","spk1"),("Sure.",3360,5990,"en","spk2")])
    first, second = record["timestamps"]
    first["spans"].extend(second["spans"])
    first["end_ms"] = 5990
    record["timestamps"] = [first]
    raw = dump(record)
    path = tmp_path/"audio.jsonl"
    path.write_bytes(b"\xef\xbb\xbf" + raw + b"{wrong}\n" + raw + raw.rstrip())
    source = discover(tmp_path,path)[0]["file"]
    cache, folder = tmp_path/"cache", tmp_path/"reports"
    cat = Catalog(source, cache, 2, folder)
    normal = indexer.prefetched

    def interrupt(*args):
        for x in normal(*args):
            yield x
            cat.stop.set()
    monkeypatch.setattr(indexer, "prefetched", interrupt)
    cat.build()
    assert not cat.done and not cat.error and not (folder/"summary.json").exists()
    monkeypatch.setattr(indexer, "prefetched", normal)
    next_cat = Catalog(source, cache, 2, folder)
    assert next_cat.audit.stats["rows"] == 1
    next_cat.build()
    assert next_cat.done, next_cat.error
    with closing(connect(cat.file)) as db:
        assert not points(db, 2)
        assert "zero_quiet" in points(db, 1)[0]["keys"]
        assert (points(db, 4)[0]["left"], points(db, 4)[0]["right"]) == (1, 2)
    assert orjson.loads((folder/"invalid.jsonl").read_bytes())["line"] == 2
    assert next_cat.audit.stats["row:zero"] == next_cat.counts["rows"] == 3
    assert len((folder/"near_tails.jsonl").read_bytes().splitlines()) == 3
    with pytest.raises(ValueError, match="空的"):
        Catalog(source, cache, 1, tmp_path)
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="其他数据"):
        Catalog(discover(tmp_path,path)[0]["file"], cache, 1, folder)


def test_active_service_with_existing_key(tmp_path):
    src = cases(tmp_path)
    app = create_app({"final":src}, "final", tmp_path/"cache", 1, key="a", audit_dir=tmp_path/"audit")
    cat = app.state.catalogs["final"]
    with TestClient(app) as client:
        cat.thread.join(timeout=20)
        assert cat.done and not cat.error
        assert client.get("/api/final/audit-export?audit=period").status_code == 403
        assert client.get("/api/final/list?audit=period",headers={"X-Studio-Key":"a"}).json()["rows"]
