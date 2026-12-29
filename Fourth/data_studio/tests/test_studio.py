"""Run with python -m pytest data_studio/tests from Fourth. No runtime model."""
from contextlib import closing
from io import BytesIO
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import orjson
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_studio import indexer
from data_studio.indexer import Catalog, connect
from data_studio.playback import recast
from data_studio.server import create_app
from data_studio.sources import discover, sha, timed
from data_studio.tests.sample import PARTS, dump, make, sample_row

HEADERS = {"X-Studio": "1"}


def ready(root, path=None, *, key="", cache=None):
    sources, _ = discover(root, path)
    default = next(iter(sources))
    app = create_app(sources, default, cache or root/"cache", 1, key)
    for cat in app.state.catalogs.values():
        if not cat.done:
            cat.build()
        assert cat.done, cat.error
    return TestClient(app, base_url="http://127.0.0.1")


def test_first_and_final_link_to_real_recast(tmp_path):
    import recast_1s
    from fourth_asr.chunk_refs import decode_chunk_ref
    root = make(tmp_path)
    originals = {p: sha(p.read_bytes()) for p in root.rglob("*") if p.is_file()}
    with ready(root) as client:
        for source, n in (("first", 3), ("final", 1)):
            path = f"/api/{source}/item/{n}"
            info = client.get(path).json()
            assert info["current"][0]["text"] == PARTS[0][0]
            assert info["current"][2]["origin"] == "qwen_new"
            assert info["before"][0]["end"] == 3500
            assert info["primary"] == ("clean" if source=="first" else "mix")
            assert info["tracks"][2]["key"] == "clip1"
            audio = client.get(path+"/audio/clean")
            assert audio.headers["content-type"] == "audio/wav"
            signal, rate = sf.read(BytesIO(audio.content))
            assert len(signal) == 16500*16 and rate == 16000
            stem, _ = sf.read(BytesIO(client.get(path+"/audio/clip1").content))
            assert np.array_equal(stem[:56000], signal[:56000])
            assert not stem[56000:].any()
            assert client.get(path+"/audio/nonexistent").status_code == 404
            preview = client.get(path+"/recast").json()
            turns = preview["current"]["turns"]
            assert len(turns) == 17
            assert preview["before"]["turns"][1]["action"] == "WAIT"
            assert turns[1]["action"] == "DIRECT"
            assert turns[8]["events"] == ["switch_deferred"]
            assert turns[8]["raw"] == "<|WAIT|>"
            assert turns[9]["since"] == 8000 and "<|SPK_CHANGE|>" in turns[9]["raw"]
            assert turns[-1]["end"] == 16260 and turns[-1]["input"] == 500
            assert preview["current"]["meta"]["terminal_period_removed"]
            row = orjson.loads((root/"final/timestamped.jsonl").read_bytes().splitlines()[0])
            args = SimpleNamespace(number_format="normalized", tail_policy="short-open", continuation_gap_ms=300)
            expected, _, _ = recast_1s.recast_record(row, root, args, sidecar={})
            for turn, ref in zip(turns, expected["audios"], strict=True):
                assert turn["raw"] == expected["messages"][2*turn["id"]]["content"]
                assert turn["end"] == pytest.approx(1000*decode_chunk_ref(ref)["end"])
        kept = client.get("/api/first/item/9").json()
        assert kept["status"] == "original"
        assert kept["before"] == kept["current"]
        assert client.get("/api/first/item/1").status_code == 404
        assert client.get("/api/final/item/2").json()["grade"] == "A"
        assert client.get("/api/final/item/2").json()["before"] == []
        assert client.get("/api/final/item/2/recast").json()["current"]["terminal"] == "<|WAIT|>"
    assert all(sha(p.read_bytes()) == digest for p, digest in originals.items())


def test_search_pagination_and_origin_ids(tmp_path):
    with ready(make(tmp_path, 8)) as client:
        def ids(src="first", **params):
            return [x["id"] for x in client.get(f"/api/{src}/list",params=params).json()["rows"]]
        assert ids() == [3,9]
        assert ids(q="B:1") == ids(q="o:614") == ids(q="#3") == [3]
        assert ids(flags="multi,speaker",lang="zh>en>zh") == [3]
        assert ids(flags="overlap",status="original") == ids(grade="C") == [9]
        assert ids(q="C-0000") == [9]
        assert ids("final", q="mix_000210") == [1]
        assert ids("final", cursor=6, limit=2, reverse=True) == [4,5]
        assert ids("final", cursor=6, limit=2) == [7,8]
        assert ids("final", shuffle=True)
        one = client.get("/api/first/list?q=B:1&shuffle=true").json()
        assert not one["earlier"] and not one["later"]
        assert ids("final", shuffle=True, seed=101) == ids("final", shuffle=True, seed=101)
        assert not ids(q="' OR 1=1")
        assert client.get("/api/first/list?flags=INVALID").status_code == 400


def test_marks_persist_and_export_with_turn_context(tmp_path):
    root = make(tmp_path)
    url = "/api/first/item/3/mark"
    value = dict(target="turn:9", track="mix", label="late", note="检查换语种")
    with ready(root) as client:
        assert client.put(url, json=value).status_code == 403
        for bad in (dict(target="turn:300"), dict(track="abc"), dict(label="bad")):
            assert client.put(url, headers=HEADERS, json={**value, **bad}).status_code == 400
        assert client.put(url, headers=HEADERS, json=value).status_code == 200
        assert client.put(url, headers=HEADERS, json={**value, "note":"重新核对"}).status_code == 200
    with ready(root) as client:
        entries = client.get("/api/first/reviews").json()["rows"]
        assert len(entries) == 1 and entries[0]["context"]["raw"] == "<|WAIT|>"
        assert entries[0]["note"] == "重新核对"
        assert entries[0]["listened_path"].endswith("mix_000210780.wav")
        assert orjson.loads(client.get("/api/first/export").content) == entries[0]
        assert client.get("/api/first/list?flags=problem").json()["rows"][0]["id"] == 3
        assert client.get("/api/final/reviews").json()["rows"] == []
        assert client.put(url, headers=HEADERS, json={**value,"label":""}).json() == []
        assert client.get("/api/first/export").content == b""


def test_unauthorized_and_cross_site_requests(tmp_path):
    with ready(make(tmp_path),key="secret") as client:
        assert client.get("/api/config").status_code == 403
        assert client.get("/api/config",headers={"X-Studio-Key":"secret"}).status_code == 200
        assert client.get("/api/first/item/3/audio/clean",
                          headers={"X-Studio-Key":"secret","Sec-Fetch-Site":"cross-site"}).status_code == 403
        for url in ("/", "/static/app.js", "/static/style.css"):
            assert client.get(url).status_code == 200


def test_standalone_bom_empty_lines_sparse_times_and_missing_wav(tmp_path,monkeypatch):
    monkeypatch.setattr(indexer, "CHUNK", 300)
    path = tmp_path/"external.jsonl"
    src = sample_row("missing.wav")
    src["timestamps"][0] = dict(start_ms=240,end_ms=1760)
    src["timestamps"][1]["spans"] = []
    last=sample_row("audio.wav",PARTS[:1])
    sf.write(tmp_path/"audio.wav",np.zeros(32000),16000)
    path.write_bytes(b"\xef\xbb\xbf"+dump(src)+b"\n{broken}\n"+dump(last).rstrip(b"\n"))
    with ready(tmp_path,path) as client:
        state = client.get("/api/file/overview").json()
        assert state["counts"]["invalid"] == 2
        assert [e["line"] for e in state["errors"]] == [2,3]
        assert len(client.get("/api/file/export?errors=true").content.splitlines()) == 2
        item = client.get("/api/file/item/1").json()
        assert item["current"][0]["text"] == PARTS[0][0]
        assert item["current"][0]["lang"] == "zh"
        assert item["tracks"][0]["error"]
        assert item["grade"] == "?" and item["before"] == []
        assert client.get("/api/file/item/1/recast").json()["current"]["error"]
        assert client.get("/api/file/item/4/audio/source").content.startswith(b"RIFF")
        assert client.get("/api/file/item/4/recast").json()["before"] is None


def test_partial_preserves_resolved_units_and_attribution(tmp_path):
    root = make(tmp_path)
    f = root/"first/align/B-0000.jsonl"
    ev = orjson.loads(f.read_bytes())
    job = orjson.loads((root/"elsewhere/phrases/B.jsonl").read_bytes())
    ev["switch_check"]["outcome"] = "partial"
    ev["resolved_units"] = job["units"]
    ev["runs"] = [dict(first_unit=1,unit_count=1,origin="original_span",backend="original_span"),
                  dict(first_unit=2,unit_count=len(PARTS)-1,origin="qwen_new",backend="qwen")]
    ev["words"][0][0]["start_ms"] = 12.5
    f.write_bytes(dump(ev))
    with ready(root) as client:
        info = client.get("/api/first/item/3").json()
        assert info["current"][0]["start"] == 12.5
        assert info["current"][0]["origin"] == "original_span"
        assert info["current"][1]["origin"] == "qwen_new"
        assert info["status"] == "partial"
    ev["resolved_units"][0]["speaker"] = "spk9"
    f.write_bytes(dump(ev))
    with ready(root) as client:
        assert client.get("/api/first/item/3").status_code == 422


def test_reject_shard_corruption(tmp_path):
    root = make(tmp_path)
    path = root/"elsewhere/phrases/B.jsonl"
    path.write_bytes(path.read_bytes().replace(b"spk1",b"spk2"))
    catalog = Catalog(discover(root)[0]["first"],root/"cache",1)
    catalog.build()
    assert not catalog.done and "不匹配" in catalog.error


def test_sparse_provenance_and_resume_across_blocks(tmp_path,monkeypatch):
    monkeypatch.setattr(indexer,"CHUNK",300)
    root = make(tmp_path,4)
    path = root/"final/provenance.jsonl"
    source = root/"final/timestamped.jsonl"
    data = source.read_bytes().splitlines()
    path.write_bytes(path.read_bytes()+dump(dict(pending_line=2))+
                     dump(dict(timestamped_line=5,grade="C",grade_line=2,outcome="partial",
                               clean_audio=orjson.loads(data[4])["audios"][0])))
    src = discover(root)[0]["final"]
    cat = Catalog(src,root/"cache",2)
    cat.build()
    assert cat.done and cat.counts["grade:A"] == 4
    with closing(connect(cat.file)) as db, db:
        db.execute("DELETE FROM state")
        db.execute("DELETE FROM checkpoints WHERE part='line-5'")
        db.execute("DELETE FROM clips WHERE part='line-5'")
    restarted = Catalog(src,root/"cache",1)
    assert not restarted.done and restarted.counts["rows"] == 5
    restarted.build()
    assert restarted.done and restarted.counts["rows"] == 6
    with ready(root) as client:
        record = client.get("/api/final/item/5").json()
        assert record["grade"] == "C" and record["status"] == "partial"
    path.write_bytes(path.read_bytes().replace(b'"timestamped_line":5',b'"timestamped_line":6'))
    mismatch = Catalog(discover(root)[0]["final"],root/"cache",1)
    mismatch.build()
    assert not mismatch.done and "不匹配" in mismatch.error


def test_tts_and_span_boundaries(tmp_path):
    sf.write(tmp_path/"term.wav",np.zeros(3*16000),16000)
    stamps = [dict(start_ms=100,end_ms=920,text="介绍 Ascend"),dict(start_ms=1100,end_ms=2100,text=" P2。")]
    row = dict(term="Ascend P2",text="介绍 Ascend P2。",audio="term.wav",timestamps=stamps)
    assert timed(row)[0]["speaker"] == "spk1"
    assert recast(row,tmp_path)["stats"]["term_joins"] == 1
    old=sample_row("term.wav", [("先听后说。",0,2300,"zh","spk1")])
    old["timestamps"][0]["spans"] = [
        dict(start_ms=a,end_ms=b,language="zh",speaker="spk1",text_plain=t)
        for a,b,t in [(160,890,"先听"),(1320,2110,"后说。")]]
    assert [x["end"] for x in timed(old)] == [890,2110]
    assert recast(old,tmp_path)["turns"][0]["text"] == "先听"


def test_rapid_switch_and_long_wait_audition_ranges(tmp_path):
    with ready(make(tmp_path, 4)) as client:
        assert client.get("/api/final/list?lang=ko>zh>ko&flags=brief").json()["rows"][0]["id"] == 3
        turns = client.get("/api/final/item/6/recast").json()["current"]["turns"]
        assert [t["action"] for t in turns[:9]] == ["WAIT"] * 8 + ["DIRECT"]
        assert (turns[8]["since"], turns[8]["start"], turns[8]["end"]) == (0, 8000, 9000)
        assert client.get("/api/final/list?flags=overlap").json()["rows"][0]["id"] == 5


def test_broken_old_annotation_keeps_successful_new_timing(tmp_path):
    root = make(tmp_path)
    old = root/"prepared/B.jsonl"
    job_path = root/"elsewhere/phrases/B.jsonl"
    ev_path = root/"first/align/B-0000.jsonl"
    original = orjson.loads(old.read_bytes())
    del original["timestamps"][0]["spans"][0]["end_ms"]
    old.write_bytes(dump(original))
    job_path.write_bytes(dump(dict(orjson.loads(job_path.read_bytes()), source_sha256=sha(old.read_bytes()))))
    ev_path.write_bytes(dump(dict(orjson.loads(ev_path.read_bytes()), source_sha256=sha(job_path.read_bytes()))))
    with ready(root) as client:
        info = client.get("/api/first/item/3").json()
        assert not info["before"] and info["warning"]
        assert info["current"][0]["text"] == PARTS[0][0]
        assert client.get("/api/first/item/3/recast").json()["current"]["turns"][8]["action"] == "WAIT"


def test_pending_only_shows_original_and_export_across_threads(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from data_studio.server import json_lines

    root = make(tmp_path)
    ev_path = root/"first/align/B-0000.jsonl"
    ev = orjson.loads(ev_path.read_bytes())
    ev.update(issues=["invalid_output"], switch_check={"outcome": "pending"})
    ev_path.write_bytes(dump(ev))
    with ready(root) as client:
        info = client.get("/api/first/item/3").json()
        assert info["status"] == "pending" and info["issues"] == ["invalid_output"]
        assert not info["before"] and info["current"][0]["end"] == 3500
        assert "仅显示原标注" in info["warning"]
        file = client.app.state.catalogs["first"].file
        with closing(connect(file)) as db, db:
            db.executemany("INSERT INTO errors VALUES ('part', ?, 'bad')", [(i,) for i in range(250)])
        stream = json_lines(file, True)
        first = next(stream)
        with ThreadPoolExecutor(1) as pool:
            tail = pool.submit(b"".join, stream).result()
        assert [orjson.loads(line)["line"] for line in (first+tail).splitlines()] == list(range(250))


def test_truncated_map_does_not_turn_bc_into_a(tmp_path):
    root = make(tmp_path)
    summary = root/"final/summary.json"
    info = orjson.loads(summary.read_bytes())
    info["files"] = {"provenance.jsonl": [(root/"final/provenance.jsonl").stat().st_size + 100, 0]}
    summary.write_bytes(dump(info))
    sources, warnings = discover(root)
    assert warnings and sources["final"].provenance is None
    with ready(root) as client:
        row = client.get("/api/final/item/1").json()
        assert row["grade"] == "?" and not row["before"] and row["current"]
