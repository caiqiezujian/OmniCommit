"""Exercise both ASR pipelines against the same Studio manifest, without GPUs."""
from collections import Counter
from pathlib import Path
import sys
from time import monotonic, sleep

from fastapi.testclient import TestClient
import numpy as np
import orjson
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_studio import audit, run
from data_studio.server import create_app
from data_studio.sources import discover, timed
from data_studio.tests.sample import dump, sample_row
from edge_asr import run as edges, windows
from zero_asr import checkpoint, infer, run as zero


class Answers:
    def __init__(self, *answers):
        self.answers = iter(answers)

    def transcribe(self, clips):
        return [next(self.answers) for _ in clips]


def setup_files(root):
    # A nonzero switch before the two tested switches ensures we never
    # confuse "the first zero" with "the first language change".
    final, audit_dir = root / "final", root / "timestamp_audit"
    final.mkdir(parents=True)
    audit_dir.mkdir()
    parts = [("오늘 만나요.", 600, 1650, "ko", "spk1"),
             ("我们今天去北京开会。", 2000, 4000, "zh", "spk2"),
             ("I think that's right.", 4000, 6000, "en", "spk3"),
             ("然后就可以下班了。", 6000, 8000, "zh", "spk4")]
    dry, mix = root / "dry.wav", root / "mix.wav"
    x = np.random.default_rng(8).normal(0, .04, 8300*16)
    sf.write(dry, x, 16000)
    sf.write(mix, x+.01, 16000)
    src, events = final / "timestamped.jsonl", audit_dir / "zero_switches.jsonl"
    row = sample_row(mix, parts)
    src.write_bytes(dump(row)*3)
    entries = [dict(timestamped_line=i, clean_audio=str(dry), background_audio=str(mix),
                    grade="B", grade_line=i, outcome="new") for i in range(1,4)]
    (final / "provenance.jsonl").write_bytes(b"".join(map(dump, entries)))
    blob, _ = audit.inspect(root, row, entries[0], timed(row), Counter())
    events.write_bytes(b"".join(dump(dict(ev, line=i, audio=str(mix))) for i in range(1,4)
                                 for ev in audit.unpack(blob) if "zero" in ev["keys"]))

    args = zero.parse(["--events", str(events), "--timestamps", str(src),
                       "--audio-root", str(root), "--prepare-only"])
    zero.run(args)
    jobs = [orjson.loads(line) for line in (args.output_dir/"jobs.jsonl").read_bytes().splitlines()]
    rows = [infer.load(job, root, 320) for job in jobs]
    zh, en, tail = ("Chinese", parts[1][0]), ("English", parts[2][0]), ("Chinese", parts[3][0])
    changed = [("Chinese", "我们今天去北京"), ("English", "开会 I think that's right."),
               ("English", "I think that's right. 然后"), ("Chinese", "就可以下班了。")]
    answers = Answers(*changed, zh, en, en, tail, zh, en, en, tail,
                      *changed[:2], zh, en, en, tail, *changed[2:])
    infer.evaluate(answers, rows)
    (args.output_dir / "blocks").mkdir()
    checkpoint.save(checkpoint.result_file(args.output_dir, dict(id=0)), b"".join(map(dump, rows)))
    zero.run(zero.parse(["--events", str(events), "--timestamps", str(src),
                         "--audio-root", str(root), "--report-only"]))

    args = edges.parse(["--root", str(root), "--audio-root", str(root),
                        "--output-dir", str(audit_dir/"edge_asr"), "--state-dir", str(root/"cache"),
                        "--prepare-only", "--block-rows", "1"])
    edges.run(args)
    (args.output_dir / "blocks").mkdir()
    sources = discover(root, audio_root=root)[0]
    answers = Answers(("Korean", parts[0][0]), ("Chinese", "然后就可以下班"),
                      ("Korean", parts[0][0]), tail, ("Korean", "늘 만나요."), tail)
    data = [windows.prepare(i, row, entry, root, 3000, 200) for i, entry in enumerate(entries, 1)]
    records = windows.evaluate(answers, data)
    for i in (0, 2):
        checkpoint.save(checkpoint.result_file(args.output_dir, dict(id=i)), dump(records[i]))
    return sources, audit_dir, dump(records[1])


def test_real_asr_artifacts_and_website(tmp_path):
    sources, folder, _ = setup_files(tmp_path)
    edge = folder / "edge_asr"
    originals = {p:p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    app = create_app(sources, "final", tmp_path/"cache", 1, live_edges=edge, zero_asr=folder/"zero_asr",
                     audit_dir=tmp_path/"audit")
    app.state.catalogs["final"].build()
    api = "/api/final/"
    with TestClient(app, base_url="http://127.0.0.1") as client:
        deadline = monotonic() + 10
        while True:
            overview = client.get(api+"overview").json()
            if overview["edges"]["rows"] == 2 or monotonic() > deadline:
                break
            sleep(.03)
        assert overview["zero"]["events"] == 6 and overview["zero"]["rows"] == 3
        assert overview["zero"]["points"]["zero_suspect"] == 2
        assert overview["zero"]["counts"]["zero_suspect"] == 1
        assert overview["edges"]["rows"] == 2 and overview["edges"]["total"] == 3
        assert not overview["edges"]["done"]

        def ids(**filters):
            r = client.get(api+"list", params=filters)
            assert r.status_code == 200, r.text
            return [x["id"] for x in r.json()["rows"]]
        assert ids(zero="zero_suspect") == [1]
        assert ids(zero="zero_ok") == [2,3]
        assert ids(zero="zero_ok", edge="edge_all") == [3]
        assert ids(zero="zero_early", audit="zero", edge="edge_tail") == [1]
        assert ids(zero="zero_late", edge="edge_head") == []
        assert client.get(api+"list?zero=bad").status_code == 400
        info = client.get(api+"item/1").json()
        assert [e["index"] for e in info["zero"]] == [2, 3]
        assert [e["category"] for e in info["zero"]] == ["suspect_early", "suspect_late"]
        assert "320" in info["zero"][0]["probe_asr"]
        assert info["edges"][1]["category"] == "suspect"
        assert client.get(api+"item/2").json()["edges"] == []
        assert client.get(api+"item/1/recast").json()["current"]["turns"]
        url = api+"item/1/mark"
        def mark(target):
            return client.put(url, headers={"X-Studio":"1"},
                              json=dict(target=target, label="early", track="clean"))
        assert mark("zero:1").status_code == 400
        assert mark("zero:2").json()[0]["context"]["cut_ms"] == 4000
        assert {x["target"] for x in mark("edge:tail").json()} == {"zero:2","edge:tail"}
        assert len(mark("zero:3").json()) == 3
    assert originals == {p:p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_cli_combined_shortcut(tmp_path, monkeypatch):
    _, folder, _ = setup_files(tmp_path)
    seen = []
    def launch(app, **kwargs):
        with TestClient(app, base_url="http://127.0.0.1") as client:
            cfg = client.get("/api/config").json()
            assert cfg["default"] == "final"
            s = cfg["sources"][0]
            assert s["edges"]["live"] and s["zero"]["events"] == 6
            seen.append(True)
    monkeypatch.setattr("uvicorn.run", launch)
    run.main(["--live-asr", str(folder), "--root", str(tmp_path), "--workers", "1",
              "--state-dir", str(tmp_path/"cache"), "--audio-root", str(tmp_path)])
    assert seen
    with pytest.raises(SystemExit):
        run.main(["--live-asr", "--edges", "invalid.sqlite3"])
