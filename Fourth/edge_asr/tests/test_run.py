"""Exercise the CLI with real files, worker processes and a local ASR test double."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import orjson
import pytest
import soundfile as sf

FOURTH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FOURTH))
from data_studio.edge_store import EdgeStore
from data_studio.indexer import Catalog
from data_studio.sources import discover
from data_studio.tests.sample import dump, sample_row
from edge_asr import run, plan
from edge_asr.windows import evaluate
from zero_asr.checkpoint import result_file


def fixture(root):
    final, model = root / "final", root / "model"
    final.mkdir()
    model.mkdir()
    (model/"config.json").write_bytes(b"{}")
    parts = [("我们今天讨论，", 3100, 6100, "zh", "spk1"),
             ("我就这么做。", 9000, 12000, "zh", "spk1")]
    clean, mix = root/"dry.wav", root/"mix.wav"
    x = np.repeat([.1, .2], 16000*8)
    sf.write(clean, x, 16000)
    sf.write(mix, x+.2, 16000)
    name = final / "timestamped.jsonl"
    name.write_bytes(b"".join(dump(sample_row(mix, parts)) for _ in range(10)))
    # Sparse, with intervening A rows and a pending row absent in the final JSONL.
    with (final/"provenance.jsonl").open("wb") as f:
        for i in (2, 8, 10):
            f.write(dump(dict(pending_line=i)))
            f.write(dump(dict(timestamped_line=i, clean_audio=str(clean), background_audio=str(mix),
                              original_line=100+i, grade="B", grade_line=i)))
    return ["--root", str(root), "--asr-model", str(model), "--state-dir", str(root/"cache"),
            "--audio-root", str(root),
            "--output-dir", str(root/"check"), "--block-rows", "1", "--gpus", "0,2", "--workers", "4"]


def test_offsets_and_sparse_mapping(tmp_path):
    a = run.parse(fixture(tmp_path) + ["--block-rows", "3"])
    src = discover(tmp_path, audio_root=tmp_path)[0]["final"]
    with plan.workspace(a, src) as sig:
        parts = plan.prepare(a, src, sig)["parts"]
    assert [p["count"] for p in parts] == [3, 3, 3, 1]
    assert parts[0]["aux"] is not None and parts[1]["aux"] is None
    actual = [n for p in parts for n, _, ent in plan.jobs(src, p) if ent]
    assert actual == [2, 8, 10]
    catalog = Catalog(src, a.state_dir, workers=1)
    catalog.build()
    assert catalog.done and not catalog.error
    a.output_dir = tmp_path/"new"
    with plan.workspace(a, src) as sig:
        assert plan.prepare(a, src, sig)["parts"] == parts
    with pytest.raises(ValueError, match="不匹配"):
        n, raw, entry = list(plan.jobs(src, parts[0]))[1]
        run.decode((n, raw, dict(entry, background_audio="other.wav")), src, a)
    r, = evaluate(None, [run.decode((17, b"{}", None), src, a)])
    assert [e["category"] for e in r["edges"]] == ["error", "error"]


def test_bad_source_and_resume(tmp_path):
    argv = fixture(tmp_path)
    run.run(run.parse(argv+["--prepare-only"]))
    with pytest.raises(ValueError, match="未完成分片"):
        run.run(run.parse(argv+["--report-only"]))
    with pytest.raises(ValueError, match="配置发生变化"):
        run.run(run.parse(argv+["--prepare-only", "--pad-ms", "10"]))
    with pytest.raises(ValueError, match="不能包含"):
        run.run(run.parse(argv+["--output-dir", str(tmp_path), "--prepare-only"]))
    (tmp_path/"final/timestamped.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="输入"):
        run.run(run.parse(argv+["--prepare-only"]))


def test_pilot_full_and_site(tmp_path):
    argv = fixture(tmp_path)
    (tmp_path/"torch.py").write_text("""
from types import SimpleNamespace
bfloat16 = 1
cuda = SimpleNamespace(is_available=lambda: True, set_device=lambda idx: None,
    is_bf16_supported=lambda: True, max_memory_allocated=lambda: 123)
""", encoding="utf-8")
    (tmp_path/"qwen_asr.py").write_text("""
from types import SimpleNamespace
import os
class Qwen3ASRModel:
    @classmethod
    def from_pretrained(cls, model, **kwargs):
        assert os.environ["CUDA_VISIBLE_DEVICES"] in ("0","2")
        assert kwargs["local_files_only"] and kwargs["max_inference_batch_size"] == 512
        return cls()
    def transcribe(self, *, audio, language):
        assert language is None
        assert all(sr == 16000 and len(x)==51200 for x,sr in audio)
        words = {1:"们今天讨论",2:"我就这",3:"我们今天讨论",4:"我就这么做"}
        return [SimpleNamespace(language="Chinese",text=words[round(float(x[0])*10)]) for x,_ in audio]
""", encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(tmp_path)+os.pathsep+os.environ.get("PYTHONPATH",""),
               PYTHONIOENCODING="utf-8")

    def invoke(*extra):
        p = subprocess.run([sys.executable, "-B", str(FOURTH/"edge_asr/run.py"), *argv, *extra],
                           env=env, cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=90)
        assert p.returncode == 0, p.stdout + p.stderr
        return p.stdout

    original = {p: p.read_bytes() for p in [tmp_path/"dry.wav", tmp_path/"mix.wav",
                                             *(tmp_path/"final").iterdir()]}
    pilot = invoke("--pilot")
    assert "[GPU 0]" in pilot and "[GPU 2]" in pilot
    root = tmp_path/"check"
    assert orjson.loads((root/"pilot/summary.json").read_bytes())["rows"] == 8
    assert not (root/"full").exists()
    first = {p:p.stat().st_mtime_ns for p in (root/"blocks").glob("*.jsonl")}
    assert "已有 8 条" in invoke()
    assert len(first) == 8 and all(p.stat().st_mtime_ns == t for p, t in first.items())
    assert all(p.read_bytes() == data for p, data in original.items())
    s = run.run(run.parse(argv+["--report-only"]))
    assert s["rows"] == 10 and s["clips"] == 20 and s["both_suspect"] == 3
    assert s["tracks"] == {"source":7, "clean":3}
    assert s["counts"] == dict(edge_all=10, edge_head=3, edge_tail=3, edge_ok=7, edge_error=0,
                               edge_review=0, edge_leading=10, edge_trailing=10)
    assert [orjson.loads(line)["line"] for line in
            (root/"full/suspects.jsonl").read_bytes().splitlines()] == [2, 8, 10]
    sources = discover(tmp_path, audio_root=tmp_path)[0]
    db = root/"full/edges.sqlite3"
    store = EdgeStore(db, sources["final"])
    assert store.status["counts"] == s["counts"]
    with pytest.raises(ValueError, match="audio-root"):
        EdgeStore(db, discover(tmp_path, audio_root=tmp_path/"elsewhere")[0]["final"])
    head, tail = store.points(2, str(tmp_path/"mix.wav"))
    assert (head["missing"], tail["missing"]) == ("我", "么做")
    assert head["gap_ms"] == 3100 and tail["gap_ms"] == 4000
    assert (head["start_ms"], head["end_ms"], tail["start_ms"], tail["end_ms"]) == (2900,6100,9000,12200)
    from data_studio.server import create_app
    from fastapi.testclient import TestClient
    app = create_app(sources, "final", tmp_path/"cache", 1, edges=db)
    app.state.catalogs["final"].build()
    with TestClient(app, base_url="http://127.0.0.1") as client:
        view = client.get("/api/final/list", params={"edge":"edge_head"}).json()
        assert [item["id"] for item in view["rows"]] == [2, 8, 10]
        assert client.get("/api/final/item/2").json()["edges"] == [head, tail]
        view = client.get("/api/final/list", params={"edge":"edge_trailing"}).json()
        assert len(view["rows"]) == 10
    before = db.read_bytes()
    result_file(root, {"id":2}).write_bytes(b"")
    with pytest.raises(ValueError, match="行数异常"):
        run.run(run.parse(argv+["--report-only"]))
    assert db.read_bytes() == before
