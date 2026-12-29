"""Run a real audit join and crop using fabricated recognitions, never real GPUs."""
from __future__ import annotations

from collections import Counter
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
from data_studio import audit
from data_studio.sources import timed
from data_studio.tests.sample import dump, sample_row
from zero_asr import checkpoint as ck, infer, run


def fixture(root, repeat=1):
    events = root / "zero_switches.jsonl"
    source = root / "timestamped.jsonl"
    data = [("我们今天去北京开会。", 0, 2000, "zh", "spk1"),
            ("I think that's right.", 2000, 4000, "en", "spk2"),
            ("然后就可以下班了。", 4000, 6000, "zh", "spk3")]
    row = sample_row("mixed.wav", data)
    sf.write(root / "dry.wav", np.repeat([.1,.2,.3], 32000), 16000)
    sf.write(root / "mixed.wav", np.zeros(96000), 16000)
    blob, _ = audit.inspect(root, row, {"clean_audio": "dry.wav"}, timed(row), Counter())
    source.write_bytes(dump(row)*repeat)
    positions = [dict(e, line=n+1, audio="mixed.wav", grade="C") for n in range(repeat)
                 for e in audit.unpack(blob) if "zero" in e["keys"]]
    events.write_bytes(b"".join(map(dump, positions)))
    (root / "summary.json").write_bytes(dump(dict(
        exports={"zero": events.name}, input=str(source), points={"zero": len(positions)})))
    return ["--events", str(events), "--asr-model", str(root / "model"),
            "--gpus", "0,2", "--workers", "4", "--batch-size", "32"]


class Fake:
    def transcribe(self, clips):
        if len(clips) == 4:
            assert [round(10*float(c[0])) for c in clips] == [1, 2, 2, 3]
            return [("Chinese", "我们今天去北京"), ("English", "开会 I think that's right."),
                    ("English", "I think that's right. 然后"), ("Chinese", "就可以下班了。")]
        assert len(clips) == 8
        return [("Chinese", "我们今天去北京"), ("English", "开会 I think that's right."),
                ("Chinese", "我们今天去北京开会。"), ("English", "I think that's right."),
                ("English", "I think that's right."), ("Chinese", "然后就可以下班了。"),
                ("English", "I think that's right. 然后"), ("Chinese", "就可以下班了。")]


def test_report_dedup_and_guards(tmp_path):
    argv = fixture(tmp_path)
    args = run.parse(argv + ["--prepare-only"])
    original = {p:p.read_bytes() for p in tmp_path.iterdir()}
    run.run(args)
    root = args.output_dir
    with pytest.raises(ValueError, match="未完成"):
        run.run(run.parse(argv + ["--report-only"]))
    with pytest.raises(ValueError, match="偏移配置"):
        run.run(run.parse(argv + ["--shift-ms", "0"]))
    jobs = [orjson.loads(b) for b in (root / "jobs.jsonl").read_bytes().splitlines()]
    rows = infer.evaluate(Fake(), [infer.load(j, tmp_path, 320) for j in jobs])
    assert [r["category"] for r in rows] == ["suspect_early", "suspect_late"]
    assert [r["supporting_offsets_ms"] for r in rows] == [[320], [-320]]
    part = root / "blocks/0000000.jsonl"
    part.write_bytes(b"".join(map(dump, rows)))
    s = run.run(run.parse(argv + ["--report-only"]))
    assert s["tracks"] == {"clean":2} and s["rows"] == 1
    assert s["suspect_rows"] == 1 and s["suspects"] == 2
    assert s["clips"] == 12 and s["probed"] == 2
    assert (root/"full/suspect_rows.jsonl").read_bytes() == args.timestamps.read_bytes()
    assert (root/"full/suspects.jsonl").read_bytes() == (root/"full/all.jsonl").read_bytes()
    assert (root/"full/errors.jsonl").read_bytes() == b""
    for p, raw in original.items():
        assert p.read_bytes() == raw
    part.write_bytes(dump(rows[1]))
    with pytest.raises(ValueError, match="不完整"):
        run.run(run.parse(argv + ["--report-only"]))
    part.write_bytes(b"".join(map(dump, reversed(rows))))
    with pytest.raises(ValueError, match="不一致"):
        run.run(run.parse(argv + ["--report-only"]))
    args.events.write_bytes(b"")
    with pytest.raises(ValueError, match="输入"):
        run.run(run.parse(argv + ["--prepare-only"]))


def test_errors_weak_evidence_and_disabled_shift(tmp_path):
    args = run.parse(fixture(tmp_path) + ["--prepare-only"])
    run.run(args)
    job = orjson.loads((args.output_dir/"jobs.jsonl").read_bytes().splitlines()[0])
    rows = [infer.load(j, tmp_path, 0) for j in
            [dict(job, error="too long"), dict(job, audio="missing.wav", clean_audio=None), job, job]]

    class FailOne:
        def transcribe(self, clips):
            assert len(clips) == 4
            return [ValueError("bad clip"), ("English","ok"),
                    ("Chinese","我们今天去北京"), ("English","I think that's right.")]

    results = infer.evaluate(FailOne(), rows)
    assert [r["category"] for r in results] == ["invalid_window", "audio_error", "asr_error", "review"]
    assert [r["clips"] for r in results] == [0, 0, 2, 2]
    orjson.dumps(results)


def test_empty_and_protected_outputs(tmp_path):
    source, events = tmp_path/"s.jsonl", tmp_path/"events.jsonl"
    args = ["--timestamps", str(source), "--events", str(events)]
    with pytest.raises(FileNotFoundError):
        run.run(run.parse(args))
    assert not (tmp_path / "zero_asr/inputs.json").exists()
    source.touch()
    events.touch()
    with pytest.raises(ValueError, match="保护"):
        run.run(run.parse(args+["--output-dir",str(tmp_path)]))
    s = run.run(run.parse(args))
    assert s["events"] == 0 and s["checked"] == 0 and s["suspects"] == 0


def test_existing_survey_quiet_clues_are_not_suspects(tmp_path):
    argv = fixture(tmp_path)
    args = run.parse(argv + ["--prepare-only"])
    one, two = map(orjson.loads, args.events.read_bytes().splitlines())
    one["keys"].append("zero_quiet")
    two["clip_gap_ms"] = 240
    args.events.write_bytes(dump(one) + dump(two))
    run.run(args)
    root = args.output_dir
    (root/"blocks").mkdir()
    jobs = [orjson.loads(b) for b in (root / "jobs.jsonl").read_bytes().splitlines()]
    class Exact:
        def transcribe(self, clips):
            return [(j[k]["lang"], j[k]["ref"]) for j in jobs for k in ("left", "right")]
    rows = infer.evaluate(Exact(), [infer.load(j, tmp_path, 320) for j in jobs])
    (root/"blocks/0000000.jsonl").write_bytes(b"".join(map(dump, rows)))
    s = run.run(run.parse(argv + ["--report-only"]))
    assert s["pause_clues"] == 2 and s["suspects"] == 0
    assert (root/"full/pause_clues.jsonl").read_bytes() == (root/"full/all.jsonl").read_bytes()


def test_probe_failure_does_not_erase_main_results(tmp_path):
    args = run.parse(fixture(tmp_path) + ["--prepare-only"])
    run.run(args)
    job = orjson.loads((args.output_dir/"jobs.jsonl").read_bytes().splitlines()[0])
    class BadShift:
        def transcribe(self, clips):
            if len(clips) == 2:
                return [("Chinese","我们今天去北京"), ("English","I think that's right.")]
            return [ValueError("bad shift"), ("English", "I think that's right."),
                    ("Chinese", "我们今天去北京开会。"), ("English", "I think that's right.")]
    row, = infer.evaluate(BadShift(), [infer.load(job, tmp_path, 320)])
    assert row["initial_category"] == "review" and row["category"] == "suspect_early"
    assert row["probe_errors"] == 1 and row["clips"] == 6
    assert row["probe_asr"]["-320"][0]["error"] == "bad shift"
    orjson.dumps(row)


def test_spawn_pilot_full_resume(tmp_path):
    # Stub only the external API in the CLI subprocess. Exercise real spawning,
    # short-window I/O, GPU assignment, batching, checkpoints and publication.
    argv = fixture(tmp_path, repeat=513)
    args = run.parse(argv)
    args.asr_model.mkdir()
    (args.asr_model / "config.json").write_bytes(b"{}")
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
        assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','2')
        assert kwargs['local_files_only'] and kwargs['max_inference_batch_size'] == 32
        return cls()
    def transcribe(self, *, audio, language):
        assert language is None and 0 < len(audio) <= 32
        table = {1: ('Chinese', '我们今天去北京开会'), 2: ('English', "I think that's right."),
                 3: ('Chinese', '然后就可以下班了。')}
        result = []
        for x, sr in audio:
            assert sr == 16000 and len(x) == 32000
            lang, text = table[round(float(x[0])*10)]
            result.append(SimpleNamespace(language=lang, text=text))
        return result
""", encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(tmp_path)+os.pathsep+os.environ.get("PYTHONPATH",""),
               PYTHONIOENCODING="utf-8")
    def invoke(*extra):
        return subprocess.run([sys.executable, "-B", str(FOURTH/"zero_asr/run.py"), *argv, *extra],
                              env=env, cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=90)
    pilot = invoke("--pilot")
    assert pilot.returncode == 0, pilot.stdout + pilot.stderr
    assert "[GPU 0]" in pilot.stdout and "[GPU 2]" in pilot.stdout
    root = args.output_dir
    assert orjson.loads((root/"pilot/summary.json").read_bytes())["events"] == 1024
    assert not (root/"full").exists()
    first = {p:p.stat().st_mtime_ns for p in (root/"blocks").glob("*.jsonl")}
    full = invoke()
    assert full.returncode == 0, full.stdout + full.stderr
    assert all(p.stat().st_mtime_ns == t for p,t in first.items()) and len(first) == 8
    s = orjson.loads((root/"full/summary.json").read_bytes())
    assert s["checked"] == 1026 and s["categories"]["consistent"] == 1026
    assert s["probed"] == 0 and s["clips"] == 2052 and s["tracks"] == {"clean":1026}
    assert (root/"full/suspect_rows.jsonl").read_bytes() == b""
    assert invoke("--max-new-tokens","123").returncode != 0
