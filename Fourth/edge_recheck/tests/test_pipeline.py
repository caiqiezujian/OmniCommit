"""Synthetic full first-pass export through CLI, mocked GPU workers and a CPU-only rescore."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import orjson
import pytest
import soundfile as sf

FOURTH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FOURTH))
from data_studio.sources import discover
from data_studio.tests.sample import dump, sample_row
from edge_asr import plan, report
from edge_asr import run as initial
from edge_asr.compare import compare
from edge_recheck import run, screen
from edge_recheck.report import classify
from zero_asr.checkpoint import result_file


def edge(side, ref, text, duration=7500):
    return dict(
        side=side,
        ref=ref,
        text=text,
        anchor_ms=100 if side == "head" else duration - 100,
        gap_ms=100,
        lang="zh",
        language="Chinese",
        track="source",
        start_ms=100,
        end_ms=duration - 100,
        **compare(side, ref, text, "zh", "Chinese", 2800),
    )


def make(root):
    (root / "final").mkdir()
    (root / "model").mkdir()
    (root / "model/config.json").write_text("{}", encoding="utf-8")
    utterance = "我们今天讨论"
    ok = edge("head", utterance, utterance)
    suspect = edge("head", utterance, "们今天讨论")
    clean = edge("tail", "我就这么做", "我就这么做")
    missing = edge("tail", "我就这么做", "我就这")
    digits = edge("tail", "一共花了350元", "一共花了三百五十元")
    assert digits["category"] == "uncertain" and missing["category"] == "suspect"
    samples = [
        (ok, clean),
        (ok, digits),
        (suspect, missing),
        (ok, edge("tail", "我就这么做", "我就这", 5000)),
        (ok, missing),
        (ok, missing),
        (ok, missing),
        (ok, edge("tail", "我们明天一起去北京开会吧", "我们明天一起去北京")),
        (ok, missing),
        (ok, missing),
    ]
    checks = []
    with (root / "final/timestamped.jsonl").open("wb") as stream:
        for n, (head, tail) in enumerate(samples, 1):
            audio = root / f"{n}.wav"
            checks.append({"line": n, "audio": str(audio), "edges": [head, tail], "clips": 2})
            end = 2700 if n == 9 else 4200
            parts = [(utterance, 100, end, "zh", "spk1"), (tail["ref"], end, tail["anchor_ms"], "zh", "spk1")]
            if n == 8:
                parts = [
                    ("我们明天一起", 100, 3200, "zh", "spk1"),
                    ("去北京开会", 3200, 7000, "zh", "spk1"),
                    ("吧", 7000, 7400, "zh", "spk1"),
                ]
            stream.write(dump(sample_row(audio, parts)))
            # Unavailable WAVs for skipped rows must never reach the model.
            if 5 <= n <= 9:
                sf.write(audio, np.full(120000, 0.01 if n == 5 else n / 10), 16000)
    dry = root / "dry.wav"
    sf.write(dry, np.full(120000, 0.5), 16000)
    (root / "final/provenance.jsonl").write_bytes(
        dump(
            {
                "timestamped_line": 5,
                "grade": "B",
                "clean_audio": str(dry),
                "background_audio": str(root / "5.wav"),
            }
        )
    )
    a = initial.parse(
        [
            "--root",
            str(root),
            "--output-dir",
            str(root / "edge"),
            "--state-dir",
            str(root / "cache"),
            "--block-rows",
            "3",
        ]
    )
    src = discover(root)[0]["final"]
    with plan.workspace(a, src) as sig:
        dataset = plan.prepare(a, src, sig)
        (root / "edge/blocks").mkdir()
        for p in dataset["parts"]:
            start = p["first"] - 1
            result_file(root / "edge", p).write_bytes(b"".join(map(dump, checks[start : start + p["count"]])))
        report.publish(a, src, dataset, dataset["parts"])
    return [
        "--edges-dir",
        str(root / "edge"),
        "--output-dir",
        str(root / "new"),
        "--workers",
        "2",
        "--gpus",
        "0,2",
        "--block-rows",
        "2",
        "--asr-model",
        str(root / "model"),
    ]


def test_full(tmp_path):
    args = make(tmp_path)
    original = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    (tmp_path / "torch.py").write_text(
        """
from types import SimpleNamespace
bfloat16 = 0
cuda = SimpleNamespace(is_available=lambda: True,set_device=lambda x:None,
    is_bf16_supported=lambda:True,max_memory_allocated=lambda:0)
""",
        encoding="utf-8",
    )
    (tmp_path / "qwen_asr.py").write_text(
        """
import os
from types import SimpleNamespace
class Qwen3ASRModel:
    @classmethod
    def from_pretrained(cls,model,**kwargs):
        assert os.environ["CUDA_VISIBLE_DEVICES"] in ("0","2")
        assert kwargs["max_inference_batch_size"]==1024 and kwargs["local_files_only"]
        return cls()
    def transcribe(self, *, audio, language):
        assert language is None and all(sr==16000 and len(x)==120000 for x,sr in audio)
        endings = {5:"我们今天讨论我就这", 6:"我们今天讨论我就这么做",
                   7:"这是一句没有关系的话", 8:"我们明天一起去北京", 9:"我们今天讨论我就这"}
        return [SimpleNamespace(language="Chinese",text=endings[round(float(x[0])*10)]) for x,_ in audio]
""",
        encoding="utf-8",
    )
    env = dict(
        os.environ,
        PYTHONPATH=str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        PYTHONIOENCODING="utf-8",
    )

    def invoke(*options):
        p = subprocess.run(
            [sys.executable, "-B", str(FOURTH / "edge_recheck/run.py"), *args, *options],
            cwd=tmp_path,
            env=env,
            check=False,
            capture_output=True,
            encoding="utf-8",
            timeout=90,
        )
        assert not p.returncode, p.stdout + p.stderr
        return p.stdout

    root = tmp_path / "new"

    def lines(name):
        return [orjson.loads(s) for s in (root / name).read_bytes().splitlines()]

    invoke("prepare")
    assert [x["line"] for x in lines("jobs.jsonl")] == [5, 6, 7, 8, 9, 10]
    assert not (root / "model.json").exists()
    with pytest.raises(ValueError, match="未完成"):
        run.run(run.parse(args + ["report"]))
    output = invoke("infer")
    assert "[GPU 0]" in output and "[GPU 2]" in output
    old = {p: p.stat().st_mtime_ns for p in (root / "blocks").glob("*.jsonl")}
    assert len(old) == 3 and "已有 6 条" in invoke()
    assert all(p.stat().st_mtime_ns == n for p, n in old.items())
    rows = {k: lines(f"report/{k}.jsonl") for k in ("drop", "trim_tail", "keep", "review")}
    assert {k: [r["line"] for r in v] for k, v in rows.items()} == {
        "drop": [3, 4, 8, 9],
        "trim_tail": [5],
        "keep": [2, 6],
        "review": [7, 10],
    }
    (row,) = rows["trim_tail"]
    assert row["second"]["track"] == "clean"
    assert row["trim"] == {
        "remove_block": 2,
        "keep_blocks": 1,
        "remove_text": "我就这么做",
        "keep_audio_ms": [0, 4200],
    }
    s = orjson.loads((root / "report/summary.json").read_bytes())
    assert s["untouched"] == 1 and s["failures"] == 1 and s["candidates"] == 9
    assert s["screen"]["head_suspect"] == s["screen"]["head_suspect_candidates"] == 1
    assert all(p.read_bytes() == data for p, data in original.items())
    (tmp_path / "model/config.json").unlink()
    s = run.run(run.parse(args + ["report", "--workers", "1", "--min-keep-ms", "2000"]))
    assert s["counts"]["trim_tail"] == 2
    with pytest.raises(ValueError, match="源数据"):
        run.run(run.parse(args + ["--context-ms", "7000"]))
    bad = next(iter(old))
    bad.write_bytes(bad.read_bytes().replace(b'"audio":', b'"audio":"wrong","bad":', 1))
    with pytest.raises(ValueError, match="不匹配"):
        run.run(run.parse(args + ["report", "--workers", "1"]))


def test_numeric_head_and_partial():
    head = dict(
        edge("head", "2026年我们开会", "二零二六年我们开会"), category="uncertain", reason="差异涉及数字"
    )
    tail = edge("tail", "我就这么做", "我就这么做")
    row = {"edges": [head, tail], "line": 3, "audio": "file"}
    assert screen.screen(row, 5000)["action"] == "keep"
    head.update(text="二零二五年我们开会")
    assert screen.screen(row, 5000)["reason"] == "head_number"
    partial = dict(head, side="tail", ref="五月份花了350元", text="花了三百五十元", partial_ref=True)
    assert screen.itn_check(partial)["matched"]
    partial.update(text="花了三百五十")
    assert not screen.itn_check(partial)["matched"]


@pytest.mark.parametrize("flag", ["overlap", "partial_ref", "mixed_last"])
def test_no_unsafe_trim(flag):
    job = {"itn": {}, "tail": edge("tail", "我就这么做", "我就这")}
    answer = {
        "blocks": ["我们今天讨论", "我就这么做"],
        "lang": "zh",
        "text": "我们今天讨论我就这",
        "language": "Chinese",
    }
    decision = classify(job, dict(answer, **{flag: True}), 3000)
    assert decision["reason"] == flag and decision["action"] == "review" and "trim" not in decision


def test_itn_before_short_drop():
    tail = edge("tail", "售价350元", "售价三百五十元", duration=4800)
    row = {"edges": [edge("head", "大家好", "大家好"), tail], "line": 1, "audio": "test"}
    assert screen.screen(row, 5000)["action"] == "keep"
    row["edges"][1] = edge("tail", "我就这么做", "我就这", duration=5000.01)
    assert screen.screen(row, 5000)["action"] == "rerun"


def test_trim_requires_verified_previous_block():
    job = {"itn": {}, "tail": edge("tail", "我就这么做", "我就这")}
    answer = {
        "blocks": ["我就这么做"],
        "lang": "zh",
        "text": "我就这",
        "language": "Chinese",
        "previous_end_ms": 6000,
        "first_start_ms": 500,
        "block_count": 4,
        "has_previous": False,
        "duration_ms": 10000,
        "last_start_ms": 6500,
    }
    assert classify(job, answer, 3000)["reason"] == "unstable_previous"
    assert classify(job, dict(answer, block_count=1, previous_end_ms=0), 3000)["action"] == "drop"


def test_only_early_decisions_never_load_model(tmp_path):
    args = make(tmp_path)
    (tmp_path / "model/config.json").unlink()
    s = run.run(run.parse(args + ["--workers", "1", "--short-ms", "7500"]))
    assert s["counts"] == {"keep": 1, "drop": 8, "trim_tail": 0, "review": 0}
    assert not s["model"] and s["rechecked"] == {}
    assert not (tmp_path / "new/model.json").exists()
