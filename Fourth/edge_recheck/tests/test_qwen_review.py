"""Run the actual prepare -> spawned worker -> report pipeline with a local vLLM double."""

from __future__ import annotations

import sys
from pathlib import Path

import orjson
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_studio.tests.sample import dump, sample_row
from edge_recheck import qwen_review as cli
from edge_recheck.rejudge_policy import classify as prior_classify
from edge_recheck.tests.test_rejudge import ending, head


def fixture(root):
    src = root / "review_rejudge"
    (src / "timestamps").mkdir(parents=True)
    model = root / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    cases = [
        head("We paid $2,500", "We paid twenty-five hundred dollars", "en"),
        head("收到58元", "收到五八九元"),
        head("大家今天准时来开会", "今天准时来开会"),
        ending(),
        ending(),
        head("2019年开会", "一九年开会"),
        head("数据记录", "数据记录"),
    ]
    assert prior_classify(cases[0])["action"] == "review"
    with (
        (src / "review.jsonl").open("wb") as a,
        (src / "timestamps/review.jsonl").open("wb") as b,
    ):
        for i, case in enumerate(cases, 1):
            parts = [
                ("我们今天讨论", 100, 4200, "zh", "spk1"),
                ("我就这么做", 4300, 7400, "zh", "spk1"),
            ]
            if "head" in case:
                h = case["head"]
                parts = [(h["ref"], 0, 3200, h["lang"], "spk1")]
            if i == 5:
                parts[-1] = ("实际末块不一致", 4300, 7400, "zh", "spk1")
            n = i * 100
            row = sample_row(f"never-read-{n}.wav", parts)
            meta = {
                "source_line": n,
                "action": "review",
                "bucket": "review",
                "reason": "failed" if i == 7 else "numeric",
                "explanation": "上轮待复核",
            }
            case.update(
                rejudge={"previous_reason": case["reason"], "lang": parts[0][3]},
                line=n,
                audio=row["audios"][0],
                reason=meta["reason"],
                explanation=meta["explanation"],
            )
            a.write(dump(case))
            b.write(dump(dict(row, edge_triage=meta)))
    (src / "summary.json").write_bytes(
        dump(
            {
                "total": len(cases),
                "counts": {"keep": 0, "trim_tail": 0, "drop": 0, "review": len(cases)},
            }
        )
    )
    for action in ("keep", "trim_tail", "drop"):
        (src / "timestamps" / f"{action}.jsonl").touch()
    return src, model, root / "work"


FAKE = """
import json
from types import SimpleNamespace
from pathlib import Path
def SamplingParams(**kwargs): return kwargs
class LLM:
    def __init__(self,**opts):
        self.marker = Path(opts["model"]) / "calls.txt"
    def get_tokenizer(self): return self
    def apply_chat_template(self,chat,**kwargs):
        assert not kwargs["enable_thinking"]
        return list(map(ord,chat[1]["content"]))
    def generate(self,prompts,**kwargs):
        result=[]
        for p in prompts:
            job=json.loads("".join(map(chr,p["prompt_token_ids"])))
            verdict={}
            for key,w in job.items():
                assert "line" not in w and "audio" not in w
                ref=w["ref"]
                assert ref!="数据记录"
                if "paid" in ref: label,pairs="itn",[["$2,500","twenty-five hundred dollars"]]
                elif "58" in ref: label,pairs="itn",[["58","五八九"]]
                else: label,pairs="missing",[]
                verdict[key]={"label":label,"pairs":pairs}
            raw="{}" if "2019" in ref else json.dumps(verdict)
            with self.marker.open("a") as log: log.write("x")
            result.append(SimpleNamespace(outputs=[SimpleNamespace(text=raw,finish_reason="stop")]))
        return result
"""


def test_pipeline(tmp_path, monkeypatch):
    src, model, work = fixture(tmp_path)
    (tmp_path / "vllm.py").write_text(FAKE, encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    before = {p: p.read_bytes() for p in src.rglob("*.json*")}
    opts = ["--work-dir", str(work)]
    prep = [
        "prepare",
        *opts,
        "--input-dir",
        str(src),
        "--workers",
        "2",
        "--expect-rows",
        "7",
        "--pilot-rows",
        "2",
    ]
    gpu = ["infer", *opts, "--model", str(model), "--gpus", "0,1"]
    finish = ["finish", *opts, "--workers", "2"]
    manifest = cli.main(prep)
    assert manifest["blocked"] == {"failed": 1}
    assert manifest["pilot_rows"] == 2
    assert cli.main([*gpu, "--pilot"]) == 0
    pilot = cli.main([*finish, "--pilot"])
    assert pilot["total"] == 2
    with pytest.raises(SystemExit):
        cli.main(finish)
    with pytest.raises(SystemExit):
        cli.main([*gpu, "--tp", "1"])
    assert not (work / "report").exists()
    assert cli.main(gpu) == 2
    assert cli.main(gpu) == 7
    assert (model / "calls.txt").read_text() == "x" * 7
    result = cli.main(finish)
    assert result["counts"] == {"keep": 1, "drop": 1, "trim_tail": 1, "review": 4}
    assert result["blocked"] == result["errors"] == 1
    assert result["requests"] == 7
    assert result["by_reason"]["invalid_prefix"]["review"] == 1
    assert result["by_reason"]["quote_conflict"]["review"] == 1
    report = work / "report"
    trim = orjson.loads((report / "timestamps/trim_tail.jsonl").read_bytes())
    assert (
        trim["edge_triage"]["keep_audio_ms"] == [0, 4200]
        and len(trim["timestamps"]) == 1
    )
    assert trim["messages"][-1]["content"] == "<zh><spk1>我们今天讨论"
    assert "twenty-five hundred" in (report / "examples.md").read_text(encoding="utf8")
    assert (report / "report.md").is_file()
    assert all(p.read_bytes() == b for p, b in before.items())
    with pytest.raises(SystemExit):
        cli.main(finish)
    # A previous strict report already exists. Final publication reuses all
    # signed answers without touching the old output or loading model weights.
    old_report = (report / "summary.json").read_bytes()
    triage = tmp_path / "triage"
    triage.mkdir()
    (triage / "summary.json").write_bytes(
        dump(
            {
                "total": 700,
                "trimmed": 0,
                "input": "unused.jsonl",
                "counts": {"usable": 693, "filtered": 0, "review": 7},
            }
        )
    )
    (triage / "review.jsonl").write_bytes(
        (src / "timestamps/review.jsonl").read_bytes()
    )
    (triage / "filtered.jsonl").touch()
    (triage / "usable.jsonl").write_bytes(
        dump(sample_row("unchanged.wav", [("你好", 0, 1000, "zh", "spk1")])) * 693
    )
    target = tmp_path / "timestamp_final"
    args = [
        *finish,
        "--final",
        "--triage-dir",
        str(triage),
        "--output-dir",
        str(target),
    ]
    with pytest.raises(SystemExit):
        cli.main([*args, "--pilot"])
    assert not target.exists()
    summary = cli.main(args)
    assert summary["counts"] == {
        "usable": 696,
        "trimmed": 1,
        "review": 3,
        "filtered": 1,
    }
    assert summary["stages"]["qwen"] == {
        "keep": 2,
        "drop": 1,
        "trim_tail": 1,
        "review": 3,
    }
    assert (model / "calls.txt").read_text() == "x" * 7
    assert old_report == (report / "summary.json").read_bytes()
    rows = (target / "timestamped.jsonl").read_bytes().splitlines()
    # The second model-approved example was vetoed by strict mode. Preserve its
    # original transcript and the true order, even when ASR read different digits.
    assert orjson.loads(rows[199])["timestamps"][0]["text_plain"] == "收到58元"
    assert orjson.loads(rows[398])["edge_triage"]["keep_audio_ms"] == [0, 4200]
    assert orjson.loads((target / "trim_tail.jsonl").read_bytes())["final_line"] == 399
    assert (target / "qwen/report.md").exists()
    assert all(p.read_bytes() == b for p, b in before.items())

    # The same signed answers can publish a second output with an independent
    # batch. No inference, no duplicate tail trimming, no changes to the old files.
    paired = tmp_path / "1230" / "new_data"
    paired.mkdir(parents=True)
    combined = paired.parent / "timestamp_final"
    extra = ["--paired-dir", str(paired)]
    with pytest.raises(SystemExit):
        cli.main([*finish, *extra])
    combined_args = [*args[:-1], str(combined), *extra]
    with pytest.raises(SystemExit):
        cli.main(combined_args)
    pair = {
        "id": "001",
        "audio": "new.wav",
        "source_audio": "original.wav",
        "text": "新测试",
        "duration_ms": 2000,
        "audio_sha256": "1" * 64,
    }
    stamp = sample_row(pair["audio"], [(pair["text"], 0, 1900, "zh", "spk1")])
    stamp.update(id=pair["id"], audio_sha256=pair["audio_sha256"])
    (paired / "timestamped.jsonl").write_bytes(dump(stamp))
    (paired / "pairs.jsonl").write_bytes(dump(pair))
    stats = paired / "align_summary.json"
    stats.write_bytes(dump({"total": 2, "passed": 2, "review": 0, "phrases": 2}))
    with pytest.raises(SystemExit):
        cli.main(combined_args)
    assert not combined.exists()
    stats.write_bytes(dump({"total": 1, "passed": 1, "review": 0, "phrases": 1}))
    result = cli.main(combined_args)
    assert result["total"] == 701
    assert result["counts"] == dict(summary["counts"], usable=697)
    assert result["stages"] == summary["stages"]
    assert result["paired_speech"]["first_line"] == 697
    assert result["paired_speech"]["last_line"] == 697
    assert "1230/new_data" in (combined / "report.md").read_text(encoding="utf8")
    output = (combined / "timestamped.jsonl").read_bytes().splitlines()
    assert output[:-1] == rows
    added = orjson.loads(output[-1])
    decision = added.pop("edge_triage")
    assert (decision["bucket"], decision["action"], decision["reason"]) == (
        "usable",
        "keep",
        "edge_asr_direct_pass",
    )
    assert added == dict(stamp, source_batch="1230/new_data", source_batch_line=1)
    assert (combined / "trim_tail.jsonl").read_bytes() == (
        target / "trim_tail.jsonl"
    ).read_bytes()
    assert (model / "calls.txt").read_text() == "x" * 7
    with pytest.raises(SystemExit):
        cli.main(combined_args)
    answer = next((work / "answers").glob("*.jsonl"))
    answer.write_bytes(answer.read_bytes() + b"\n")
    with pytest.raises(SystemExit):
        cli.main(gpu)


@pytest.mark.parametrize("bad", ["line", "audio", "count", "missing", "action"])
def test_wrong_source(tmp_path, bad):
    src, _model, work = fixture(tmp_path)
    path = src / "timestamps/review.jsonl"
    rows = [orjson.loads(line) for line in path.read_bytes().splitlines()]
    if bad == "line":
        rows[0]["edge_triage"]["source_line"] += 1
    elif bad == "audio":
        rows[-1]["audios"] = ["another/" + rows[-1]["audios"][0]]
    elif bad == "action":
        rows[0]["edge_triage"]["action"] = "keep"
    elif bad == "missing":
        rows.pop()
    path.write_bytes(b"".join(map(dump, rows)))
    with pytest.raises(SystemExit):
        cli.main(
            [
                "prepare",
                "--input-dir",
                str(src),
                "--work-dir",
                str(work),
                "--workers",
                "1",
                "--expect-rows",
                "8" if bad == "count" else "7",
            ]
        )
    assert not work.exists()
