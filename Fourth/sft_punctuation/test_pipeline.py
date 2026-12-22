"""端到端测试使用真实 WAV、原重铸器和模拟 vLLM，不需要显卡。"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import wave

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import artifacts
import review
import run as pipeline
import switch_rules as rules
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.sft_checks import read_tokens, validate_row
from fourth_asr.training_prompt import FOCUSED_SPEAKER_DIGITS


def wav(path, ms):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(b"\x00\x00" * 16 * ms)


def sample(first="我们首先要考虑的是。"):
    phrases = [f"<zh><spk1>{first}", "<ko><spk2>이미 확인했습니다.", "<de><spk3>Wir sind bereit."]
    return dict(
        audios=["room.wav"], messages=[dict(role="assistant", content="".join(phrases))],
        output=json.dumps(dict(segments=[dict(source_text="".join(phrases[:2])), dict(source_text=phrases[2])]),
                          ensure_ascii=False),
        timestamps=[dict(start_ms=0, end_ms=1750, spans=[
            dict(language="zh", speaker="spk1", text_plain=first, start_ms=0, end_ms=700),
            dict(language="ko", speaker="spk2", text_plain="이미 확인했습니다.", start_ms=1100, end_ms=1750)
        ]), dict(start_ms=2200, end_ms=2950)])


def mono():
    texts = ["<zh><spk1>我们把。", "<zh><spk1>这个问题解决了。"]
    return dict(audios=["room.wav"], messages=[dict(role="assistant", content="".join(texts))],
                output=dict(segments=[dict(source_text=t) for t in texts]),
                timestamps=[dict(start_ms=0, end_ms=800), dict(start_ms=990, end_ms=3710)])


def inputs(tmp_path):
    wav(tmp_path / "room.wav", 4000)
    wav(tmp_path / "terms.wav", 2000)
    (tmp_path / "residual").mkdir()
    wav(tmp_path / "residual" / "res.wav", 1620)
    (tmp_path / "model").mkdir()
    (tmp_path / "model/config.json").write_text("{}")
    term = {"术语": "Ascend P2", "句子": "请核对 Ascend P2 的标签。", "audio": "terms.wav",
            "text": "请核对\n Ascend P2 的标签。", "timestamps": [
                dict(index=1, start_ms=10, end_ms=800, text="请核对"),
                dict(index=2, start_ms=1050, end_ms=1900, text=" Ascend P2 的标签。")]}
    (tmp_path / "terms.jsonl").write_bytes(artifacts.encoded(term))
    return ["--timestamps", str(tmp_path / "main.jsonl"), "--terms", str(tmp_path / "terms.jsonl"),
            "--residual", str(tmp_path / "residual"), "--work-dir", str(tmp_path / "review"),
            "--output-dir", str(tmp_path / "sft"), "--workers", "2", "--batch-size", "6",
            "--model", str(tmp_path / "model"), "--gpu-groups", "0,1", "2,3"]


class FakeEngine:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize and add_generation_prompt and not enable_thinking
        text = messages[1]["content"]
        if "OVERFLOW" in text:
            return [1] * 8190
        assert "[B1]" in text and "[B2]" in text and "[B3]" not in text
        return [int("失败" in text), int("重试" in text)]

    def generate(self, prompts, sampling_params, use_tqdm):
        result = []
        for prompt, params in zip(prompts, sampling_params):
            fail, retry = prompt["prompt_token_ids"]
            text = '{"B1":"INCOMPLETE","B2":"COMPLETE"}'
            if fail or (retry and params.temperature == 0):
                text = '{"B1":"COMPLETE"}'
            output = SimpleNamespace(finish_reason="stop", text=text)
            result.append(SimpleNamespace(outputs=[output]))
        return result


def fake_factory(model, tp):
    assert tp == 2
    assert os.environ["CUDA_VISIBLE_DEVICES"] in ("0,1", "2,3")
    engine = FakeEngine()
    return engine, engine, SimpleNamespace


def read_rows(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def test_review_and_full_build(tmp_path, monkeypatch):
    argv = inputs(tmp_path)
    source = tmp_path / "main.jsonl"
    raw = [mono(), *([sample()] * 19), sample("重试。"), sample("失败。"), sample("OVERFLOW。")]
    original = b"".join(map(artifacts.encoded, raw)) + b"broken\n"
    source.write_bytes(original)
    args = pipeline.parse_args(["all", *argv])
    work, out = args.work_dir, args.output_dir
    work.mkdir()
    monkeypatch.setattr(artifacts, "BLOCK_BYTES", 750)
    plan = artifacts.plan(args)
    assert plan["counts"] == dict(rows=24, multilingual=22, candidates=22, periods=44, scan_errors=1)
    assert read_rows(work / "scan_errors.jsonl")[0]["source_line"] == 24
    assert read_rows(work / "candidates.jsonl")[0]["text"] == (
        "<zh><spk1>我们首先要考虑的是[B1]\n<ko><spk2>이미 확인했습니다[B2]\n<de><spk3>Wir sind bereit.")
    assert artifacts.existing_plan(work) == plan
    report = review.infer(args, plan, fake_factory)
    assert report["counts"]["requests"] == 23
    assert report["counts"]["retries"] == report["counts"]["failed"] == 2
    # 已完成的批次不能再次启动 GPU。
    assert review.infer(args, plan, None) == report
    summary = pipeline.decide(args, plan)
    assert summary["decisions"]["removed"] == 1
    assert summary["decisions"]["to_comma"] == 19
    assert summary["decisions"]["kept"] == 24
    assert [row["source_line"] for row in read_rows(work / "failed.jsonl")] == [22, 23]
    pipeline.build(args, plan)
    assert source.read_bytes() == original
    rows, turns = read_rows(out / "train.jsonl"), read_rows(out / "turns.jsonl")
    assert len(rows) == len(turns) == 25
    assert read_rows(out / "rejected.jsonl")[0]["line"] == 24
    tokens = read_tokens(out / "token.txt")
    for row, raw, index in zip(rows, (out / "train.jsonl").read_bytes().splitlines(), turns):
        validate_row(row, tokens, decode=True)
        assert row["messages"][0]["content"] == FOCUSED_SPEAKER_DIGITS
        assert hashlib.sha256(raw).hexdigest() == index["train_sha256"]
    replies = [[m["content"] for m in row["messages"] if m["role"] == "assistant"] for row in rows]
    assert replies[0] == [DIRECT+"我们把", WAIT, WAIT, DIRECT+"这个问题解决了"]
    assert sum(texts[0].endswith("，") for texts in replies[1:21]) == 19
    for text in replies[1:23]:
        assert text[1:] == [WAIT, DIRECT+SPK_CHANGE+"이미 확인했습니다.", DIRECT+SPK_CHANGE+"Wir sind bereit.", WAIT]
    assert replies[21][0] == DIRECT+"失败。"
    assert replies[22][0] == DIRECT+"OVERFLOW。"
    assert replies[23] == [DIRECT+"请核对", DIRECT+" Ascend P2 的标签"]
    assert replies[24] == [WAIT, WAIT, WAIT]
    assert turns[1]["turn_languages"] == ["zh", None, "ko", "de"]
    assert [t["source"] for t in turns] == ["main"] * 23 + ["terms", "residual"]
    assert artifacts.load(out / "punctuation_summary.json") == summary
    args.workers = 1
    assert pipeline.decide(args, plan) == summary
    args.delete_percent = 100
    assert pipeline.decide(args, plan)["decisions"]["removed"] == 20
    args.output_dir = tmp_path / "bad"
    with (work / "decisions.jsonl").open("ab") as stream:
        stream.write(artifacts.encoded(dict(source_line=25)))
    with pytest.raises(RuntimeError, match="行数"):
        pipeline.build(args, plan)
    assert not (args.output_dir / "train.jsonl").exists()


def test_no_candidates_full_cli(tmp_path):
    argv = inputs(tmp_path)
    (tmp_path / "main.jsonl").write_bytes(artifacts.encoded(mono()).rstrip())
    subprocess.run([sys.executable, HERE / "run.py", "all", *argv], check=True, cwd=tmp_path, timeout=60)
    assert (tmp_path / "review/decisions.jsonl").read_bytes() == b""
    assert len(read_rows(tmp_path / "sft/train.jsonl")) == 3


@pytest.mark.parametrize("left", ["Really?", "真的吗！", "还没说完……", "E.g.", "Hello...", "Dr.", "Hello,", "3."])
def test_protected_periods(left):
    assert not rules.boundaries([("en", "spk1", left), ("zh", "spk2", "14。")])


def test_language_changes_and_labels():
    assert not rules.boundaries([("zh-CN", "spk1", "你好。"), ("cmn", "spk2", "他说。"),
                                 ("und", "spk3", "再见。")])
    points = rules.boundaries([("zh", "spk1", "结束。"), ("zh", "spk2", "如果。” "),
                               ("ja", "spk2", "私は。"), ("zh", "spk3", "好。")])
    assert [p["run"] for p in points] == [1, 2]
    assert [rules.comma(code) for code in ["zh-CN", "ja", "ko", "ar"]] == ["，", "、", ",", "،"]
    for text in ('{"B1":"COMPLETE","B2":"YES"}', '{"B1":"COMPLETE"}', "改成逗号",
                 '{"B1":"INCOMPLETE","B1":"COMPLETE","B2":"UNCERTAIN"}'):
        with pytest.raises(ValueError):
            rules.parse_response(text, points)
    assert rules.parse_response('{"B1":"COMPLETE","B2":"UNCERTAIN"}', points)["B2"] == "UNCERTAIN"
    assert rules.comma("jpn") == "、" and rules.comma("arb") == "،"


def test_separately_timed_period_and_quotes():
    from fourth_asr.timestamped_source import Unit
    from collections import Counter
    ref = (("zh", "spk1", "需要的是。” "), ("en", "spk2", "Okay."))
    units = [Unit(0, 700, (("zh", "spk1", "需要的是"),)),
             Unit(700, 800, (("zh", "spk1", "。"),)),
             Unit(800, 820, (("zh", "spk1", "” "),)),
             Unit(1000, 2000, (ref[1],))]
    change = dict(**rules.boundaries(ref)[0], decision="INCOMPLETE", replacement="")
    projected, revised = rules.project(units, ref, Counter(), decision=dict(source_line=1, boundaries=[change]))
    assert "".join(u.text for u in projected) == "需要的是” Okay."
    assert revised[0][2] == "需要的是” "
    assert projected[-1].start_ms == 1000
    change["offset"] += 1
    with pytest.raises(RuntimeError, match="不匹配"):
        rules.project(units, ref, Counter(), decision=dict(source_line=1, boundaries=[change]))


def test_multiple_boundaries_in_one_unit_and_short_tail(tmp_path):
    from collections import Counter
    argv = inputs(tmp_path)
    text = "<zh><spk1>需要的是。<ko><spk1>그리고.<zh><spk2>可以。"
    row = dict(audios=["room.wav"], messages=[dict(role="assistant", content=text)],
               output=dict(segments=[dict(source_text=text)]),
               timestamps=[dict(start_ms=0, end_ms=3750)])
    raw = artifacts.encoded(row)
    item = rules.candidate(raw, Counter())
    decision = dict(item, source_line=1)
    for p, mark in zip(decision["boundaries"], ["，", ""]):
        p.update(replacement=mark, decision="INCOMPLETE")
    args = pipeline.parse_args(["build", *argv])
    payload, stats, _, index, error = rules.process_main((raw, decision), tmp_path, args)
    assert error is None
    train = json.loads(payload)
    validate_row(train, decode=True)
    assert train["messages"][-1]["content"] == DIRECT+"需要的是，"+SPK_CHANGE+"그리고"+SPK_CHANGE+"可以"
    assert stats["terminal_periods_removed"] == stats["switch_periods_removed"] == 1
    assert index["train_sha256"] == hashlib.sha256(payload.rstrip()).hexdigest()
    with pytest.raises(RuntimeError, match="不匹配"):
        rules.process_main((raw+b" ", decision), tmp_path, args)


def test_cache_uses_asr_and_32_cpu_workers(tmp_path, monkeypatch):
    args = pipeline.parse_args(["cache", "--output-dir", str(tmp_path)])
    (tmp_path / "train.jsonl").touch()
    commands = []
    monkeypatch.setattr(pipeline.subprocess, "run", lambda cmd, check: commands.append(cmd))
    pipeline.cache(args)
    cmd, = commands
    assert cmd[cmd.index("--model")+1] == str(args.asr_model) != str(args.model)
    assert cmd[cmd.index("--workers")+1] == "32"
    assert cmd[cmd.index("--output")+1] == str(tmp_path / "train.cache")


def test_retry_only_truncated_answers():
    class Truncated(FakeEngine):
        def generate(self, prompts, sampling_params, use_tqdm):
            results = super().generate(prompts, sampling_params, use_tqdm)
            if sampling_params[0].temperature == 0:
                results[0].outputs[0].finish_reason = "length"
            return results
    item = {"text": "甲[B1]乙[B2]", "source_line": 123, "boundaries": [{"id": "B1"}, {"id": "B2"}]}
    rows, stats = review.generate([item, item], (Truncated(), FakeEngine(), SimpleNamespace))
    assert len(rows) == 2
    assert (stats["requests"], stats["retries"], stats["failed"]) == (3, 1, 0)
