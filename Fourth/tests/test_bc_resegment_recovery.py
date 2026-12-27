"""No accelerator needed. Exercise recovery, packed inferences, resume and projection."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from bc_realign import resegment as pipe, resegment_prompt as prompt, resegment_text as text
from bc_realign.resegment_recover import recover
from bc_realign.resegment_response import checked_cuts


def recording(s):
    return {"audios": ["/clean.wav"], "messages": [{"role": "assistant", "content": s}]}


def raw(groups):
    return json.dumps(groups, ensure_ascii=False)


def failed(groups):
    return dict(attempts=3, error="应有 1 个独立的块，不可跨块或漏块", raw=raw(groups))


@pytest.mark.parametrize("n,sizes", [(4, [4, 6, 4, 6]), (6, [2, 4, 2, 4, 3, 3])])
def test_korean_sentence_groups_restore_the_exact_transcript(n, sizes):
    # One recording, one speaker. Spaces dropped at group starts belong to
    # the reference, not the completion. Keep every proposed phrase cut.
    groups = [["이번 회의는", *([" 다음 주에"] * (size - 2)), " 열립니다."] for size in sizes]
    reference = " ".join(map("".join, groups))
    job, mapping = text.build(recording("<ko><spk1>" + reference))
    assert len(groups) == n and len(job["blocks"]) == 1
    with pytest.raises(ValueError, match="独立"):
        text.validate(job, raw(groups))
    cuts, regrouped = checked_cuts(job, raw(groups))
    segments = text.project(job, mapping, cuts)["segments"]
    assert regrouped and len(segments) == sum(sizes)
    assert "".join(s["text"] for s in segments) == reference
    assert segments[sizes[0]]["text"] == " 이번 회의는"


@pytest.mark.parametrize("groups", [
    [["好。"], ["好。"], ["好。"], ["네."]],
    [["好。", "好。", "好。", "네."]],
    ["好。", "好。", "好。", "네."],
])
def test_recover_only_at_existing_phrase_edges(groups):
    job, mapping = text.build(recording("<zh><spk1>好。 好。<zh><spk2>好。\n<ko><spk2>네."))
    cuts, fixed = checked_cuts(job, raw(groups))
    assert fixed and cuts == [[2, 5], [3], [2]]
    result = text.project(job, mapping, cuts)
    assert [(s["speaker"], s["language"], s["text"]) for s in result["segments"]] == [
        ("spk1", "zh", "好。"), ("spk1", "zh", " 好。"), ("spk2", "zh", "好。\n"), ("spk2", "ko", "네.")]
    assert checked_cuts(job, raw([["好。", " 好。"], ["好。"], ["네."]])) == (cuts, False)


@pytest.mark.parametrize("source,groups", [
    ("<ko><spk1>안녕. 반가워요.", [["안녕."], ["반갑습니다."]]),
    ("<ko><spk1>안녕. 반가워요.", [["안녕."], ["反正"]]),
    ("<ko><spk1>안녕. 반가워요.", [["안녕."], []]),
    ("<ko><spk1>안녕. 반가워요.", [["안녕."], [None]]),
    ("<en><spk1>It's 3.14.", [["It's 3."], ["14."]]),
    ("<en><spk1>New  York office", [["New York"], ["office"]]),
    ("<zh><spk1>能<zh><spk2>不能", [["能不能"]]),
    ("<zh><spk1>你好<ko><spk2>안녕하세요", [["你好안녕하세요"]]),
    ("<zh><spk1>你好<zh><spk2>你好", [["你好"]]),
    ("<zh><spk1>好。", [["好。"], ["好。"]]),
    ("<zh><spk1>你好。", [["你好"], ["。"]]),
    ("<zh><spk1>明天早上。下午见。", [["明天早上。下午"], ["见。"]]),
    ("<ko><spk1>지금부터이야기를다시한번시작해보겠습니다. 네.", [["지금부터이야기를다시한번시작해보겠습니다."], ["네."]]),
])
def test_no_relaxed_text_or_boundary_checks(source, groups):
    job, _ = text.build(recording(source))
    with pytest.raises(ValueError):
        checked_cuts(job, raw(groups))


def test_no_partial_json_no_explanation():
    job, _ = text.build(recording("<zh><spk1>明天见。"))
    response = raw([["明天见。"]])
    fence = chr(96) * 3
    assert checked_cuts(job, fence + "json\n" + response + "\n" + fence) == ([[4]], True)
    for bad in [response[:-1], response + " done", "answer: " + response, response + response]:
        with pytest.raises(ValueError):
            checked_cuts(job, bad)


@pytest.mark.parametrize("lang", sorted(prompt.EXAMPLES))
def test_last_demo_for_single_block_and_retry_prefix(lang):
    job = dict(blocks=[dict(language=lang, text="example")], terms=[])
    first, second = [prompt.messages(job, retry=f"第1块第{i}字符附近短语过长") for i in (2, 99)]
    assert first[:-1] == second[:-1] and first[-1] != second[-1]
    demo = json.loads(first[-3]["content"])
    assert len(demo["blocks"]) == len(json.loads(first[-2]["content"])) == 1
    example = dict(blocks=[dict(language=lang, text=demo["blocks"][0])], terms=[])
    assert text.validate(example, first[-2]["content"])


def existing_work(root, monkeypatch):
    work = root / "original"
    merged = root / "merged.jsonl"
    monkeypatch.setattr(pipe, "PART_SIZE", 2)
    rows = [recording("<ko><spk1>내일이요? 네, 맞아요."), recording("<zh><spk1>原来成功。"),
            recording("<zh><spk1>重新识别"), {"_abc_error": "bad source"},
            recording("<en><spk2>Need a retry"), recording("<en><spk2>Keep this"),
            recording("<en><spk3>Still fails"), recording("<zh><spk1>新数据"),
            recording("<ko><spk1>오늘이에요. 내일 만나요.")]
    merged.write_bytes(b"".join(map(pipe.dump, rows)))
    info = pipe.prepare(merged, work, workers=1)
    # Simulate a checkpoint produced before the response wrapper existed.
    code = pipe.code_id()
    code.pop("resegment_response.py")
    code.update({"resegment_prompt.py": "previous", "resegment_vllm.py": "previous"})
    model = root / "config.json"
    model.write_text("{}", encoding="utf-8")
    config = dict(manifest=pipe.sha(pipe.dump(info)), code=code, model=pipe.fingerprint(model),
                  weights=[], tp=2, max_model_len=8192, retries=2)
    (work / "inference.json").write_bytes(pipe.dump(config))
    (work / "answers").mkdir()
    signature = pipe.sha(pipe.dump(config))
    answers = [
        [failed([["내일이요?"], ["네, 맞아요."]]), dict(cuts=[[5]], attempts=1)],
        [failed([["重新"], ["错了"]]), dict(error="bad source", attempts=0)],
        [failed([["Need"]]), dict(cuts=[[9]], attempts=1)],
    ]
    for part, results in zip(info["parts"], answers):
        pipe.write_result(work, part, signature, results)
    (work / "answers/000003.tmp").write_bytes(b"unfinished")
    return work, merged


def snapshots(work):
    return {p.relative_to(work): p.read_bytes() for p in work.rglob("*") if p.is_file() and p.name != ".lock"}


def test_recover_resume_cli_no_duplicate_submissions(tmp_path, monkeypatch):
    old, merged = existing_work(tmp_path, monkeypatch)
    before = snapshots(old)
    new, out = tmp_path / "upgrade", tmp_path / "out"
    log = tmp_path / "gpu.jsonl"
    (tmp_path / "vllm.py").write_text('''
import json, os
from types import SimpleNamespace as Obj
SamplingParams = Obj
class LLM:
    def __init__(self, **kw):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1"
        assert kw["tensor_parallel_size"] == 2 and kw["max_num_seqs"] == 2
    def get_tokenizer(self):
        return self
    def encode(self, s, **kw):
        return list(s.encode())
    def apply_chat_template(self, chat, **kw):
        return self.encode(chat[-1]["content"])
    def generate(self, prompts, **kw):
        batch = [json.loads(bytes(p["prompt_token_ids"])) for p in prompts]
        with open("gpu.jsonl", "a") as stream:
            print(json.dumps(batch), file=stream)
        result = []
        for item in batch:
            src = item["blocks"][0]
            value = [[src]]
            if src == "Still fails": value = [["Still"]]
            if src.startswith("오늘"): value = [["오늘이에요."], ["내일 만나요."]]
            result.append(Obj(outputs=[Obj(text=json.dumps(value), finish_reason="stop")]))
        return result
''', encoding="utf-8")

    def run(*args, fails=False):
        response = subprocess.run([sys.executable, "-B", "-S", "-X", "utf8", pipe.__file__, *map(str, args)],
                                  capture_output=True, encoding="utf-8", timeout=90, cwd=tmp_path,
                                  env=dict(os.environ, PYTHONPATH=str(tmp_path)))
        assert bool(response.returncode) == fails, response.stdout + response.stderr
        return response.stdout + response.stderr

    assert "recover" in run("infer", old, fails=True)
    run("recover", old, new, "--workers", 2)
    assert not log.exists() and snapshots(old) == before
    report = pipe.load(new / "recovery.json")
    assert [report[k] for k in ("kept", "recovered", "pending", "unstarted", "source_errors", "to_infer")] == [
        2, 1, 2, 3, 1, 5]
    assert report["old_parts"] == 3
    with pytest.raises(ValueError, match="已存在"):
        recover(old, new)
    assert "续跑 infer" in run("finish", merged, new, out, "--workers", 1, fails=True)
    assert not out.exists()
    assert "参数或模型发生变化" in run("infer", new, "--retries", 2, fails=True)
    ready = new / "answers/000000.jsonl"
    saved = ready.read_bytes()
    args = ["infer", new, "--gpus", "0,1", "--batch-size", 2]
    step = run(*args)
    assert "归组通过 1 行" in step and "2 片合跑" in step
    log_before = log.read_bytes()
    batches = list(map(json.loads, log_before.splitlines()))
    calls = [item["blocks"][0] for batch in batches for item in batch]
    assert sorted(calls) == sorted(["重新识别", "Need a retry", "Still fails", "Still fails", "新数据", "오늘이에요. 내일 만나요."])
    assert any([item["blocks"][0] for item in b] == ["重新识别", "Need a retry"] and
               all("retry" in item for item in b) for b in batches)
    assert "已有完整断点" in run(*args)
    assert log.read_bytes() == log_before and ready.read_bytes() == saved
    run("finish", merged, new, out, "--workers", 2)
    assert snapshots(old) == before
    data = list(map(json.loads, (out / "segmented.jsonl").read_bytes().splitlines()))
    assert [r["merged_line"] for r in data] == list(range(1, 10))
    assert [r["attempts"] for r in data] == [3, 1, 4, 0, 4, 1, 2, 1, 1]
    assert [r["merged_line"] for r in data if not r["ok"]] == [4, 7]
    assert [s["text"] for s in data[0]["segments"]] == ["내일이요?", " 네, 맞아요."]
    counts = pipe.load(out / "summary.json")["counts"]
    assert counts["recovered"] == 1 and counts["regrouped"] == 2


@pytest.mark.parametrize("damage", ["input", "signature", "answer", "manifest", "validator", "cuts"])
def test_migration_refuses_corrupt_input_or_checkpoint(tmp_path, monkeypatch, damage):
    old, _ = existing_work(tmp_path, monkeypatch)
    output = tmp_path / "result"
    config = pipe.load(old / "inference.json")
    if damage in ("input", "answer"):
        (old / ("inputs/000004.jsonl" if damage == "input" else "answers/000001.jsonl")).write_bytes(b"{}\n")
    elif damage == "cuts":
        part = pipe.manifest(old)["parts"][0]
        signature = pipe.sha(pipe.dump(config))
        answers = pipe.read_result(old, part, signature)
        answers[1]["cuts"] = [[1]]
        pipe.write_result(old, part, signature, answers)
    else:
        if damage == "validator":
            config["code"]["text_screen.py"] = "other"
        elif damage == "manifest":
            config["manifest"] = "other"
        else:
            config["retries"] = 999
        (old / "inference.json").write_bytes(pipe.dump(config))
    before = snapshots(old)
    with pytest.raises(ValueError):
        recover(old, output, workers=1)
    assert not output.exists() and snapshots(old) == before


def test_backlog_resume_after_lost_worker(tmp_path, monkeypatch):
    """Dropping the in-memory queue must not replay first-pass successes."""
    from collections import deque
    monkeypatch.setattr(pipe, "PART_SIZE", 2)
    merged, work = tmp_path / "merged.jsonl", tmp_path / "work"
    source = ["甲乙", "一", "丙丁", "二", "戊己", "三"]
    merged.write_bytes(b"".join(pipe.dump(recording("<zh><spk1>" + s)) for s in source))
    info = pipe.prepare(merged, work, workers=1)
    (work / "answers").mkdir()
    actual = []

    class Retry:
        def generate(self, jobs, *, reasons, rounds):
            actual.append(([j["blocks"][0]["text"] for j in jobs], rounds, reasons))
            return [dict(cuts=[[len(j["blocks"][0]["text"])]], attempts=1) if r or i == 0 else
                    dict(error="too long", raw="bad", attempts=1, retry_round=1, pending=True)
                    for i, (j, r) in enumerate(zip(jobs, rounds))]

    backlog = deque()
    for part in info["parts"]:
        result = pipe.infer_batch(work, [part], "sig", Retry(), False, backlog)
        assert result["waiting"] == result["passed"] == 1
    assert list(pipe.work_batches(work, info, "sig", False, 1024)) == [info["parts"]]
    assert pipe.retry_batch(backlog, 2) == info["parts"][:2]
    assert pipe.retry_batch(backlog, 2) == info["parts"][2:]
    # A fresh process sees only the three scheduled retry slots.
    batch, = pipe.work_batches(work, info, "sig", False, 1024)
    result = pipe.infer_batch(work, batch, "sig", Retry(), False, deque())
    assert result["waiting"] == 0 and result["requests"] == result["passed"] == 3
    assert actual[-1] == (["一", "二", "三"], [1] * 3, ["too long"] * 3)
    assert not list(pipe.work_batches(work, info, "sig", False, 1024))
    for part in info["parts"]:
        assert [r["attempts"] for r in pipe.read_result(work, part, "sig")] == [1, 2]


def test_no_truncated_or_length_limited_recovery():
    from bc_realign.resegment_recover import _restore

    job, _ = text.build(recording("<zh><spk1>明天见。"))
    response = raw([["明天见。"]])
    for reason, saved in [("Qwen response reached token limit", response),
                          ("invalid", response.ljust(4096)), ("invalid", response[:-2])]:
        answer, category = _restore(job, dict(error=reason, raw=saved, attempts=3))
        assert category == "pending" and answer["pending"] and "cuts" not in answer
