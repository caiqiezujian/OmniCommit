"""CPU-only checks for the worker's batching and retry contract."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from bc_realign.resegment_vllm import Generator


def job(text):
    return dict(blocks=[dict(language="zh", text=text)], terms=[])


def reply(text, reason="stop"):
    outputs = [] if text is None else [SimpleNamespace(text=text, finish_reason=reason)]
    return SimpleNamespace(outputs=outputs)


@pytest.fixture
def worker(monkeypatch):
    state = SimpleNamespace(prompts=[], encoded=[], config={"num_attention_heads": 8, "num_key_value_heads": 1})

    def read_config(path, *, encoding):
        assert path == Path("local-qwen/config.json") and encoding == "utf-8"
        return json.dumps(state.config)

    def messages(job, retry):
        state.prompts.append((job, retry))
        return [dict(role="system", content=retry), dict(role="user", content=job["blocks"][0]["text"])]

    def template(chat, *, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize and add_generation_prompt and enable_thinking is False
        n = len(chat[1]["content"])
        if chat[0]["content"]:
            return {"input_ids": [[2] * (n + 1)]}
        return [1] * n

    def encode(text, *, add_special_tokens):
        assert add_special_tokens is False
        state.encoded.append(text)
        return list(text.encode())

    def validate(job, raw):
        if raw != "ok":
            raise ValueError("invalid " + raw)
        return [[len(b["text"])] for b in job["blocks"]]

    state.engine = Mock()
    state.engine.get_tokenizer.return_value = SimpleNamespace(apply_chat_template=template, encode=encode)
    state.load = Mock(return_value=state.engine)
    monkeypatch.setattr(Path, "read_text", read_config)
    monkeypatch.setattr(os, "environ", dict(os.environ, CUDA_VISIBLE_DEVICES="4,5"))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=state.load, SamplingParams=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "bc_realign.resegment_prompt", SimpleNamespace(messages=messages))
    monkeypatch.setitem(sys.modules, "bc_realign.resegment_text", SimpleNamespace(validate=validate))
    return state


def test_lazy_local_engine_and_multilingual_budget(worker):
    gen = Generator("local-qwen", 2, 2048)
    assert gen.generate([]) == []
    worker.load.assert_not_called()
    source = job("中文" * 200)
    source["blocks"].append(dict(language="en", text='a "quote"'))
    worker.engine.generate.side_effect = [[reply("ok")], [reply("ok")]]
    assert gen.generate([source]) == [dict(cuts=[[400], [9]], attempts=1)]
    assert gen.generate([job("短")]) == [dict(cuts=[[1]], attempts=1)]
    worker.load.assert_called_once()
    model = worker.load.call_args.kwargs
    assert model["model"] == model["tokenizer"] == "local-qwen"
    assert model["tensor_parallel_size"] == 2 and model["dtype"] == "bfloat16"
    assert model["max_num_seqs"] == 512 and model["max_num_batched_tokens"] == 32768
    assert model["enable_prefix_caching"] and model["enable_chunked_prefill"]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4,5" and os.environ["HF_HUB_OFFLINE"] == "1"
    assert json.loads(worker.encoded[0]) == [[b["text"]] for b in source["blocks"]]
    large, small = worker.engine.generate.call_args_list
    assert large.kwargs["sampling_params"][0].max_tokens == int(len(worker.encoded[0].encode()) * 1.85) + 96
    assert small.kwargs["sampling_params"][0].max_tokens == 128


def test_only_invalid_answers_retry_in_order(worker):
    jobs = [job("a"), job("bb"), job("ccc"), job("dddd")]
    worker.engine.generate.side_effect = [
        [reply("ok"), reply("bad")], [reply("ok", "length"), reply(None)],
        [reply("ok"), reply("bad again")], [reply("ok")], [reply("ok")],
    ]
    assert Generator("local-qwen", 2, 2).generate(jobs) == [
        dict(cuts=[[1]], attempts=1), dict(cuts=[[2]], attempts=2),
        dict(cuts=[[3]], attempts=3), dict(cuts=[[4]], attempts=2),
    ]
    assert worker.prompts[4:] == [(jobs[1], "invalid bad"), (jobs[2], "Qwen response reached token limit"),
                                  (jobs[3], "empty Qwen response"), (jobs[2], "invalid bad again")]
    calls = worker.engine.generate.call_args_list
    assert [len(c.args[0]) for c in calls] == [2, 2, 2, 1, 1]
    for call, rnd in zip(calls, [0, 0, 1, 1, 2]):
        assert not call.kwargs["use_tqdm"]
        samples = call.kwargs["sampling_params"]
        assert len(call.args[0]) == len(samples)
        for prompt, sample in zip(call.args[0], samples):
            assert prompt["prompt_token_ids"][0] == (2 if rnd else 1)
            assert sample.seed == 42 + rnd and sample.skip_special_tokens
            assert (sample.temperature, sample.top_p) == ((0.20, 0.95) if rnd else (0, 1))


def test_context_errors_isolated_and_count_only_actual_submissions(worker):
    worker.engine.generate.side_effect = [[reply("bad"), reply("ok")]]
    jobs = [job("x" * 70), job("y" * 32), job("z")]
    first, second, third = Generator("local-qwen", 2, 8, max_model_len=70).generate(jobs)
    assert "context" in first["error"] and first["attempts"] == 0 and first["raw"] == ""
    assert "context" in second["error"] and second["attempts"] == 1 and second["raw"] == "bad"
    assert third == dict(cuts=[[1]], attempts=1)
    worker.engine.generate.assert_called_once()
    assert [p.max_tokens for p in worker.engine.generate.call_args.kwargs["sampling_params"]] == [38, 69]


def test_final_failure_keeps_only_bounded_diagnostics(worker):
    worker.engine.generate.side_effect = [[reply("first")], [reply("末" * 5000)]]
    failure, = Generator("local-qwen", 2, 1, retries=1).generate([job("中")])
    assert failure == dict(error=("invalid " + "末" * 5000)[:512], attempts=2, raw="末" * 4096)


@pytest.mark.parametrize("config", [{"num_attention_heads": 7}, {"text_config": {"num_key_value_heads": 3}}])
def test_incompatible_tp_fails_before_loading(worker, config):
    worker.config = config
    with pytest.raises(ValueError, match="TP=2"):
        Generator("local-qwen", 2, 1).generate([job("短")])
    worker.load.assert_not_called()


@pytest.mark.parametrize("failure", [RuntimeError("engine died"), [], [reply("ok", "abort")]])
def test_engine_errors_propagate_without_retry(worker, failure):
    worker.engine.generate.side_effect = [failure]
    with pytest.raises(RuntimeError):
        Generator("local-qwen", 2, 1).generate([job("短")])
    worker.engine.generate.assert_called_once()


def test_tokenizer_incompatibility_is_not_a_bad_data_row(worker):
    worker.engine.get_tokenizer.return_value.apply_chat_template = Mock(side_effect=TypeError("bad template"))
    with pytest.raises(TypeError, match="bad template"):
        Generator("local-qwen", 2, 1).generate([job("短")])
    worker.engine.generate.assert_not_called()


@pytest.mark.parametrize("level", ["full", "short", "minimal", "bare", "too_small"])
def test_automatic_prompt_reduction_preserves_entire_recording(level):
    from bc_realign.resegment_prompt import messages

    source = job("看过星舟K2吗？")
    source["blocks"].append(dict(language="en", text=" Yes.\n"))
    source["terms"] = ["星舟K2"]
    expected = dict(blocks=["看过星舟K2吗？", " Yes.\n"], terms=["星舟K2"])
    seen = []

    def tokens(chat, **kwargs):
        assert json.loads(chat[-1]["content"]) == expected
        seen.append(chat)
        return [1] * sum(len(m["content"]) for m in chat)

    target = messages(source, level="bare" if level == "too_small" else level)
    length = len(tokens(target))
    seen.clear()
    budget = max(128, int(len(json.dumps([[s] for s in expected["blocks"]], ensure_ascii=False,
                                          separators=(",", ":"))) * 1.85) + 96)
    model = Generator("local-qwen", 2, 1, max_model_len=length + (0 if level == "too_small" else budget))
    model._llm = Mock()
    model._tokenizer = SimpleNamespace(encode=lambda s, **kw: list(s), apply_chat_template=tokens)
    model._sampling = SimpleNamespace
    model._llm.generate.return_value = [reply(json.dumps([["看过", "星舟K2吗？"], [" Yes.\n"]]))]
    result, = model.generate([source])
    assert seen[0] == messages(source) and seen[-1] == target
    if level == "too_small":
        assert "context" in result["error"] and result["attempts"] == 0
        model._llm.generate.assert_not_called()
    else:
        assert result["attempts"] == 1 and result.get("prompt_level", "full") == level
        assert result["cuts"] == [[2, 8], [6]]
        assert model._llm.generate.call_args.kwargs["sampling_params"][0].max_tokens == budget


def test_queued_requests_keep_order_and_use_individual_retry_settings(worker):
    model = Generator("local-qwen", 2, 2, retries=1, queue_size=4)
    jobs = [job("a"), job("abcd"), job("ab"), job("abc")]
    worker.engine.generate.return_value = [
        reply("ok"), reply("final fail"), reply("first fail"), reply("ok")]
    answers = model.generate(jobs, reasons=["", "", "", "bad"], rounds=[0, 0, 0, 1])
    assert worker.load.call_args.kwargs["max_num_seqs"] == 2
    worker.engine.generate.assert_called_once()
    call = worker.engine.generate.call_args
    assert [s.seed for s in call.kwargs["sampling_params"]] == [42, 43, 42, 42]
    assert [len(p["prompt_token_ids"]) for p in call.args[0]] == [4, 4, 2, 1]
    assert [a["attempts"] for a in answers] == [1] * 4
    assert answers[0]["cuts"] == [[1]] and answers[1]["cuts"] == [[4]]
    assert answers[2]["raw"] == "first fail" and answers[2]["pending"] and answers[2]["retry_round"] == 1
    assert answers[3]["raw"] == "final fail" and "pending" not in answers[3]
    with pytest.raises(ValueError, match="retry state"):
        model.generate(jobs, rounds=[2] * 4)
