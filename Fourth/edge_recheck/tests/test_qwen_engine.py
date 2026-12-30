"""Exercise a single offline review worker without importing CUDA or vLLM."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edge_recheck.qwen_engine import OUTPUT_TOKENS, Generator


def job(ref="五"):
    return {"head": {"lang": "zh", "ref": ref, "asr": "5", "partial_ref": False}}


def reply(text, reason="stop"):
    return SimpleNamespace(outputs=[SimpleNamespace(text=text, finish_reason=reason)])


@pytest.fixture
def worker(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}", encoding="utf8")
    prompts = []

    def messages(task, retry):
        prompts.append((task, retry))
        if not task:
            raise ValueError("无可比文本")
        return [{"role": "user", "content": task["head"]["ref"] + retry}]

    def parse(task, raw):
        if raw not in ("same", "uncertain"):
            raise ValueError("invalid " + raw)
        return {"head": raw}

    def template(chat, *, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize and add_generation_prompt and not enable_thinking
        return {"input_ids": [[1] * 8 + [ord(c) for c in chat[0]["content"]]]}

    monkeypatch.setitem(
        sys.modules,
        "edge_recheck.qwen_prompt",
        SimpleNamespace(messages=messages, parse=parse),
    )
    monkeypatch.setattr(os, "environ", dict(os.environ, CUDA_VISIBLE_DEVICES="6,7"))
    llm = Mock()
    llm.get_tokenizer.return_value.apply_chat_template = template
    load = Mock(return_value=llm)
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(LLM=load, SamplingParams=SimpleNamespace)
    )
    model = Generator(str(tmp_path), 2, 2, OUTPUT_TOKENS + 32, 0.9, 1)
    return SimpleNamespace(
        model=model, generate=llm.generate, load=load, prompts=prompts
    )


def test_retries_only_invalid_evidence_and_preserves_order(worker):
    items = [job("a"), job("b"), job("c")]
    worker.generate.side_effect = [
        [reply("bad"), reply("same")],
        [reply("uncertain")],
        [reply("same")],
    ]
    assert worker.model.generate([]) == []
    worker.load.assert_not_called()
    assert worker.model.generate(items) == [
        {"verdict": {"head": "same"}, "attempts": 2},
        {"verdict": {"head": "same"}, "attempts": 1},
        {"verdict": {"head": "uncertain"}, "attempts": 1},
    ]
    assert worker.prompts == [(item, "") for item in items] + [
        (items[0], "invalid bad")
    ]
    worker.load.assert_called_once()
    assert worker.load.call_args.kwargs["tensor_parallel_size"] == 2
    assert (
        os.environ["CUDA_VISIBLE_DEVICES"] == "6,7"
        and os.environ["HF_HUB_OFFLINE"] == "1"
    )
    first, _, retry = worker.generate.call_args_list
    assert first.kwargs["sampling_params"][0].temperature == 0
    assert retry.kwargs["sampling_params"][0].seed == 43
    assert retry.kwargs["sampling_params"][0].max_tokens == OUTPUT_TOKENS


def test_no_input_or_output_truncation(worker):
    worker.generate.return_value = [reply("same", "length")]
    long, exact, invalid = worker.model.generate([job("数" * 25), job("数" * 24), {}])
    assert "上下文" in long["error"] and long["attempts"] == 0
    assert (
        "截断" in exact["error"] and exact["attempts"] == 1 and exact["raw"] == "same"
    )
    assert invalid == {"error": "无可比文本", "raw": "", "attempts": 0}
    worker.generate.assert_called_once()
    assert len(worker.generate.call_args.args[0][0]["prompt_token_ids"]) == 32


def test_retry_prompt_can_exceed_limit(worker):
    worker.generate.return_value = [reply("bad")]
    (result,) = worker.model.generate([job("x" * 20)])
    assert (
        "上下文" in result["error"]
        and result["raw"] == "bad"
        and result["attempts"] == 1
    )
    worker.generate.assert_called_once()


def test_exhausted_retries_have_bounded_diagnostics(worker):
    worker.generate.side_effect = [[reply("")], [reply("末" * 5000)]]
    (result,) = worker.model.generate([job()])
    assert result == {
        "error": ("invalid " + "末" * 5000)[:512],
        "raw": "末" * 4096,
        "attempts": 2,
    }


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("offline"),
        [],
        [reply("same", "abort")],
        [SimpleNamespace(outputs=[])],
    ],
)
def test_engine_errors_propagate(worker, failure):
    worker.generate.side_effect = [failure]
    with pytest.raises(RuntimeError):
        worker.model.generate([job()])
    worker.generate.assert_called_once()
