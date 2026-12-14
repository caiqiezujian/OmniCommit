"""Exercise Web token capture against vLLM-shaped final outputs without CUDA."""
from copy import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnicommit_asr.runtime.streaming import GenerationTruncated
from omnicommit_asr.runtime.vllm_backend import VLLMBackend
from omnicommit_asr.web_tokens import WebVLLMBackend


def make_backend(monkeypatch, completion, top_k=None, **fields):
    sampling = SimpleNamespace(temperature=0, logprobs=None, stop_token_ids=[9, 42])
    sampling.clone = lambda: copy(sampling)
    monkeypatch.setattr(VLLMBackend, "__init__", lambda self, _: setattr(self, "sampling", sampling))
    backend = WebVLLMBackend("model", token_logprobs=top_k)
    assert sampling.logprobs is None
    output = SimpleNamespace(outputs=[completion], prompt_token_ids=[8, 7], **fields)
    backend.llm = Mock(generate=Mock(return_value=[output]))
    backend._prepare_request = Mock(return_value=("request", 2))
    backend.max_context_tokens, backend.max_new_tokens = 128, 4
    backend.stop_ids = [9]
    pieces = {1: b"\xe4", 2: b"\xbd\xa0", 3: b"!", 4: b"?", 9: b"<|im_end|>", 42: b"<|WAIT|>"}
    backend.tokenizer = Mock()
    backend.tokenizer.decode.side_effect = lambda ids, **_: b"".join(pieces[i] for i in ids).decode(errors="replace")
    backend.tokenizer.convert_ids_to_tokens.side_effect = {1: "byte1", 2: "byte2"}.__getitem__
    return backend


def test_keeps_sampled_stop_and_split_pieces_without_changing_full_decode(monkeypatch):
    completion = SimpleNamespace(token_ids=[1, 2, 9], finish_reason="stop", stop_reason=9, text="你<|im_end|>")
    backend = make_backend(monkeypatch, completion, num_cached_tokens=0)
    result = backend.generate([], [])
    assert result["text"] == "你"
    assert backend.sampling.logprobs is None
    backend.llm.generate.assert_called_once_with(["request"], backend.sampling, use_tqdm=False)
    trace = result["decode_trace"]
    assert trace["raw_text"] == completion.text
    assert trace["stop_reason"] == 9
    assert trace["tokens"] == [{"id": 1, "text": "byte1"}, {"id": 2, "text": "byte2"},
                               {"id": 9, "text": "<|im_end|>"}]
    assert completion.token_ids == [1, 2, 9]
    assert trace["generated_tokens"] == 3 and trace["prompt_tokens"] == 2 and trace["num_cached_tokens"] == 0
    assert set(trace["timings_ms"]) == {"prepare", "generate"}


def test_logprobs_are_aligned_bounded_and_json_safe(monkeypatch):
    scores = {42: SimpleNamespace(logprob=-.2, rank=1), 3: SimpleNamespace(logprob=-4.),
              4: SimpleNamespace(logprob=-3.), 9: SimpleNamespace(logprob=-float("inf"))}
    completion = SimpleNamespace(token_ids=[42], finish_reason="stop", logprobs=[scores],
                                 cumulative_logprob=-.2)
    metrics = SimpleNamespace(queued_ts=1., scheduled_ts=1.1, first_token_ts=1.3, last_token_ts=1.3)
    backend = make_backend(monkeypatch, completion, 2, metrics=metrics)
    result = backend.generate([], [])
    assert result["text"] == "<|WAIT|>"
    assert backend.sampling.temperature == 0 and backend.sampling.stop_token_ids == [9, 42]
    assert backend.sampling.logprobs == 2
    trace = result["decode_trace"]
    assert trace["tokens"] == [{"id": 42, "text": "<|WAIT|>", "logprob": -.2, "rank": 1,
                                "top": [{"id": 42, "text": "<|WAIT|>", "logprob": -.2},
                                        {"id": 4, "text": "?", "logprob": -3.}]}]
    assert trace["cumulative_logprob"] == -.2
    assert trace["stop_reason"] is None and trace["num_cached_tokens"] is None
    assert trace["timings_ms"].items() >= {"queue": 100., "prefill": 200., "decode": 0.}.items()
    json.dumps(trace, allow_nan=False)


def test_capped_completion_keeps_trace_but_raises_original_error(monkeypatch):
    completion = SimpleNamespace(token_ids=[1, 2, 3, 3], finish_reason="length", text="你!!",
                                 logprobs=[{1: SimpleNamespace(logprob=float("nan"))}],
                                 cumulative_logprob=-float("inf"))
    backend = make_backend(monkeypatch, completion, 3, metrics=SimpleNamespace(queued_ts=float("nan")))
    with pytest.raises(GenerationTruncated) as caught:
        backend.generate([], [])
    backend.llm.generate.assert_called_once()
    assert caught.value.candidate_text == "你!!"
    trace = caught.value.decode_trace
    assert trace["finish_reason"] == "length" and trace["raw_text"] == "你!!"
    assert trace["generated_tokens"] == trace["max_new_tokens"] == 4
    assert [t["id"] for t in trace["tokens"]] == completion.token_ids
    assert "logprob" not in trace["tokens"][0] and "cumulative_logprob" not in trace
    json.dumps(trace, allow_nan=False)


def test_missing_optional_data_or_broken_piece_never_changes_reply(monkeypatch):
    completion = SimpleNamespace(token_ids=[3, 9], finish_reason="stop")
    backend = make_backend(monkeypatch, completion, 3)
    backend.tokenizer.decode.side_effect = ["!", ValueError("token"), ValueError("token")]
    result = backend.generate([], [])
    assert result["text"] == "!"
    assert result["decode_trace"]["tokens"] == [{"id": 3, "text": None}, {"id": 9, "text": None}]


def test_capped_trace_decodes_all_ids_if_engine_text_unavailable(monkeypatch):
    completion = SimpleNamespace(token_ids=[1, 2, 3, 4], finish_reason="length")
    backend = make_backend(monkeypatch, completion)
    with pytest.raises(GenerationTruncated) as caught:
        backend.generate([], [])
    assert caught.value.candidate_text is None  # original exception is unmodified
    assert caught.value.decode_trace["raw_text"] == "你!?"


@pytest.mark.parametrize("top_k", [None, 0, 5])
def test_same_request_and_reply_as_shared_backend(monkeypatch, top_k):
    completion = SimpleNamespace(token_ids=[3, 9], finish_reason="stop", text="!<|im_end|>")
    backend = make_backend(monkeypatch, completion, top_k, num_cached_tokens=1)
    messages, audios = [{"role": "user", "content": "<audio>"}], [[.1]]
    observed = backend.generate(messages, audios)
    backend._prepare_request.assert_called_once_with(messages, audios, "")
    backend.llm.generate.assert_called_once()
    request = backend.llm.generate.call_args
    observed.pop("decode_trace")
    backend._prepare_request.reset_mock()
    backend.llm.generate.reset_mock()
    assert observed == VLLMBackend._generate(backend, messages, audios, "")
    backend._prepare_request.assert_called_once_with(messages, audios, "")
    backend.llm.generate.assert_called_once()
    assert request == backend.llm.generate.call_args
