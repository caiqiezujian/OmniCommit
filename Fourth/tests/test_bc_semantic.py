import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc_realign.semantic import Segmenter


def job(parts, ms=500, gaps=None, lang="zh"):
    words, t = [], 100
    for i, part in enumerate(parts, 1):
        words.append(dict(text=part, start_ms=t, end_ms=t + ms))
        t += ms + (gaps or {}).get(i, 0)
    return dict(lang=lang, text="".join(parts), words=words)


def test_short_jobs_keep_text_skip_model_and_split_only_sentences():
    jobs = [job([" 早，", "上", "好。", "拜！ "]), job(["Dr. ", "Lee, ", "hello."], lang="en"),
            job(["茶？」 ", "水。"]), job(["我，", "你。"], gaps={1: 1000})]
    before = copy.deepcopy(jobs)
    assert Segmenter("missing").split_many(jobs) == [[3, 4], [3], [1, 2], [2]]
    assert jobs == before


def test_rules_use_pauses_clauses_and_global_balance():
    jobs = [job("甲乙丙丁戊己", gaps={2: 400}), job(["甲", "乙，", "丙", "丁", "戊", "己"]),
            job("甲乙丙丁戊己庚辛"), job("甲乙", ms=250, gaps={1: 2001})]
    assert Segmenter(None).split_many(jobs) == [[2, 6], [2, 6], [4, 8], [1, 2]]


def test_exact_duration_limits_and_local_model_check(tmp_path):
    segmenter = Segmenter(str(tmp_path))
    assert segmenter.split_many([job("甲乙", ms=1000), job(["Word."], ms=3000)]) == [[2], [1]]
    with pytest.raises(ValueError, match="config.json"):
        segmenter.split_many([job("甲乙", ms=1001)])


@pytest.mark.parametrize("parts", [
    ["3.", "14%"], ["١٬", "٠٠٠"], ["12", ",", "345.6"], ["1 ", "000 ", "000"], ["Qwen", "3.", "8-27B"],
    ["A_", "9"], ["二十", "三"], ["ก", "้"], ["เ", "ร", "า"], ["cafe", "\u0301"],
])
def test_rules_never_cut_protected_units(parts):
    source = job(["先", *parts, "后"], ms=950)
    assert Segmenter(None).split_many([source]) == [[1, len(parts) + 1, len(parts) + 2]]


def test_impossible_or_invalid_jobs_return_errors_without_affecting_neighbors():
    mismatch = dict(job("甲乙"), text="甲")
    overlap = job("甲乙", gaps={1: -1})
    jobs = [job(["word"], ms=3001), job(["2.", "34"], ms=1550), mismatch, overlap, job("甲")]
    output = Segmenter(None).split_many(jobs)
    assert all(isinstance(error, ValueError) for error in output[:4])
    assert "3000" in str(output[1])
    assert output[4] == [1]


@pytest.fixture
def backend(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text("{}")
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "VLLM_NO_USAGE_STATS", "VLLM_WORKER_MULTIPROC_METHOD"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    state = SimpleNamespace(models=[], requests=[], batches=[], replies=[])

    class LLM:
        def __init__(self, **kwargs):
            state.models.append(kwargs)

        def get_tokenizer(self):
            return self

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
            assert tokenize and add_generation_prompt and not enable_thinking
            payload = json.loads(messages[1]["content"])
            state.requests.append(payload)
            return {"input_ids": [[1] * (8192 if payload["lang"] == "oversize" else 3)]}

        def generate(self, prompts, *, sampling_params, use_tqdm):
            assert len(prompts) == len(sampling_params)
            assert all(p == {"prompt_token_ids": [1, 1, 1]} for p in prompts)
            assert all(s.temperature == 0 and s.max_tokens > 0 for s in sampling_params)
            state.batches.append(len(prompts))
            replies = state.replies[:len(prompts)]
            del state.replies[:len(prompts)]
            return [SimpleNamespace(outputs=[SimpleNamespace(text=r, finish_reason="stop" if r else "length")])
                    for r in replies]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=LLM, SamplingParams=SimpleNamespace))
    return state, Segmenter(str(tmp_path), tp=2, batch_size=2)


def test_qwen_batched_in_order_keeps_original_indices_and_reuses_engine(backend):
    state, segmenter = backend
    source = job(["试 ", "A-", "1 ", "今天", "下午 ", "开会。"])
    state.replies = ["[3,6]", "[1,4,6]", "[3,5,6]", "[3,6]"]
    assert segmenter.split_many([source, job("好"), source, source]) == [[3, 6], [1], [1, 4, 6], [3, 5, 6]]
    assert segmenter.split_many([source]) == [[3, 6]]
    assert state.batches == [2, 1, 1]
    assert len(state.models) == 1 and state.models[0]["tensor_parallel_size"] == 2
    units = state.requests[0]["units"]
    assert units[1] == [3, 600, 1600, "A-1 "]
    assert "".join(row[3] for row in units) == source["text"]


def test_model_invalid_answers_never_trigger_rules_fallback(backend):
    state, segmenter = backend
    source = job(["试 ", "A-", "1 ", "一下。", "现在", "开始。"], ms=600)
    state.replies = ["rewritten", "", "[true,4,6]", "[2,4,6]", "[4,4,6]", "[4,3,6]", "[3,6]",
                     "[4]", "[4,7]", "[4.0,6]", "[4,6]"]
    results = segmenter.split_many([source] * len(state.replies))
    assert all(isinstance(r, ValueError) for r in results[:-1])
    assert results[-1] == [4, 6]
    state.replies = ["[6]"]
    too_long, overflow = segmenter.split_many([job("甲乙丙丁戊己", ms=550), dict(source, lang="oversize")])
    assert "3000" in str(too_long) and "context" in str(overflow)
    with pytest.raises(RuntimeError, match="number of responses"):
        segmenter.split_many([source])
