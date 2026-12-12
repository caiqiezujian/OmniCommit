"""Cross-meeting batching with the real Fourth prompt/decoder path and a fake engine."""
import asyncio
import json
from concurrent.futures import Future, ThreadPoolExecutor
from enum import IntEnum
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnicommit_asr.batch_backend import BatchBackend
from omnicommit_asr.http_vllm import HttpVLLMWorker, _native_durations
from omnicommit_asr.runtime.streaming import ContextBudgetError, GenerationTruncated
from omnicommit_asr.runtime.vllm_backend import VLLMBackend


DIRECT = "<|DIRECT|>"
MESSAGES = [{"role": "user", "content": "<audio>"}]


class OutputKind(IntEnum):
    CUMULATIVE = 0
    FINAL_ONLY = 2


def engine_fixture():
    backend = VLLMBackend.__new__(VLLMBackend)
    backend.allowed_tokens = {DIRECT, "<|WAIT|>"}
    backend.max_audio_turns = 1
    backend.max_audio_seconds = 1
    backend.max_context_tokens, backend.max_new_tokens = 16, 3
    backend.TokensPrompt = dict
    backend.stop_ids = [99]
    backend.sampling = SimpleNamespace(output_kind=OutputKind.FINAL_ONLY, max_tokens=3)
    backend.tokenizer = SimpleNamespace(
        apply_chat_template=lambda *a, **kwargs: "assistant",
        encode=lambda text, **kwargs: [0, 1] if text.endswith(DIRECT) else [0],
        decode=lambda ids, **kwargs: str(ids[0]),
    )
    backend.audio_counter = SimpleNamespace(count=lambda *args: (1, False))
    batches = []

    def generate(requests, params, **kwargs):
        batches.append(requests)
        outputs = []
        for req in requests:
            token = int(req["multi_modal_data"]["audio"][0][0])
            completion = (SimpleNamespace(token_ids=[token] * backend.max_new_tokens, finish_reason="length")
                          if token == 4 else SimpleNamespace(token_ids=[token, 99], finish_reason="stop"))
            outputs.append(SimpleNamespace(prompt_token_ids=req["prompt_token_ids"]+[2],
                                           outputs=[completion], num_cached_tokens=token))
        return outputs

    backend.llm = SimpleNamespace(generate=generate)
    return backend, batches


def test_vllm_validates_each_prompt_and_maps_plain_and_prefill_results_in_order():
    backend, batches = engine_fixture()
    replies = backend.generate_batch([
        (MESSAGES, [np.array([1])], ""),
        (MESSAGES, [], ""),
        (MESSAGES, [np.array([2])], DIRECT),
        (MESSAGES, [np.zeros(16001)], ""),
        (MESSAGES, [np.array([4])], ""),
        (MESSAGES, [np.array([5])], "<invalid>"),
    ])
    batch, = batches
    assert len(batch) == backend.last_batch_size == 3
    assert replies[0] == {"text": "1", "prompt_tokens": 2, "num_cached_tokens": 1}
    assert isinstance(replies[1], ValueError)
    assert replies[2] == {"text": DIRECT + "2", "prompt_tokens": 3, "num_cached_tokens": 2}
    assert isinstance(replies[3], ContextBudgetError)
    assert isinstance(replies[4], GenerationTruncated) and "truncated" in str(replies[4])
    assert replies[4].as_dict() == {"backend": "vLLM", "generated_tokens": 3, "prompt_tokens": 2,
                                    "max_new_tokens": 3, "max_context_tokens": 16}
    assert isinstance(replies[5], ValueError)


def test_overlapping_meetings_use_one_native_generate_with_correct_return_values():
    backend, batches = engine_fixture()
    adapter = BatchBackend(lambda: backend, max_batch_size=4, batch_wait_ms=250)
    barrier = threading.Barrier(4)

    def send(n):
        barrier.wait(timeout=3)
        audio = [np.array([n])]
        return (adapter.generate_with_prefix(MESSAGES, audio, DIRECT) if n % 2 else
                adapter.generate(MESSAGES, audio))

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            actual = [r["text"] for r in pool.map(send, range(4))]
        assert actual == ["0", DIRECT+"1", "2", DIRECT+"3"]
        assert list(map(len, batches)) == [4]
        assert adapter.stats() == {"model_batches": 1, "largest_batch": 4, "queued_decodes": 0}
    finally:
        adapter.close()
    with pytest.raises(RuntimeError, match="closed"):
        adapter.generate([], [])


def test_serial_fallback_creates_decodes_and_closes_on_the_same_owner_thread():
    owner = []

    class Single:
        def __init__(self):
            owner.append(threading.get_ident())

        def generate(self, messages, audios):
            owner.append(threading.get_ident())
            return "plain"

        def generate_with_prefix(self, messages, audios, prefix):
            owner.append(threading.get_ident())
            return prefix+"!"

        def close(self):
            owner.append(threading.get_ident())

    adapter = BatchBackend(Single, max_batch_size=8, batch_wait_ms=500)
    try:
        assert adapter.max_batch_size == 1 and adapter.batch_wait_ms == 0
        assert adapter.generate([], []) == "plain"
        assert adapter.generate_with_prefix([], [], DIRECT) == DIRECT+"!"
    finally:
        adapter.close()
    assert len(owner) == 4 and len(set(owner)) == 1 and owner[0] != threading.get_ident()


class DeadCore(Exception):
    pass


class AsyncEngineFixture:
    """An AsyncLLM with two simulated decoding slots and caller-controlled completions."""

    def __init__(self):
        self.entered = {}
        self.gates = {}
        self.request_ids = set()
        self.errored = False
        self.shutdown_count = 0
        self.backend = None
        self.completions = {}

    def build(self):
        self.loop = asyncio.get_running_loop()
        self.slots = asyncio.Semaphore(2)
        self.backend, _ = engine_fixture()
        self.backend.llm = self
        self.backend.engine_dead_error = DeadCore
        self.backend.enforce_eager = False
        self.backend.cudagraph_mode = "FULL_AND_PIECEWISE"
        self.backend.max_batch_size = 2
        self.backend.max_audio_turns = 6
        texts = {0: "<|WAIT|>", 1: DIRECT + "long reply", 2: DIRECT + "new meeting", 3: "continuation"}
        self.backend.tokenizer.decode = lambda ids, **kwargs: texts[ids[0]]
        return self.backend

    def hold(self, marker):
        started, finish = threading.Event(), Future()
        self.gates[marker] = (started, finish)
        return started, finish

    async def generate(self, prompt, sampling_params, request_id):
        assert asyncio.get_running_loop() is self.loop
        assert request_id not in self.request_ids
        assert sampling_params.output_kind == OutputKind.CUMULATIVE
        assert self.backend.sampling.output_kind == OutputKind.FINAL_ONLY
        self.request_ids.add(request_id)
        waves = prompt["multi_modal_data"]["audio"]
        marker = round(float(waves[-1][0]) * 32768)
        if marker in self.entered:
            self.entered[marker].set()
        async with self.slots:
            gate = self.gates.get((marker, len(waves)), self.gates.get(marker))
            if gate:
                started, finish = gate
                started.set()
                await asyncio.wrap_future(finish)
            if marker == 5:
                return  # Stream ended without a RequestOutput.
            if marker == 6:
                self.errored = True
                raise DeadCore("model process exited")
            if marker == 7:
                raise ValueError("bad prompt")
            completion = SimpleNamespace(token_ids=[marker, 99], finish_reason="length" if marker == 4 else "stop")
            completion = self.completions.get((marker, len(waves)), self.completions.get(marker, completion))
            yield SimpleNamespace(request_id=request_id, finished=True, outputs=[completion],
                                  prompt_token_ids=prompt["prompt_token_ids"] + [2] * len(waves),
                                  num_cached_tokens=0, metrics=SimpleNamespace(
                                      queued_ts=1., scheduled_ts=1.002, first_token_ts=1.003, last_token_ts=1.003))

    def shutdown(self):
        assert asyncio.get_running_loop() is self.loop
        self.shutdown_count += 1


def test_http_newcomer_can_finish_before_long_reply_with_async_vllm(tmp_path):
    from fastapi.testclient import TestClient
    from omnicommit_asr.http_service import create_app
    from omnicommit_asr.service_session import ASRStreamOptions

    engine = AsyncEngineFixture()
    long_started, finish_long = engine.hold(1)
    short_started, finish_short = engine.hold(0)
    engine.entered[2] = threading.Event()
    app = create_app(lambda: HttpVLLMWorker(engine.build, max_batch_size=2, batch_wait_ms=25),
                     ASRStreamOptions(enable_recovery=False, chunk_seconds=1), debug_dir=tmp_path,
                     event_log_mode="detailed")
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=3) as callers:
        def post(meeting, *markers):
            pcm = b"".join(np.full(16000, marker, dtype="<i2").tobytes() for marker in markers)
            return client.post(f"/v1/meetings/{meeting}/chunks", headers={"Content-Type": "audio/pcm"},
                               content=pcm)

        long = callers.submit(post, "B", 1)
        try:
            assert long_started.wait(3)
            short = callers.submit(post, "A", 0)
            assert short_started.wait(3)
            newcomer = callers.submit(post, "C", 2)
            assert engine.entered[2].wait(3), "vLLM must see the third request even while its slots are occupied"
            health = client.get("/health").json()
            assert health["scheduling_mode"] == "async_llm" and health["batch_wait_ms"] == 0
            assert health["enforce_eager"] is False and health["cudagraph_mode"] == "FULL_AND_PIECEWISE"
            assert health["batch_stats"]["in_flight_decodes"] == 3
            assert post("B", 2).status_code == 409
            finish_short.set_result(None)
            for future, expected in [(short, ""), (newcomer, "new meeting")]:
                response = future.result(timeout=3)
                assert response.status_code == 200 and response.json() == {"src": expected}
            response = callers.submit(post, "C", 2).result(timeout=3)
            assert response.status_code == 200 and response.json() == {"src": "new meeting"}
            assert not long.done()
        finally:
            if not finish_short.done():
                finish_short.set_result(None)
            finish_long.set_result(None)
        assert long.result(timeout=3).json() == {"src": "long reply"}
    assert engine.shutdown_count == 1
    for meeting, active in (("B", 1), ("A", 2), ("C", 3)):
        path, = (tmp_path / meeting).rglob("events.jsonl")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        first = next(r for r in rows if r["事件"] == "逐轮")
        assert first["本轮耗时_ms"] >= 0
        assert {"解码明细", "全零音频", "音量RMS_dBFS"}.isdisjoint(first)
        traces = [json.loads(line) for line in path.with_name("trace.jsonl").read_text(encoding="utf-8").splitlines()]
        details = next(r["decodes"] for r in traces if r["event"] == "turn_finished")
        call, = details
        assert call["在途解码数"] == active
        assert call["生成token"] == 2 and call["命中缓存token"] == 0
        assert (call["vLLM排队_ms"], call["调度至首token_ms"], call["首至末token_ms"]) == (2, 1, 0)
        assert all(call[k] >= 0 for k in ("主机投递等待_ms", "提示准备_ms", "引擎等待及生成_ms", "输出解析_ms"))
        summary, = first["实际模型调用"]
        assert summary["方式"] == "当前分块首解"
        for field in ("在途解码数", "提示准备_ms", "引擎等待及生成_ms", "vLLM排队_ms", "调度至首token_ms",
                      "首至末token_ms", "生成token", "输入token", "命中缓存token"):
            assert summary[field] == call[field]


def test_http_length_event_precedes_blocked_retry_and_keeps_candidate_out_of_transcript(tmp_path):
    from fastapi.testclient import TestClient
    from omnicommit_asr.http_service import create_app
    from omnicommit_asr.service_session import ASRStreamOptions

    text = DIRECT + "new meeting" * 24 + "\n<|SPK_CHANGE|>not-transcribed"
    engine = AsyncEngineFixture()
    engine.completions[4, 3] = SimpleNamespace(text=text, token_ids=[4] * 256, finish_reason="length")
    engine.completions[4, 2] = SimpleNamespace(text="<|WAIT|>", token_ids=[0], finish_reason="stop")
    retry_started, finish_retry = engine.hold((4, 2))
    prompts = []

    def build():
        backend = engine.build()
        backend.max_context_tokens, backend.max_new_tokens = 1024, 256
        backend.sampling = SimpleNamespace(stop_token_ids=[0, 99], max_tokens=256, output_kind=OutputKind.FINAL_ONLY)

        def render(messages, **kwargs):
            prompts.append(messages)
            return "assistant"

        backend.tokenizer.apply_chat_template = render
        return backend

    app = create_app(lambda: HttpVLLMWorker(build, max_batch_size=2),
                     ASRStreamOptions(chunk_seconds=1, enable_recovery=False, context_policy="window"),
                     debug_dir=tmp_path)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as callers:
        def post(meeting, marker):
            pcm = np.full(16000, marker, dtype="<i2").tobytes()
            return client.post(f"/v1/meetings/{meeting}/chunks", headers={"Content-Type": "audio/pcm"},
                               content=pcm)

        assert post("A", 1).json() == {"src": "long reply"}
        assert post("A", 2).json() == {"src": "new meeting"}
        path, = (tmp_path / "A").rglob("events.jsonl")

        def rows():
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

        request = callers.submit(post, "A", 4)
        try:
            assert retry_started.wait(3)
            capped, = [row for row in rows() if row["事件"] == "解码触顶"]
            assert capped["轮"] == 3 and capped["包"] == 3
            assert capped["第几次推理"] == 1
            assert capped["当前音频_s"] == [2, 3] and capped["历史范围_s"] == [0, 2]
            assert capped["未提交的完整候选"] == text and capped["生成token"] == 256
            assert capped["说话人切换"] == {"未提交候选中的标记数": 1}
            assert capped["耗时_ms"] >= 0
            assert capped["最近历史输出"][-1] == {"轮": 2, "文本": DIRECT + "new meeting"}
            assert capped["历史匹配"]["轮"] == 2 and capped["历史匹配"]["次数"] == 24
            assert capped["连续重复"]["次数"] == 24 and capped["连续重复"]["起始字符"] == len(DIRECT)
            assert not any(row["事件"] == "逐轮" and row["轮"] == 3 for row in rows())
            assert post("A", 1).status_code == 409
            assert callers.submit(post, "B", 1).result(timeout=3).json() == {"src": "long reply"}
            assert not request.done()
        finally:
            finish_retry.set_result(None)
        response = request.result(timeout=3)
        assert response.status_code == 200 and response.json() == {"src": ""}
        assert response.headers["X-Request-ID"] == capped["请求号"]
        final, = [row for row in rows() if row["事件"] == "逐轮" and row["轮"] == 3]
        assert final["动作"] == "WAIT"
        assert final["重试"]["动作"] == "WAIT" and final["重试"]["历史范围_s"] == [1, 2]
        assert final["重试"]["耗时_ms"] >= 0
        first, retry = final["实际模型调用"]
        assert (first["方式"], first["生成token"], first["输入token"]) == ("当前分块首解", 256, 4)
        assert (retry["方式"], retry["生成token"], retry["输入token"]) == ("缩短前置音频重试", 1, 3)
        assert retry["vLLM排队_ms"] == 2 and retry["命中缓存token"] == 0
        assert not path.with_name("trace.jsonl").exists()
        assert post("A", 2).json() == {"src": "new meeting"}
        history = [part["text"] for msg in prompts[-1] if msg["role"] == "assistant" for part in msg["content"]]
        assert history == [DIRECT + "new meeting", "<|WAIT|>"]
        assert all("not-transcribed" not in json.dumps(r) for r in rows() if r["事件"] != "解码触顶")


def wave(marker):
    return [np.array([marker / 32768], dtype=np.float32)]


def test_engine_timing_omits_unavailable_stamps_and_keeps_real_zero_duration():
    assert _native_durations(None) == {}
    stats = SimpleNamespace(queued_ts=0, scheduled_ts=None, first_token_ts=7., last_token_ts=7.)
    assert _native_durations(stats) == {"首至末token_ms": 0.}
    stats.scheduled_ts, stats.last_token_ts = 12., float("nan")
    assert _native_durations(stats) == {}


def test_readable_timing_does_not_guess_missing_metrics_or_mismatch_retries():
    from omnicommit_asr.http_debug import TurnJournal

    journal = TurnJournal(None, None, 1, [0, 1])
    journal.calls.append({"方式": "当前分块首解"})
    partial = [{"生成token": 1, "命中缓存token": 0, "方式": "普通"}]
    assert journal.calls_with_timings(partial) == [{"方式": "当前分块首解", "生成token": 1, "命中缓存token": 0}]
    journal.calls.append({"方式": "连续WAIT复核"})
    assert journal.calls_with_timings(partial) == [{"方式": "当前分块首解"}, {"方式": "连续WAIT复核"}]


def test_async_request_failures_are_isolated_and_prefill_is_supported():
    engine = AsyncEngineFixture()
    started, finish = engine.hold(1)
    worker = HttpVLLMWorker(engine.build, max_batch_size=2)
    try:
        with ThreadPoolExecutor(max_workers=1) as caller:
            long = caller.submit(worker.generate, MESSAGES, wave(1))
            try:
                assert started.wait(3)
                with pytest.raises(ValueError, match="bad prompt"):
                    worker.generate(MESSAGES, wave(7))
                with pytest.raises(GenerationTruncated):
                    worker.generate(MESSAGES, wave(4))
                with pytest.raises(RuntimeError, match="final"):
                    worker.generate(MESSAGES, wave(5))
                with pytest.raises(ValueError, match="Forced decoding"):
                    worker.generate_with_prefix(MESSAGES, wave(3), "invalid")
                assert worker.generate_with_prefix(MESSAGES, wave(3), DIRECT) == {
                    "text": DIRECT + "continuation", "prompt_tokens": 3, "num_cached_tokens": 0}
                assert not long.done() and worker.ready
            finally:
                finish.set_result(None)
            assert long.result(timeout=3)["text"] == DIRECT + "long reply"
    finally:
        worker.close()
    assert engine.shutdown_count == 1


@pytest.mark.parametrize("stop", ["close", "engine_death"])
def test_worker_releases_all_waiters_and_rejects_later_requests_on_stop(stop):
    engine = AsyncEngineFixture()
    started, finish = engine.hold(1)
    worker = HttpVLLMWorker(engine.build, max_batch_size=2)
    with ThreadPoolExecutor(max_workers=2) as callers:
        waiting = callers.submit(worker.generate, MESSAGES, wave(1))
        try:
            assert started.wait(3)
            if stop == "close":
                callers.submit(worker.close).result(timeout=3)
            else:
                with pytest.raises((DeadCore, RuntimeError)):
                    callers.submit(worker.generate, MESSAGES, wave(6)).result(timeout=3)
            with pytest.raises((RuntimeError, DeadCore)):
                waiting.result(timeout=3)
            assert not worker.ready
            with pytest.raises(RuntimeError):
                worker.generate(MESSAGES, wave(2))
        finally:
            if not finish.done():
                finish.set_result(None)
            worker.close()
    assert engine.shutdown_count == 1


@pytest.mark.parametrize("forced", [False, True])
def test_loop_is_cancelled_midstream_only_for_the_offending_meeting(forced):
    engine = AsyncEngineFixture()
    active, release = threading.Event(), Future()
    aborted = []
    budgets = []

    def build():
        backend = engine.build()
        backend.max_new_tokens = 128
        backend.max_context_tokens = 1024

        async def generate(prompt, sampling, request_id):
            marker = round(float(prompt["multi_modal_data"]["audio"][0][0]) * 32768)
            budgets.append((marker, sampling.max_tokens, sampling.output_kind))
            words = ([DIRECT + "hello"] if marker == 1 else
                     ["我说过" + "对的把，" * n for n in range(1, 11)])
            if marker == 1:
                active.set()
                await asyncio.wrap_future(release)
            try:
                for step, text in enumerate(words, 1):
                    finished = marker == 1
                    if marker == 2 and not forced:
                        text = DIRECT + text
                    yield SimpleNamespace(
                        request_id=request_id, finished=finished, prompt_token_ids=prompt["prompt_token_ids"] + [2],
                        num_cached_tokens=1, outputs=[
                            SimpleNamespace(text=text, token_ids=[1] * step,
                                            finish_reason="stop" if finished else None)])
                if marker == 2:
                    pytest.fail("worker requested further tokens after a looping suffix")
            except GeneratorExit:
                # v0.11.1 AsyncLLM.generate awaits abort(request_id) here.
                aborted.append(marker)
                raise

        engine.generate = generate
        return backend

    worker = HttpVLLMWorker(build, forced_max_new_tokens=64)
    try:
        with ThreadPoolExecutor(max_workers=2) as callers:
            good = callers.submit(worker.generate, MESSAGES, wave(1))
            try:
                assert active.wait(3)
                if forced:
                    stopped = worker.generate_with_prefix(MESSAGES, wave(2), DIRECT)
                else:
                    stopped = worker.generate(MESSAGES, wave(2))
                assert stopped["text"] == "<|WAIT|>" and stopped["early_stop"]["unit"] == "对的把"
                assert stopped["early_stop"]["repeats"] == stopped["early_stop"]["generated_tokens"] == 10
                assert stopped["early_stop"]["engine_finish_reason"] is None
                assert stopped["early_stop"].get("prefix", "") == (DIRECT if forced else "")
                assert stopped["early_stop"]["max_new_tokens"] == (64 if forced else 128)
                assert aborted == [2] and not good.done() and worker.ready
            finally:
                release.set_result(None)
            assert good.result(3)["text"] == DIRECT + "long reply"
        assert budgets == [(1, 128, OutputKind.CUMULATIVE),
                           (2, 64 if forced else 128, OutputKind.CUMULATIVE)]
    finally:
        worker.close()


@pytest.mark.parametrize("reason", ["stop", "length"])
def test_coalesced_final_loop_is_suppressed_but_final_reason_is_preserved(reason):
    engine = AsyncEngineFixture()
    candidate = DIRECT + "我先可能" + "先" * 10
    def build():
        backend = engine.build()
        backend.tokenizer.decode = lambda *args, **kwargs: candidate
        return backend
    engine.completions[2] = SimpleNamespace(token_ids=[3, 2, 1], text=candidate, finish_reason=reason)
    worker = HttpVLLMWorker(build)
    try:
        result = worker.generate(MESSAGES, wave(2))
        assert result["text"] == "<|WAIT|>"
        assert result["early_stop"]["unit"] == "先" and result["early_stop"]["engine_finish_reason"] == reason
    finally:
        worker.close()


def test_guard_disabled_keeps_final_only_sampling_and_forced_limit():
    engine = AsyncEngineFixture()
    def build():
        backend = engine.build()
        backend.max_new_tokens = 128
        backend.max_context_tokens = 1024
        async def generate(prompt, sampling, request_id):
            assert sampling.output_kind == OutputKind.FINAL_ONLY and sampling.max_tokens == 32
            yield SimpleNamespace(request_id=request_id, finished=True, prompt_token_ids=prompt["prompt_token_ids"] + [2],
                                  outputs=[SimpleNamespace(token_ids=[1] * 32, text="对，" * 16, finish_reason="length")])
        engine.generate = generate
        return backend
    worker = HttpVLLMWorker(build, forced_max_new_tokens=32, repeat_early_stop_count=0)
    try:
        with pytest.raises(GenerationTruncated) as truncated:
            worker.generate_with_prefix(MESSAGES, wave(2), DIRECT)
        assert truncated.value.max_new_tokens == 32 and truncated.value.generated_tokens == 32
    finally:
        worker.close()


def test_per_request_cap_used_for_preflight_and_early_output_still_audits_multimodal_expansion():
    backend, _ = engine_fixture()
    backend.max_new_tokens, backend.max_context_tokens = 64, 66
    errors = []
    backend.audio_counter.disable = errors.append
    with pytest.raises(ContextBudgetError):
        backend.prepare_decode(MESSAGES, wave(1), DIRECT)
    _, decode = backend.prepare_decode(MESSAGES, wave(1), DIRECT, max_new_tokens=24)
    decode(SimpleNamespace(prompt_token_ids=[0, 1, 2]), audit_only=True)
    with pytest.raises(RuntimeError, match="Actual multimodal prompt expansion"):
        decode(SimpleNamespace(prompt_token_ids=[0]), audit_only=True)
    assert errors == ["actual expansion mismatch"]
