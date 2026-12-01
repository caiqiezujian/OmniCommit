"""Cross-meeting batching with the real Fourth prompt/decoder path and a fake engine."""
import asyncio
import json
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.batch_backend import BatchBackend
from fourth_asr.http_vllm import HttpVLLMWorker, _native_durations
from fourth_asr.runtime.streaming import ContextBudgetError, GenerationTruncated
from fourth_asr.runtime.vllm_backend import VLLMBackend


DIRECT = "<|DIRECT|>"
MESSAGES = [{"role": "user", "content": "<audio>"}]


def engine_fixture():
    backend = VLLMBackend.__new__(VLLMBackend)
    backend.allowed_tokens = {DIRECT, "<|WAIT|>"}
    backend.max_audio_turns = 1
    backend.max_audio_seconds = 1
    backend.max_context_tokens, backend.max_new_tokens = 16, 3
    backend.TokensPrompt = dict
    backend.stop_ids = [99]
    backend.sampling = object()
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

    def build(self):
        self.loop = asyncio.get_running_loop()
        self.slots = asyncio.Semaphore(2)
        self.backend, _ = engine_fixture()
        self.backend.llm = self
        self.backend.engine_dead_error = DeadCore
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
        assert request_id not in self.request_ids and sampling_params is self.backend.sampling
        self.request_ids.add(request_id)
        waves = prompt["multi_modal_data"]["audio"]
        marker = round(float(waves[-1][0]) * 32768)
        if marker in self.entered:
            self.entered[marker].set()
        async with self.slots:
            if marker in self.gates:
                started, finish = self.gates[marker]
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
            yield SimpleNamespace(request_id=request_id, finished=True, outputs=[completion],
                                  prompt_token_ids=prompt["prompt_token_ids"] + [2] * len(waves),
                                  num_cached_tokens=0, metrics=SimpleNamespace(
                                      queued_ts=1., scheduled_ts=1.002, first_token_ts=1.003, last_token_ts=1.003))

    def shutdown(self):
        assert asyncio.get_running_loop() is self.loop
        self.shutdown_count += 1


def test_http_newcomer_can_finish_before_long_reply_with_async_vllm(tmp_path):
    from fastapi.testclient import TestClient
    from fourth_asr.http_service import create_app
    from fourth_asr.service_session import FourthStreamOptions

    engine = AsyncEngineFixture()
    long_started, finish_long = engine.hold(1)
    short_started, finish_short = engine.hold(0)
    engine.entered[2] = threading.Event()
    app = create_app(lambda: HttpVLLMWorker(engine.build, max_batch_size=2, batch_wait_ms=25),
                     FourthStreamOptions(enable_recovery=False, chunk_seconds=1), debug_dir=tmp_path)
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
            assert health["batch_stats"]["in_flight_decodes"] == 3
            assert post("B", 2).status_code == 409
            finish_short.set_result(None)
            for future, expected in [(short, ""), (newcomer, "new meeting")]:
                response = future.result(timeout=3)
                assert response.status_code == 200 and response.json() == {"src": expected}
            response = callers.submit(post, "C", 2, 0).result(timeout=3)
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
        call, = first["解码明细"]
        assert call["在途解码数"] == active
        assert call["生成token"] == 2 and call["命中缓存token"] == 0
        assert (call["vLLM排队_ms"], call["调度至首token_ms"], call["首至末token_ms"]) == (2, 1, 0)
        assert all(call[k] >= 0 for k in ("主机投递等待_ms", "提示准备_ms", "引擎等待及生成_ms", "输出解析_ms"))


def wave(marker):
    return [np.array([marker / 32768], dtype=np.float32)]


def test_engine_timing_omits_unavailable_stamps_and_keeps_real_zero_duration():
    assert _native_durations(None) == {}
    stats = SimpleNamespace(queued_ts=0, scheduled_ts=None, first_token_ts=7., last_token_ts=7.)
    assert _native_durations(stats) == {"首至末token_ms": 0.}
    stats.scheduled_ts, stats.last_token_ts = 12., float("nan")
    assert _native_durations(stats) == {}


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
