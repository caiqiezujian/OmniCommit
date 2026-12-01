"""Submit synchronous Fourth meeting turns to one official vLLM AsyncLLM."""
import asyncio
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import math
import threading
import time
from uuid import uuid4


_turn_decodes = ContextVar("fourth_http_turn_decodes", default=None)


@contextmanager
def capture_decode_timings(enabled=True):
    """Collect only this meeting worker's calls, including forced/retried decodes."""
    calls = []
    token = _turn_decodes.set(calls if enabled else None)
    try:
        yield calls
    finally:
        _turn_decodes.reset(token)


def _ms_since(start):
    return round((time.perf_counter() - start) * 1000, 1)


def _native_durations(metrics):
    """vLLM V1 core monotonic timestamps, in the same order as its finished-request stats."""
    fields = {}
    for label, start_attr, end_attr in (
            ("vLLM排队_ms", "queued_ts", "scheduled_ts"),
            ("调度至首token_ms", "scheduled_ts", "first_token_ts"),
            ("首至末token_ms", "first_token_ts", "last_token_ts")):
        start = getattr(metrics, start_attr, 0.)
        end = getattr(metrics, end_attr, 0.)
        if (isinstance(start, (float, int)) and isinstance(end, (float, int))
                and 0 < start <= end and math.isfinite(end)):
            fields[label] = round((end - start) * 1000, 1)
    return fields


class HttpVLLMWorker:
    """Own AsyncLLM and all its streams on one persistent asyncio event loop."""

    scheduling_mode = "async_llm"

    def __init__(self, backend_factory, *, max_batch_size=4, batch_wait_ms=2.0):
        if type(max_batch_size) is not int or max_batch_size < 1:
            raise ValueError("max_batch_size must be a positive integer")
        if not math.isfinite(batch_wait_ms) or batch_wait_ms < 0:
            raise ValueError("batch_wait_ms must be nonnegative and finite")
        self.max_batch_size = max_batch_size
        self.batch_wait_ms = 0.0  # AsyncLLM schedules arrivals immediately.
        self._lock = threading.Lock()
        self._closed = False
        self._submitted = self._in_flight = self._peak = 0
        started = Future()
        self._thread = threading.Thread(target=self._run, args=(backend_factory, started),
                                        name="fourth-http-async-llm", daemon=True)
        self._thread.start()
        started.result()

    def _run(self, factory, started):
        try:
            asyncio.run(self._serve(factory, started))
        except BaseException as exc:
            if not started.done():
                started.set_exception(exc)
            else:
                logging.getLogger(__name__).exception("Fourth AsyncLLM worker stopped")
        finally:
            with self._lock:
                self._closed = True

    async def _serve(self, factory, started):
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        self._tasks = set()
        self._backend = backend = factory()
        try:
            self.backend_name = type(backend).__name__
            self.max_new_tokens = getattr(backend, "max_new_tokens", None)
            self.max_context_tokens = getattr(backend, "max_context_tokens", None)
            self.max_audio_turns = getattr(backend, "max_audio_turns", None)
            self.allowed_tokens = getattr(backend, "allowed_tokens", None)
            self.enable_prefix_caching = getattr(backend, "enable_prefix_caching", False)
            started.set_result(None)
            await self._stop.wait()
        finally:
            with self._lock:
                self._closed = True
            tasks = list(self._tasks)
            for task in tasks:
                task.cancel()
            try:
                await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                backend.llm.shutdown()

    async def _generate(self, messages, audios, prefix, timing, submitted):
        backend = self._backend
        task = asyncio.current_task()
        self._tasks.add(task)
        phase = "提示准备_ms"
        started = time.perf_counter()
        if timing is not None:
            timing["主机投递等待_ms"] = round((started - submitted) * 1000, 1)
        try:
            if self._closed:
                raise RuntimeError("Model worker is closed")
            prompt, decode = backend.prepare_decode(messages, audios, prefix)
            request_id = uuid4().hex
            final = None
            if timing is not None:
                timing[phase] = _ms_since(started)
            phase, started = "引擎等待及生成_ms", time.perf_counter()
            async for output in backend.llm.generate(prompt, backend.sampling, request_id):
                if output.finished:
                    if output.request_id != request_id:
                        raise RuntimeError("AsyncLLM returned a different request ID")
                    final = output
            if final is None:
                raise RuntimeError(f"vLLM request {request_id} ended without a final reply")
            if timing is not None:
                timing[phase] = _ms_since(started)
                timing.update(_native_durations(getattr(final, "metrics", None)))
                if final.outputs:
                    completion = final.outputs[0]
                    timing["生成token"] = len(completion.token_ids)
                    timing["结束原因"] = completion.finish_reason
                if final.prompt_token_ids is not None:
                    timing["输入token"] = len(final.prompt_token_ids)
                if getattr(final, "num_cached_tokens", None) is not None:
                    timing["命中缓存token"] = final.num_cached_tokens
            phase, started = "输出解析_ms", time.perf_counter()
            return decode(final)
        except asyncio.CancelledError as exc:
            raise RuntimeError("AsyncLLM request was cancelled during shutdown") from exc
        except Exception as exc:
            if isinstance(exc, getattr(backend, "engine_dead_error", ())) or backend.llm.errored:
                self._request_stop()
            raise
        finally:
            if timing is not None:
                timing[phase] = _ms_since(started)
            self._tasks.discard(task)

    def _submit(self, messages, audios, prefix):
        calls = _turn_decodes.get()
        timing = None
        with self._lock:
            if self._closed or self._backend.llm.errored:
                raise RuntimeError("Model worker is closed or unavailable")
            if calls is not None:
                timing = {"方式": "预填DIRECT" if prefix else "普通", "在途解码数": self._in_flight + 1}
                calls.append(timing)
            coro = self._generate(messages, audios, prefix, timing, time.perf_counter())
            future = asyncio.run_coroutine_threadsafe(coro, self._loop)
            self._submitted += 1
            self._in_flight += 1
            self._peak = max(self._in_flight, self._peak)
        try:
            return future.result()
        finally:
            with self._lock:
                self._in_flight -= 1

    def generate(self, messages, audios):
        return self._submit(messages, audios, "")

    def generate_with_prefix(self, messages, audios, prefix):
        if not prefix:
            raise ValueError("An assistant prefix is required")
        return self._submit(messages, audios, prefix)

    @property
    def ready(self):
        with self._lock:
            return not self._closed and not self._backend.llm.errored

    def stats(self):
        """Count host calls, including decodes waiting inside vLLM for a slot."""
        with self._lock:
            return {"submitted_decodes": self._submitted, "in_flight_decodes": self._in_flight,
                    "peak_in_flight_decodes": self._peak}

    def _request_stop(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._loop.call_soon_threadsafe(self._stop.set)

    def close(self):
        self._request_stop()
        self._thread.join()
