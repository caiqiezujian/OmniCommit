"""Submit synchronous OmniCommit meeting turns to one official vLLM AsyncLLM."""
import asyncio
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
import logging
import math
import threading
import time
from uuid import uuid4

from .http_output_guard import DEFAULT_REPEAT_EARLY_STOP_COUNT, repeated_tail
from .protocol import WAIT
from .runtime.streaming import GenerationTruncated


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

    def __init__(self, backend_factory, *, max_batch_size=4, batch_wait_ms=2.0,
                 forced_max_new_tokens=64, repeat_early_stop_count=DEFAULT_REPEAT_EARLY_STOP_COUNT):
        if type(max_batch_size) is not int or max_batch_size < 1:
            raise ValueError("max_batch_size must be a positive integer")
        if not math.isfinite(batch_wait_ms) or batch_wait_ms < 0:
            raise ValueError("batch_wait_ms must be nonnegative and finite")
        if type(forced_max_new_tokens) is not int or forced_max_new_tokens < 1:
            raise ValueError("forced_max_new_tokens must be a positive integer")
        if type(repeat_early_stop_count) is not int or repeat_early_stop_count < 0 or repeat_early_stop_count == 1:
            raise ValueError("repeat_early_stop_count must be zero or at least two")
        self.forced_max_new_tokens = forced_max_new_tokens
        self.repeat_early_stop_count = repeat_early_stop_count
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
                logging.getLogger(__name__).exception("OmniCommit AsyncLLM worker stopped")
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
            self.enforce_eager = getattr(backend, "enforce_eager", None)
            self.cudagraph_mode = getattr(backend, "cudagraph_mode", None)
            self.max_new_tokens = getattr(backend, "max_new_tokens", None)
            if self.max_new_tokens is not None:
                self.forced_max_new_tokens = min(self.forced_max_new_tokens, self.max_new_tokens)
            self.max_context_tokens = getattr(backend, "max_context_tokens", None)
            self.max_audio_turns = getattr(backend, "max_audio_turns", None)
            self.max_audio_seconds = getattr(backend, "max_audio_seconds", None)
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

    def _loop_result(self, output, text, budget, prefix):
        if not self.repeat_early_stop_count or not text:
            return None
        match = repeated_tail(text, self.repeat_early_stop_count, final=output.finished)
        if match is None:
            return None
        unit, repeats = match
        completion = output.outputs[0]
        info = {"unit": unit, "repeats": repeats, "generated_tokens": len(completion.token_ids),
                "candidate_text": text, "max_new_tokens": budget, "threshold": self.repeat_early_stop_count,
                "engine_finish_reason": completion.finish_reason}
        if prefix:
            info["prefix"] = prefix
        return {"text": WAIT, "early_stop": info,
                "prompt_tokens": len(output.prompt_token_ids) if output.prompt_token_ids is not None else None,
                "num_cached_tokens": getattr(output, "num_cached_tokens", None)}

    async def _read_stream(self, stream, request_id, budget, prefix):
        final = None
        try:
            async for output in stream:
                if output.request_id != request_id:
                    raise RuntimeError("AsyncLLM returned a different request ID")
                if output.finished:
                    final = output
                elif self.repeat_early_stop_count and len(output.outputs) == 1:
                    early = self._loop_result(output, output.outputs[0].text, budget, prefix)
                    if early is not None:
                        return output, early
        finally:
            # vLLM 0.11.1 generate() handles GeneratorExit by awaiting abort(request_id).
            # Exhausted streams are already cleaned up; interim matches release only this slot.
            await stream.aclose()
        if final is None:
            raise RuntimeError(f"vLLM request {request_id} ended without a final reply")
        return final, None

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
            budget = self.forced_max_new_tokens if prefix else self.max_new_tokens
            budget_override = {"max_new_tokens": budget} if budget != self.max_new_tokens else {}
            prompt, decode = backend.prepare_decode(messages, audios, prefix, **budget_override)
            # Never mutate shared parameters: simultaneous meetings can use different budgets.
            sampling = copy(backend.sampling)
            sampling.max_tokens = budget
            if self.repeat_early_stop_count:
                sampling.output_kind = type(sampling.output_kind).CUMULATIVE
            request_id = uuid4().hex
            if timing is not None:
                timing[phase] = _ms_since(started)
            phase, started = "引擎等待及生成_ms", time.perf_counter()
            stream = backend.llm.generate(prompt, sampling, request_id)
            final, early = await self._read_stream(stream, request_id, budget, prefix)
            if timing is not None:
                timing[phase] = _ms_since(started)
                timing.update(_native_durations(getattr(final, "metrics", None)))
                if final.outputs:
                    completion = final.outputs[0]
                    timing["生成token"] = len(completion.token_ids)
                    timing["结束原因"] = "repeat_early_stop" if early else completion.finish_reason
                if final.prompt_token_ids is not None:
                    timing["输入token"] = len(final.prompt_token_ids)
                if getattr(final, "num_cached_tokens", None) is not None:
                    timing["命中缓存token"] = final.num_cached_tokens
            phase, started = "输出解析_ms", time.perf_counter()
            if early is not None:
                decode(final, audit_only=True)
                return early
            try:
                result = decode(final)
            except GenerationTruncated as exc:
                # A busy consumer may first observe the repeated tail at the final frame.
                early = self._loop_result(final, exc.candidate_text, budget, prefix)
                if early is None:
                    raise
                return early
            return self._loop_result(final, result["text"], budget, prefix) or result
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
