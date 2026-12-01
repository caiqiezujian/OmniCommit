"""Submit synchronous Fourth meeting turns to one official vLLM AsyncLLM."""
import asyncio
from concurrent.futures import Future
import logging
import math
import threading
from uuid import uuid4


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

    async def _generate(self, messages, audios, prefix):
        backend = self._backend
        task = asyncio.current_task()
        self._tasks.add(task)
        try:
            if self._closed:
                raise RuntimeError("Model worker is closed")
            prompt, decode = backend.prepare_decode(messages, audios, prefix)
            request_id = uuid4().hex
            final = None
            async for output in backend.llm.generate(prompt, backend.sampling, request_id):
                if output.finished:
                    if output.request_id != request_id:
                        raise RuntimeError("AsyncLLM returned a different request ID")
                    final = output
            if final is None:
                raise RuntimeError(f"vLLM request {request_id} ended without a final reply")
            return decode(final)
        except asyncio.CancelledError as exc:
            raise RuntimeError("AsyncLLM request was cancelled during shutdown") from exc
        except Exception as exc:
            if isinstance(exc, getattr(backend, "engine_dead_error", ())) or backend.llm.errored:
                self._request_stop()
            raise
        finally:
            self._tasks.discard(task)

    def _submit(self, messages, audios, prefix):
        with self._lock:
            if self._closed or self._backend.llm.errored:
                raise RuntimeError("Model worker is closed or unavailable")
            future = asyncio.run_coroutine_threadsafe(self._generate(messages, audios, prefix), self._loop)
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
