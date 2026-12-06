"""Run a single streaming diarizer in the background with independent per-meeting state."""
from __future__ import annotations

from collections import OrderedDict, deque
from copy import deepcopy
from dataclasses import dataclass, field
import logging
import threading
from uuid import uuid4

import numpy as np


RATE = 16000
logger = logging.getLogger(__name__)


@dataclass
class _Job:
    start: int
    end: int
    pcm: np.ndarray | None


@dataclass
class _Session:
    key: str
    events: deque
    callback: object
    received: int = 0
    processed: int = 0
    event_id: int = 0
    queued: int = 0
    jobs: deque = field(default_factory=deque)
    busy: bool = False
    status: str = "active"
    # Only the background thread accesses these fields. Worker coordinates omit
    # any audio dropped by the bounded queue; Web uses original input coordinates.
    submitted: int = 0
    classified: int = 0
    skipped: deque = field(default_factory=deque)
    offset: int = 0
    failed_reason: str | None = None


class NemotronShadow:
    def __init__(self, runner, *, max_sessions=64, max_pending_seconds=32,
                 max_events=512, max_finished=32):
        if min(max_sessions, max_pending_seconds, max_events, max_finished) < 1:
            raise ValueError("Nemotron session, queue and retention limits must be positive")
        self.runner = runner
        self.max_sessions = max_sessions
        self.max_pending_samples = int(max_pending_seconds * RATE)
        self.max_events = max_events
        self.max_finished = max_finished
        self._cv = threading.Condition()
        self._active = {}
        self._finished = OrderedDict()
        self._ready = OrderedDict()
        self._closed = False
        self._model_status = {"state": "loading", "provider": "nemotron"}
        self._worker = threading.Thread(target=self._work, daemon=True, name="nemotron-speakers")
        self._worker.start()

    def model_status(self):
        with self._cv:
            return dict(self._model_status)

    def start_session(self, callback=None):
        with self._cv:
            if self._closed or self._model_status["state"] == "failed" or len(self._active) >= self.max_sessions:
                return None
            key = uuid4().hex
            self._active[key] = _Session(key, deque(maxlen=self.max_events), callback)
            return key

    def _schedule(self, s):
        if not s.busy and (s.jobs or s.status == "finishing"):
            self._ready[s.key] = None
            self._cv.notify()

    def feed(self, session_id, pcm):
        samples = np.asarray(pcm)
        if samples.ndim != 1:
            raise ValueError("Nemotron expects mono PCM")
        with self._cv:
            s = self._active.get(session_id)
            if s is None or s.status != "active" or not len(samples):
                return
            start = s.received
            s.received += len(samples)
            keep = min(len(samples), self.max_pending_samples - s.queued)
            # One second at most per job, so a large packet cannot monopolize the worker.
            for i in range(0, keep, RATE):
                block = np.array(samples[i:min(i + RATE, keep)], dtype=np.float32, copy=True)
                s.jobs.append(_Job(start + i, start + i + len(block), block))
            s.queued += keep
            if keep < len(samples):
                if s.jobs and s.jobs[-1].pcm is None:
                    s.jobs[-1].end = s.received
                else:
                    s.jobs.append(_Job(start + keep, s.received, None))
            self._schedule(s)

    def finish(self, session_id):
        with self._cv:
            s = self._active.get(session_id)
            if s is not None and s.status == "active":
                s.status = "finishing"
                self._schedule(s)

    def snapshot(self, session_id, since_event=None):
        with self._cv:
            s = self._active.get(session_id) or self._finished.get(session_id)
            if s is None:
                return None
            first_event = s.event_id - len(s.events)
            events = [e for e in s.events if since_event is None or e["event_id"] >= since_event]
            out = dict(session_id=s.key, status=s.status, provider="nemotron", sample_rate=RATE,
                       received_samples=s.received, processed_samples=s.processed,
                       first_event=first_event, next_event=s.event_id)
        return dict(out, events=deepcopy(events))

    def _emit(self, s, kind, start, end, segments, **extra):
        if end <= start:
            return
        with self._cv:
            if self._closed:
                return
            event = dict(kind=kind, provider="nemotron", session_id=s.key, event_id=s.event_id,
                         start_sample=start, end_sample=end, segments=segments, **extra)
            s.events.append(event)
            s.event_id += 1
            s.processed = end
            callback = s.callback
        if callback is not None:
            try:
                callback(deepcopy(event))
            except Exception:
                logger.exception("Failed to publish speaker intervals for session %s", s.key)

    def _publish(self, s, reply):
        # Split a delayed model result at every dropped interval. Submitting the
        # next real PCM on the same worker stream preserves this meeting's IDs.
        cursor = s.classified
        end = reply["end_sample"]
        if reply["start_sample"] != cursor or not cursor <= end <= s.submitted:
            raise ValueError("Invalid Nemotron output watermark")
        segments = reply["segments"]
        while s.skipped and s.skipped[0][0] <= end:
            cut, count = s.skipped.popleft()
            self._window(s, cursor, cut, segments)
            self._emit(s, "gap", cut + s.offset, cut + s.offset + count, [], reason="queue_full")
            s.offset += count
            cursor = cut
        self._window(s, cursor, end, segments)
        s.classified = end

    def _window(self, s, start, end, segments):
        if start == end:
            return
        rows = []
        for row in segments:
            left = max(start, row["start_sample"])
            right = min(end, row["end_sample"])
            if left < right:
                rows.append(dict(speaker_id=row["speaker_id"], start_sample=left + s.offset,
                                 end_sample=right + s.offset))
        self._emit(s, "window", start + s.offset, end + s.offset, rows)

    def _run_job(self, s, job):
        end = job.end if job else s.received
        if self._model_status["state"] == "failed" or s.failed_reason:
            self._emit(s, "gap", s.processed, end, [], reason=s.failed_reason or "model_unavailable")
            return
        try:
            if job is None:
                if s.submitted:
                    self._publish(s, self.runner.finish(s.key))
                    if s.classified != s.submitted:
                        raise ValueError("Nemotron did not flush the real audio tail")
            elif job.pcm is None:
                s.skipped.append((s.submitted, job.end - job.start))
                self._publish(s, dict(start_sample=s.classified, end_sample=s.classified, segments=[]))
            else:
                start = s.submitted
                s.submitted += len(job.pcm)
                self._publish(s, self.runner.feed(s.key, start, job.pcm))
        except Exception:
            # An inconsistent/lost model cache cannot safely reassign IDs that
            # have already reached this meeting's transcript.
            logger.exception("Nemotron speaker inference failed in session %s", s.key)
            s.failed_reason = "inference_error"
            self._emit(s, "gap", s.processed, end, [], reason=s.failed_reason)
            try:
                self.runner.drop(s.key)
            except Exception:
                logger.exception("Failed to release Nemotron state in session %s", s.key)

    def _work(self):
        try:
            status = dict(self.runner.prepare(), state="ready", provider="nemotron")
        except Exception as exc:
            logger.exception("Could not load optional Nemotron speaker model")
            status = dict(state="failed", provider="nemotron", error=f"{type(exc).__name__}: {exc}"[:350])
        with self._cv:
            self._model_status = status
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._closed or self._ready)
                if self._closed:
                    return
                key, _ = self._ready.popitem(last=False)
                s = self._active[key]
                s.busy = True
                job = s.jobs.popleft() if s.jobs else None
                if job is not None and job.pcm is not None:
                    s.queued -= len(job.pcm)
            self._run_job(s, job)
            with self._cv:
                if self._closed:
                    return
                s.busy = False
                if job is None:
                    del self._active[key]
                    s.status = "finished"
                    s.callback = None
                    self._finished[key] = s
                    if len(self._finished) > self.max_finished:
                        self._finished.popitem(last=False)
                else:
                    self._schedule(s)

    def close(self):
        with self._cv:
            if self._closed:
                return
            self._closed = True
            self._ready.clear()
            self._active.clear()
            self._finished.clear()
            self._cv.notify_all()
        try:
            self.runner.close()
        finally:
            self._worker.join(timeout=5)
