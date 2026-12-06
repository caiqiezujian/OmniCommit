"""Bounded background MOSS inference on the original 16 kHz meeting timeline."""
from __future__ import annotations

from collections import OrderedDict, deque
from copy import deepcopy
from dataclasses import dataclass, field
import logging
import math
import threading
from typing import Callable
from uuid import uuid4

import numpy as np

from .moss_speakers import MossSpeakerGallery


RATE = 16000
logger = logging.getLogger(__name__)


@dataclass
class _Window:
    start: int
    end: int
    # A window without audio represents an interval dropped when the queue filled.
    pcm: np.ndarray | None


@dataclass
class _Session:
    session_id: str
    events: deque
    callback: Callable[[dict], None] | None = None
    gallery: MossSpeakerGallery | None = field(default_factory=MossSpeakerGallery)
    status: str = "active"
    received: int = 0
    processed: int = 0
    buffer: np.ndarray | None = None
    used: int = 0
    jobs: deque = field(default_factory=deque)
    pending_audio: int = 0
    busy: bool = False
    next_event: int = 0


class MossShadow:
    """One shared model worker, one private gallery per logical meeting session."""

    def __init__(self, runner, window_seconds=8, *, max_sessions=64, max_pending=2,
                 max_events=256, max_finished=32):
        if not math.isfinite(window_seconds) or round(window_seconds * RATE) < 1:
            raise ValueError("MOSS window must contain at least one sample")
        if min(max_sessions, max_pending, max_events, max_finished) < 1:
            raise ValueError("MOSS queue and history limits must be positive")
        self.runner = runner
        self.window_samples = round(window_seconds * RATE)
        self.max_sessions = max_sessions
        self.max_pending = max_pending
        self.max_events = max_events
        self.max_finished = max_finished
        self._active = {}
        self._finished = OrderedDict()
        self._ready = OrderedDict()
        self._condition = threading.Condition()
        self._closed = False
        self._model_status = {"state": "loading"}
        self._worker = threading.Thread(target=self._work, name="moss-speaker-shadow", daemon=True)
        self._worker.start()

    def model_status(self):
        with self._condition:
            return dict(self._model_status)

    def start_session(self, callback=None):
        with self._condition:
            if self._closed or len(self._active) >= self.max_sessions:
                return None
            key = uuid4().hex
            self._active[key] = _Session(key, deque(maxlen=self.max_events), callback)
            return key

    def _schedule(self, session):
        if session.jobs and not session.busy:
            self._ready[session.session_id] = None
            self._condition.notify()

    def _queue_buffer(self, session):
        if not session.used:
            return
        start = session.received - session.used
        if session.pending_audio >= self.max_pending:
            if session.jobs and session.jobs[-1].pcm is None:
                session.jobs[-1].end = session.received
            else:
                session.jobs.append(_Window(start, session.received, None))
        else:
            session.jobs.append(_Window(start, session.received, session.buffer[:session.used]))
            session.pending_audio += 1
        session.buffer = None
        session.used = 0
        self._schedule(session)

    def feed(self, session_id, pcm):
        """Append only new admitted samples. The ASR caller retains ownership of pcm."""
        with self._condition:
            session = self._active.get(session_id)
            if session is None or session.status != "active":
                return
            offset = 0
            while offset < len(pcm):
                if session.buffer is None:
                    session.buffer = np.empty(self.window_samples, dtype=np.float32)
                count = min(len(pcm) - offset, self.window_samples - session.used)
                session.buffer[session.used:session.used + count] = pcm[offset:offset + count]
                session.received += count
                session.used += count
                offset += count
                if session.used == self.window_samples:
                    self._queue_buffer(session)

    def flush(self, session_id):
        with self._condition:
            session = self._active.get(session_id)
            if session is not None and session.status == "active":
                self._queue_buffer(session)

    def finish(self, session_id):
        with self._condition:
            session = self._active.get(session_id)
            if session is None or session.status != "active":
                return
            self._queue_buffer(session)
            session.status = "finishing"
            if not session.jobs and not session.busy:
                self._retire(session)

    def _retire(self, session):
        del self._active[session.session_id]
        session.status = "finished"
        session.gallery = None
        session.callback = None
        self._finished[session.session_id] = session
        if len(self._finished) > self.max_finished:
            self._finished.popitem(last=False)

    def snapshot(self, session_id):
        with self._condition:
            session = self._active.get(session_id) or self._finished.get(session_id)
            if session is None:
                return None
            events = list(session.events)
            result = {"session_id": session.session_id, "status": session.status, "sample_rate": RATE,
                      "received_samples": session.received, "processed_samples": session.processed,
                      "first_event": session.next_event - len(events), "next_event": session.next_event}
        result["events"] = deepcopy(events)
        return result

    def _decode(self, session, window):
        event = {"start_sample": window.start, "end_sample": window.end, "kind": "gap", "segments": []}
        if window.pcm is None:
            return dict(event, reason="queue_full")
        if self._model_status["state"] == "failed":
            return dict(event, reason="model_unavailable")
        try:
            segments = []
            for row in session.gallery.identify(window.pcm, self.runner):
                start = max(window.start, window.start + round(row["start"] * RATE))
                end = min(window.end, window.start + round(row["end"] * RATE))
                if start < end:
                    segments.append({"start_sample": start, "end_sample": end, "speaker_id": row["speaker_id"]})
            return dict(event, kind="window", segments=segments)
        except Exception as exc:
            logger.exception("MOSS window failed for session %s at sample %d",
                             session.session_id, window.start)
            return dict(event, reason="inference_error", error_type=type(exc).__name__)

    def _public_event(self, event):
        return event

    def _notifications(self, session, event):
        return (event,)

    def _work(self):
        try:
            prepare = getattr(self.runner, "prepare", None)
            runtime = prepare() if prepare is not None else {}
            status = {**runtime, "state": "ready"}
            logger.info("MOSS speaker model is ready: %s", runtime)
        except Exception as exc:
            status = {"state": "failed", "error": f"{type(exc).__name__}: {str(exc)[:350]}"}
            logger.exception("Optional MOSS model failed to load. Check the MOSS checkpoint, interpreter and device")
        with self._condition:
            self._model_status = status
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._ready)
                if self._closed:
                    return
                key, _ = self._ready.popitem(last=False)
                session = self._active[key]
                session.busy = True
                window = session.jobs.popleft()
                if window.pcm is not None:
                    session.pending_audio -= 1
            event = self._decode(session, window)
            with self._condition:
                if self._closed:
                    return
                event.update(session_id=key, event_id=session.next_event)
                session.next_event += 1
                session.events.append(self._public_event(event))
                session.processed = window.end
                session.busy = False
                callback = session.callback
                notifications = self._notifications(session, event) if callback else ()
                if session.status == "finishing" and not session.jobs:
                    self._retire(session)
                else:
                    self._schedule(session)
            if callback is not None:
                for item in notifications:
                    try:
                        callback(deepcopy(item))
                    except Exception:
                        logger.exception("Failed to journal MOSS event for session %s", key)

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._active.clear()
            self._ready.clear()
            self._finished.clear()
            self._condition.notify_all()
        try:
            self.runner.close()
        except Exception:
            logger.exception("Failed to stop optional MOSS runner")
        finally:
            self._worker.join(timeout=5)
