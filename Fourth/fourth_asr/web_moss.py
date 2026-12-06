"""Identify the voice at each Omni speaker boundary on the Web meeting's audio clock."""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
import logging
import time
from uuid import uuid4

import numpy as np

from .moss_shadow import MossShadow, RATE, _Session
from .protocol import DIRECT, SPK_CHANGE


logger = logging.getLogger(__name__)


@dataclass
class _SpeakerSpan:
    number: int
    source_turn: int
    start: int
    skip_mixed: int = 0
    opened_at: float = field(default_factory=time.monotonic)
    pcm: list = field(default_factory=list)
    samples: int = 0
    attempts: int = 0
    in_flight: bool = False
    closed: bool = False
    done: bool = False
    speaker: int | None = None
    later_from: int = 0
    last_reason: str = ""
    last_probe_end: int = 0
    recent: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    candidate: tuple[int, np.ndarray] | None = None

    def add(self, frame, limit):
        if not self.done and self.samples < limit and len(frame):
            clip = np.array(frame[:limit - self.samples], dtype=np.float32, copy=True)
            self.pcm.append(clip)
            self.samples += len(clip)

    def remember(self, frame, end, window, *, direct):
        # WAIT frames may be part of later committed speech, but cannot
        # replace the most recent window that actually ended in a DIRECT.
        if self.done or not len(frame):
            return
        self.recent = np.concatenate((self.recent, frame))[-window:].copy()
        start = end - window
        if (direct and self.recent.size == window
                and start >= max(self.start + self.skip_mixed, self.last_probe_end)):
            self.candidate = (start, self.recent)

    def finish(self):
        self.done = True
        self.pcm.clear()
        self.recent = np.empty(0, dtype=np.float32)
        self.candidate = None


@dataclass
class _Probe:
    span: _SpeakerSpan
    start: int
    end: int
    pcm: np.ndarray
    attempt: int
    target: str
    queued: float


@dataclass
class _WebSession(_Session):
    span: _SpeakerSpan | None = None
    span_count: int = 0
    # Store boundaries only; a long run of WAITs must not evict its origin.
    origins: OrderedDict = field(default_factory=OrderedDict)
    wait_tail: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    notices: deque = field(default_factory=deque)


class WebMossShadow(MossShadow):
    """Share one background model and give every Web meeting a private voice gallery."""

    def __init__(self, runner, window_seconds=2., *, detailed=False, **kwargs):
        self.detailed = detailed
        super().__init__(runner, window_seconds, **kwargs)

    def start_session(self, callback=None):
        with self._condition:
            if self._closed or len(self._active) >= self.max_sessions:
                return None
            key = uuid4().hex
            self._active[key] = _WebSession(key, deque(maxlen=self.max_events), callback)
            return key

    def _start_span(self, session, turn, start, mixed_samples=0):
        if session.span:
            session.span.closed = True
            self._try_probe(session, session.span)
        session.span_count += 1
        session.span = _SpeakerSpan(session.span_count, turn, start, mixed_samples)
        return session.span

    def _try_probe(self, session, span):
        if span.done or span.in_flight:
            return
        if span.later_from:
            self._try_fresh(session, span)
            return
        # A pending first decision gets one second more evidence. If it began
        # mid-frame, retry only with clean samples following that entire frame.
        retry = bool(span.attempts)
        skip = span.skip_mixed if retry else 0
        available = span.samples - skip
        required = self.window_samples if not retry or skip else self.window_samples + RATE
        if available <= 0 or (retry and not skip and available <= self.window_samples):
            if span.closed:
                if not span.samples and not span.attempts:
                    self._drop(session, span, "同一音频轮内再次换人，没有可独立核对的音频")
                    return
                span.finish()
            return
        if not span.closed and available < required:
            return
        if session.pending_audio >= self.max_pending:
            if span.closed:
                # Log the exact skipped span without retaining its audio or
                # adding an unbounded FIFO of dropped work.
                self._drop(session, span, "说话人识别队列已满")
            return
        length = min(required, available)
        clip = np.concatenate(span.pcm)[skip:skip + length].copy()
        self._enqueue(session, span, span.start + skip, clip, "tail" if span.skip_mixed and not retry else "whole")

    def _enqueue(self, session, span, start, clip, target):
        span.attempts += 1
        span.last_probe_end = start + len(clip)
        if span.candidate is not None and span.candidate[0] < span.last_probe_end:
            span.candidate = None
        job = _Probe(span, start, span.last_probe_end, clip, span.attempts, target, time.monotonic())
        # Enroll speakers in meeting order. A retry may precede later voices,
        # including after EOF, but never an older voice still awaiting a probe.
        index = next((i for i, queued in enumerate(session.jobs)
                      if queued.span.number > span.number), len(session.jobs))
        session.jobs.insert(index, job)
        session.pending_audio += 1
        span.in_flight = True
        self._schedule(session)

    def _try_fresh(self, session, span):
        # When a span ends, use its last eligible DIRECT even if the normal
        # cooldown hasn't elapsed. Never submit the same audio twice.
        if span.candidate is not None:
            start, clip = span.candidate
            if span.closed or start + len(clip) >= span.later_from:
                if session.pending_audio < self.max_pending:
                    self._enqueue(session, span, start, clip, "whole")
                    return
                if span.closed:
                    self._drop(session, span, "说话人识别队列已满")
                    return
        if span.closed:
            span.finish()

    @staticmethod
    def _tag(span):
        return dict(speaker_segment_id=span.number, speaker_number=span.speaker,
                    speaker_status="confirmed" if span.speaker else "pending")

    def _drop(self, session, span, reason):
        event = dict(kind="probe", **self._tag(span), source_turn=span.source_turn,
                     reason=reason, decision="pending", attempt=span.attempts,
                     start_sample=span.start, end_sample=span.start + span.samples, segments=[],
                     session_id=session.session_id, event_id=session.next_event)
        session.next_event += 1
        session.events.append(event)
        span.finish()
        if session.callback:
            if len(session.notices) >= self.max_events:
                session.notices.popleft()
            session.notices.append(event)

    def _notifications(self, session, event):
        # The model worker also dispatches gap notices. Disk I/O or WebSocket
        # polling callbacks never run inside observe() or the session lock.
        records = [*session.notices, event]
        session.notices.clear()
        return records

    def observe(self, session_id, pcm, result):
        """Tag final delivered text synchronously; model work is always queued."""
        with self._condition:
            session = self._active.get(session_id)
            if not session or session.status != "active":
                return
            turn = result["turn"]
            start = session.received
            session.received += len(pcm)
            spans = {}
            if len(pcm):
                tokens = (result.get("text") or "").removeprefix(DIRECT)
                if result.get("action") != "DIRECT" or result.get("speaker_merge"):
                    # The deadline reply describes an earlier provisional
                    # boundary already observed. Append this real frame once.
                    tokens = ""
                parts = tokens.split(SPK_CHANGE)
                clip = pcm
                review = result.get("recovery") or {}
                # A first commit can cover earlier WAIT frames. In particular
                # an accepted WAIT review describes several seconds of PCM.
                # Include the end of that exact interval in the first query.
                include_wait = (session.span is None or review.get("status") == "accepted")
                if tokens and include_wait and len(session.wait_tail):
                    earliest = max(0, round(float(review.get("start_seconds", 0)) * RATE))
                    preceding = min(len(session.wait_tail), max(0, self.window_samples - len(pcm)),
                                    max(0, start - earliest))
                    if preceding:
                        clip = np.concatenate((session.wait_tail[-preceding:], pcm))
                boundary_start = session.received - len(clip)
                previous_number = session.span_count
                if session.span is None and parts[0].strip():
                    self._start_span(session, turn, boundary_start)
                if session.span:
                    spans[0] = session.span
                for index, part in enumerate(parts[1:], 1):
                    if not part.strip():
                        continue
                    mixed = any(p.strip() for p in parts[:index])
                    spans[index] = self._start_span(session, turn, boundary_start, len(clip) if mixed else 0)
                if session.span:
                    # Only evidence for this probe and its retry is retained.
                    span = session.span
                    span.remember(pcm, session.received, self.window_samples,
                                  direct=result.get("action") == "DIRECT")
                    if not span.later_from:
                        span.add(clip if span.source_turn == turn else pcm,
                                 self.window_samples + max(RATE, span.skip_mixed))
                    self._try_probe(session, span)
                if result.get("action") == "WAIT":
                    session.wait_tail = np.concatenate((session.wait_tail, pcm))[-self.window_samples:].copy()
                elif len(session.wait_tail):
                    session.wait_tail = np.empty(0, dtype=np.float32)
                if previous_number != session.span_count:
                    session.origins[turn] = spans
                    if len(session.origins) > self.max_events:
                        session.origins.popitem(last=False)

            for part in result.get("delivered_segments", ()):
                source_turn = part.get("source_turn", turn)
                origin = session.origins.get(source_turn)
                if origin is not None:
                    span = origin.get(part.get("source_index", 0))
                else:
                    prior = next((session.origins[k] for k in reversed(session.origins) if k < source_turn), {})
                    span = prior.get(max(prior, default=0))
                if span is not None:
                    part.update(self._tag(span))
            if self.detailed and session.span:
                span = session.span
                state = ("已确认" if span.speaker else "已停止探测" if span.done else
                         "已提交后台" if span.in_flight else "等待后续新正文" if span.later_from else "积累语音")
                result["speaker_probe_state"] = dict(段号=span.number, 起始轮=span.source_turn,
                        状态=state, 会议编号=span.speaker, 已提交次数=span.attempts,
                        采样秒数=round(span.samples / RATE, 3), 最近原因=span.last_reason,
                        下次可重查_s=span.later_from / RATE if span.later_from else None,
                        后续有正文候选_s=([span.candidate[0] / RATE,
                                    (span.candidate[0] + len(span.candidate[1])) / RATE]
                                   if span.candidate is not None else None))

    def _queue_buffer(self, session):
        # The superclass calls this during flush/finish. In Web mode only a
        # switch or EOF closes a speaker span.
        if session.span:
            session.span.closed = True
            self._try_probe(session, session.span)

    def _decode(self, session, job):
        span = job.span
        began = time.monotonic()
        fields = {}
        try:
            if self._model_status["state"] == "failed":
                decision = dict(speaker_id=None, decision="pending", reason="MOSS模型未就绪", segments=[])
                fields["error"] = self._model_status.get("error")
            else:
                decision = session.gallery.identify_turn(job.pcm, self.runner, start_sample=job.start,
                                                         target=job.target, segment_number=span.number)
                if self.detailed:
                    fields["diagnostics"] = decision["diagnostics"]
        except Exception as exc:
            logger.exception("Web MOSS probe failed for session %s turn %s", session.session_id, span.source_turn)
            decision = dict(speaker_id=None, decision="pending", reason="MOSS推理失败", segments=[])
            fields["error"] = f"{type(exc).__name__}: {exc}"[:400]
        with self._condition:
            span.speaker = decision["speaker_id"]
            span.last_reason = decision["reason"]
            span.in_flight = False
            terminal = (self._model_status["state"] == "failed"
                        or decision["reason"] == "已达到本场会议的说话人数上限")
            if span.speaker or terminal or self._closed:
                span.finish()
            elif span.attempts >= 2:
                span.pcm.clear()
                span.samples = 0
                if "error" in fields:
                    span.finish()
                else:
                    span.later_from = job.end + max(self.window_samples, 4 * RATE)
                    self._try_probe(session, span)
            elif not self._closed:
                self._try_probe(session, span)
            return dict(kind="probe", **self._tag(span), source_turn=span.source_turn, attempt=job.attempt,
                        start_sample=job.start, end_sample=job.end, target=job.target,
                        decision=decision["decision"], reason=decision["reason"], segments=decision["segments"],
                        elapsed_ms=round((time.monotonic() - began) * 1000, 1),
                        since_segment_ms=round((time.monotonic() - span.opened_at) * 1000, 1),
                        queue_ms=round((began - job.queued) * 1000, 1), **fields)

    def _public_event(self, event):
        return {k: v for k, v in event.items() if k not in ("diagnostics", "error")}

    def _retire(self, session):
        session.span = None
        session.origins.clear()
        session.wait_tail = None
        super()._retire(session)
