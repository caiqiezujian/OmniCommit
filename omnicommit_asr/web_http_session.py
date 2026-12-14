"""Run WebSocket PCM through the HTTP meeting path, without a loopback request."""
import time
from uuid import uuid4

import numpy as np

from .http_service import HTTPStreamSession, Meeting, PacketRequest
from .protocol import SPK_CHANGE
from .runtime.streaming import SAMPLE_RATE


class _PacketJournal:
    """Keep only this packet's diagnostics. The browser owns playback and export."""
    detailed = False

    def __init__(self):
        self.turn = {}
        self.delivery = {}

    def note(self, event, request_id, **fields):
        if event in ("逐轮", "轮失败"):
            self.turn = fields
        elif event == "换人回包":
            self.delivery = fields


class _WebMeeting(Meeting):
    def record_turn_audio(self, trace, turn, audio, *, model_wait, recovery=None):
        # No HTTP debug archive or automatic WAV recording for a browser session.
        return {}


class WebHTTPSession:
    """One browser connection owns exactly one independent HTTP meeting."""

    def __init__(self, backend, options, *, speaker_delay_enabled, repetition_turns,
                 repeat_early_stop_count):
        session = HTTPStreamSession(
            backend, options, repetition_turns=repetition_turns,
            repeat_early_stop_count=getattr(backend, "repeat_early_stop_count", repeat_early_stop_count))
        self.meeting = _WebMeeting(uuid4().hex, session, time.monotonic(),
                                   speaker_delay_enabled=speaker_delay_enabled)

    @property
    def heard_seconds(self):
        return self.meeting.session.heard_seconds

    @property
    def turn_count(self):
        return self.meeting.session.turn_count

    def step(self, audio=None, *, end_of_audio=False, final_chunk=False):
        # A short final file packet is a normal /chunks call. Only /end flushes.
        meeting = self.meeting
        journal = _PacketJournal()
        trace = PacketRequest(meeting.meeting_id, "end" if end_of_audio else "chunks",
                              peer=None, archive=journal, packet_number=self.turn_count + 1)
        if end_of_audio:
            audio = np.empty(0, dtype=np.float32)
        start = self.heard_seconds
        meeting.received_samples += len(audio)
        code, body = meeting.process(audio, end_of_audio, trace)
        if code >= 500:
            # Mirror the HTTP error boundary. Make the gap visible and keep the
            # socket usable for the following audio instead of faking a WAIT.
            meeting.resume_after_packet_error()
        if body["turns"]:
            row = body["turns"][0]
        else:
            elapsed = time.perf_counter() - trace.started
            row = dict(turn=trace.packet_number, event="end_of_audio" if end_of_audio else "audio",
                       start_seconds=start, end_seconds=self.heard_seconds,
                       action=None, text="", display_text="", transcript_parts=[],
                       generation_seconds=elapsed, realtime_factor=None,
                       context_policy=meeting.session.options.context_policy)
            if code >= 500:
                row["error"] = trace.error_message or body["error"]
                row["truncation"] = dict(status="gap", reason=row["error"],
                                         start_seconds=start, end_seconds=self.heard_seconds)
        # Model text and the actual HTTP response can differ in either direction.
        src = body["text"]
        parts = [{"text": text, "speaker_change": i > 0}
                 for i, text in enumerate(src.split(SPK_CHANGE)) if text]
        row.update(src=src, delivered_parts=parts, status=body["status"], http_status=code,
                   model_calls=journal.turn.get("实际模型调用", []),
                   history_write=journal.turn.get("本步写入模型历史"))
        if journal.delivery:
            delivery = row.setdefault("speaker_delivery", {})
            delivery["pending_text"] = journal.delivery["本包结束后暂存"]
            delivery["next"] = journal.delivery.get("下一包处理")
            delivery["previous"] = journal.delivery.get("上次暂存处理")
        return row

    def close(self):
        self.meeting.session.close()
