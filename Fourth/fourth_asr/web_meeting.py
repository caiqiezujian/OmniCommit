"""Adapt a Fourth HTTP meeting's turn and delivery policy to browser audio frames."""
import time
from uuid import uuid4

from .web_moss_log import WebDebugArchive
from .http_service import (DEFAULT_REPEAT_EARLY_STOP_COUNT, DEFAULT_REPETITION_TURNS,
                           HTTPStreamSession, Meeting, PacketRequest)


class WebMeeting(Meeting):
    def __init__(self, backend, options, *, silence_detector=None,
                 repetition_turns=DEFAULT_REPETITION_TURNS,
                 repeat_early_stop_count=DEFAULT_REPEAT_EARLY_STOP_COUNT,
                 speaker_delay_enabled=True, speaker_delay_turns=2, debug_dir=None, debug_model=None,
                 event_log_mode="readable", save_wait_audio=False):
        session = HTTPStreamSession(backend, options, silence_detector=silence_detector,
                                    repetition_turns=repetition_turns,
                                    repeat_early_stop_count=repeat_early_stop_count)
        key = uuid4().hex
        archive = WebDebugArchive(debug_dir, key, key, detailed=event_log_mode == "detailed") if debug_dir else None
        super().__init__(key, session, time.monotonic(), archive=archive, save_wait_audio=save_wait_audio,
                         save_review_audio=save_wait_audio,
                         speaker_delay_enabled=speaker_delay_enabled, speaker_delay_turns=speaker_delay_turns)
        if archive:
            archive.note("网页会议开始", key, 模型=str(debug_model or type(backend).__name__),
                         轮长_s=options.chunk_seconds, 换人等待轮数=speaker_delay_turns if speaker_delay_enabled else 0)

    def step(self, trace, audio, *, final_chunk=False, speaker_attempt=None):
        result = super().step(trace, audio, final_chunk=final_chunk, speaker_attempt=speaker_attempt)
        if speaker_attempt is not None:
            # The displayed raw reply covers the entire reviewed clip, although
            # the playable new audio for this turn is still just the last frame.
            result["speaker_merge"] = dict(start_turn=self.pending_delivery[-1].start_turn,
                                           end_turn=result["turn"],
                                           start_seconds=speaker_attempt.source.start_seconds,
                                           end_seconds=result["end_seconds"])
        return result

    def web_step(self, audio=None, *, final_chunk=False, end_of_audio=False):
        trace = PacketRequest(self.meeting_id, "end" if end_of_audio else "chunks", None,
                              archive=self.archive, packet_number=self.session.turn_count + 1)
        previous = self.pending_delivery[0] if self.pending_delivery else None
        previous_text = "".join(s.text for s in self.pending_delivery) if self.archive else ""
        if end_of_audio:
            # Flush while the ASR session is still open, so a pending speaker
            # review can adopt its history before the explicit browser EOS.
            text = self.response_text([], trace, previous, previous_text, flush=True)
            segments = list(self.delivered_segments)
            result = self.session.step(end_of_audio=True)
        else:
            start = self.session.heard_seconds
            began = time.perf_counter()
            self.received_samples += len(audio)
            try:
                result = self.process_turn(audio, trace, final_chunk=final_chunk)
            except Exception as exc:
                # The frame has already been admitted. Keep its place on the
                # recording timeline and make a fresh ASR context for the next frame.
                if isinstance(exc, MemoryError) or not getattr(self.session.backend, "ready", True):
                    raise
                trace.log_processing_error(exc)
                self.resume_after_packet_error()
                end = self.session.heard_seconds
                elapsed = time.perf_counter() - began
                result = dict(turn=self.session.turn_count, event="audio", start_seconds=start, end_seconds=end,
                              generation_seconds=elapsed, realtime_factor=elapsed / (end - start),
                              action=None, text="", display_text="", transcript_parts=[], segments=[],
                              reference_speakers=[], retained_audio_seconds=0., context_policy=self.session.options.context_policy,
                              evicted_this_turn=True, window_start_seconds=end,
                              truncation=dict(status="gap", reason="turn_processing_error",
                                              start_seconds=start, end_seconds=end, error=str(exc)))
                trace.note("会议继续", 本轮错误=str(exc), 下一轮=self.session.turn_count + 1)
            text = self.response_text([result], trace, previous, previous_text)
            segments = list(self.delivered_segments)
        result.update(src=text, delivered_segments=segments)
        trace.note("网页返回", 轮=result["turn"], src=text, 整轮耗时_ms=round(trace.elapsed_ms(), 1))
        return result

    def close(self):
        if self.archive:
            self.archive.note("网页会议结束", 已处理_s=self.session.heard_seconds)
        self.pending_delivery.clear()
        self.session.close()
