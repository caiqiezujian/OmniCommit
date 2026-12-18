"""Incremental text-only ASR with bounded acoustic history."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import logging
import time

import numpy as np

from .runtime.streaming import GenerationTruncated, SAMPLE_RATE, StreamOptions, StreamSession
from .protocol import DIRECT, SPK_CHANGE, WAIT, get_protocol
from .recovery import WaitRecovery, merge_wait_audio, novel_continuation
from .training_prompt import FOCUSED_SPEAKER_DIGITS


@dataclass
class FourthStreamOptions(StreamOptions):
    chunk_seconds: float = 1.
    context_policy: str = "window"
    number_format: str = "normalized"
    protocol: str = "speaker"
    enable_recovery: bool = False
    recovery_wait_turns: int = 5
    # Accepted for compatibility with older launchers and manifest settings.
    recovery_voiced_seconds: float = 2.4
    recovery_overlap_seconds: float = .8
    recovery_window_seconds: float = 6.4
    recovery_mode: str = "per_turn"  # Fourth HTTP WAIT review

    def __post_init__(self):
        super().__post_init__()
        get_protocol(self.protocol)
        if type(self.recovery_wait_turns) is not int or self.recovery_wait_turns < 1:
            raise ValueError("recovery_wait_turns must be a positive integer")
        if self.recovery_mode not in ("per_turn", "merged_audio"):
            raise ValueError("recovery_mode must be per_turn or merged_audio")


class FourthStreamSession(StreamSession):
    def __init__(self, backend, options=None, *, activity=None, silence_detector=None):
        super().__init__(backend, options or FourthStreamOptions())
        self.protocol = get_protocol(self.options.protocol)
        self.recovery = None
        self._text_tail = ""
        self.silence_detector = silence_detector
        self.allow_silence_tail = False
        self.last_gated_turn = None
        if self.protocol.prefix and self.options.enable_recovery:
            self.recovery = WaitRecovery(self.options)

    def _context_system_prompt(self):
        return self.protocol.system_prompt(self.options.number_format)

    @property
    def committed_tail(self):
        return self._text_tail

    def _model_reply(self, reply, end_of_audio):
        text = self.protocol.parse_reply(reply)
        if end_of_audio and text:
            raise ValueError("Fourth expects standalone WAIT at end_of_audio")
        parts = []
        heard_speaker = self.last_text_end > 0
        for i, part in enumerate(text.split(SPK_CHANGE)):
            if part:
                parts.append({"text": part, "speaker_change": i > 0 and heard_speaker})
                heard_speaker = heard_speaker or bool(part.strip())
        return {"action": "DIRECT" if text else "WAIT", "segments": [],
                "text": reply, "display_text": text.replace(SPK_CHANGE, ""), "transcript_parts": parts}

    def _decode_audio_turn(self, history, pcm, source_samples, final_chunk):
        if self.silence_detector is None:
            return self._decode_live_audio(history, pcm, source_samples)
        started = time.perf_counter()
        try:
            observation = self.silence_detector.observe(pcm[:source_samples], final=final_chunk)
        except Exception as exc:
            # An optional detector failure must never discard the current audio.
            logging.getLogger(__name__).exception("Silero disabled for this Web session")
            self.silence_detector = None
            gate = {"decision": "bypass_error", "error": str(exc)}
        else:
            decision = observation.kind
            if decision == "quiet":
                decision = "tail" if self.allow_silence_tail else "skip"
            gate = {"decision": decision, "peak_probability": observation.peak_probability}
        gate["seconds"] = time.perf_counter() - started
        if gate["decision"] == "skip":
            # Keep the latest quiet audio for a weak onset. A long pause should
            # not teach the next decode to imitate dozens of generated WAITs.
            if (self.options.context_policy != "verified" and history
                    and history[-1] is self.last_gated_turn):
                history = history[:-1]
            parsed = self._model_reply(WAIT, False)
            parsed["silence_gate"] = gate
            return None, parsed, history
        generated, parsed, history = self._decode_live_audio(history, pcm, source_samples)
        parsed["silence_gate"] = gate
        return generated, parsed, history

    def _decode_live_audio(self, history, pcm, source_samples):
        end = self.heard_seconds + source_samples / SAMPLE_RATE
        start = (self.recovery.select_start(history, verified_through=self.verified_commit_seconds)
                 if self.recovery else None)
        if start is None:
            return self._decode_turn(history, pcm, False)

        # All audio slots stay in chronological order, with stable original waveforms.
        # Only the assistant WAIT messages in the selected suffix disappear.
        messages, audios = self._context(history, pcm, omit_wait_from=start)
        stats = {"mode": "inline", "wait_threshold": self.options.recovery_wait_turns,
                 "start_seconds": history[start].start, "end_seconds": end,
                 "start_turn": self.turn_count - (len(history) - start) + 1, "end_turn": self.turn_count + 1}
        generated = None
        try:
            generated = self.backend.generate_with_prefix(messages, audios, DIRECT)
            raw = generated["text"] if isinstance(generated, dict) else generated
            stats["raw_text"] = raw
            parsed = self._parse_generation(generated, end_of_audio=False)
            if parsed.get("output_guard"):
                guard = parsed["output_guard"]
                stats.update(status="rejected", reason=guard["reason"], raw_text=guard["before"])
                parsed["recovery"] = stats
                return generated, parsed, history
            candidate = parsed["text"].removeprefix(DIRECT) if parsed["action"] == "DIRECT" else ""
            _, reason = novel_continuation(candidate, self.committed_tail, has_overlap=False)
            if reason:
                stats.update(status="rejected", reason=reason)
            else:
                stats["status"] = "accepted"
                parsed["recovery"] = stats
                for item in history[start:]:
                    item.omit_wait_in_prompt = True
                return generated, parsed, history
        except GenerationTruncated as exc:
            stats.update(status="truncated", **exc.as_dict())
        except (ValueError, TypeError, KeyError) as exc:
            stats.update(status="rejected", reason=str(exc))
        except Exception as exc:
            if isinstance(exc, MemoryError) or not getattr(self.backend, "ready", True):
                raise
            stats.update(status="error", reason=str(exc))
        # There was no primary decode on this turn. Keep its audio pending and keep
        # earlier WAITs intact so the next request uses the last committed history.
        parsed = self._model_reply(WAIT, end_of_audio=False)
        parsed["recovery"] = stats
        return generated, parsed, history

    def _decode_turn(self, history, pcm, end_of_audio):
        if end_of_audio and history and history[-1] is self.last_gated_turn:
            parsed = self._model_reply(WAIT, True)
            parsed["silence_gate"] = {"decision": "end_quiet", "seconds": 0.}
            return None, parsed, history
        return super()._decode_turn(history, pcm, end_of_audio)

    def step(self, audio=None, *, end_of_audio=False, final_chunk=False):
        result = super().step(audio, end_of_audio=end_of_audio, final_chunk=final_chunk)
        gate = result.get("silence_gate")
        skipped = gate is not None and gate["decision"] == "skip"
        if gate is not None:
            self.allow_silence_tail = (gate["decision"] in ("speech", "uncertain")
                                       and result.get("truncation", {}).get("status") != "gap")
            elapsed = (0. if skipped or end_of_audio else
                       max(0., result["generation_seconds"] - gate["seconds"]))
            result["generation_seconds"] = elapsed
            result["realtime_factor"] = None if end_of_audio else elapsed / (result["end_seconds"] - result["start_seconds"])
        if result.get("truncation", {}).get("status") == "gap":
            self._text_tail = ""
            if self.recovery is not None:
                self.recovery.reset()
        elif skipped:
            if self.recovery is not None and self.last_gated_turn is None:
                self.recovery.reset()  # A skipped decode is not a model WAIT.
        elif self.recovery is not None and not end_of_audio:
            self.recovery.observe(self, result)
        self.last_gated_turn = self.history[-1] if skipped else None
        if result["action"] == "DIRECT":
            marked = result["text"].removeprefix(self.protocol.prefix)
            self._text_tail = (self._text_tail + marked.replace(SPK_CHANGE, " "))[-2048:]
            self.last_text_end = result["end_seconds"]
        return result

    def _pending_seconds(self, commit):
        if self.options.context_policy == "verified":
            return super()._pending_seconds(commit)
        return sum(max(0., t.end - max(commit, t.start)) for t in self.history)

    def _trim(self):
        super()._trim()
        if self.options.context_policy != "rolling":
            return
        # Only digital silence can be safely dropped by this rolling heuristic.
        commit = max(self.verified_commit_seconds, self.inferred_commit_seconds)
        pending = self._pending_seconds(commit)
        retained = sum(t.end - t.start for t in self.history)
        keep = []
        for turn in self.history:
            step = self.options.chunk_seconds
            over_budget = (retained + step > self.options.max_context_seconds + 1e-8 or
                           pending + step > self.options.max_pending_seconds + 1e-8)
            old = turn.end <= self.heard_seconds - self.options.recent_seconds
            if (old or over_budget) and turn.reply == WAIT and not np.any(turn.audio):
                retained -= turn.end - turn.start
                pending -= max(0., turn.end - max(commit, turn.start))
            else:
                keep.append(turn)
        self.history[:] = keep


class MeetingStreamSession(FourthStreamSession):
    def _context_system_prompt(self):
        if self.protocol.speaker_changes and self.options.number_format == "normalized":
            return FOCUSED_SPEAKER_DIGITS
        return self.protocol.meeting_system_prompt(self.options.number_format)


class WebStreamSession(MeetingStreamSession):
    """Review consecutive model WAITs using an independent, moving audio window."""

    def __init__(self, backend, options=None, **kwargs):
        super().__init__(backend, options, **kwargs)
        self._wait_audio = (deque(maxlen=self.options.recovery_wait_turns - 1)
                            if self.recovery is not None else None)
        self.recovery = None
        self._sliding = False

    @staticmethod
    def _natural_wait(parsed):
        return (parsed["action"] == "WAIT" and "truncation" not in parsed
                and not parsed.get("output_guard")
                and parsed.get("silence_gate", {}).get("decision") != "skip")

    def _decode_live_audio(self, history, pcm, source_samples):
        if self._wait_audio is None:
            return self._decode_turn(history, pcm, False)
        if self._wait_audio:
            last = self._wait_audio[-1]
            if last.number != self.turn_count or round(last.end * SAMPLE_RATE) != round(self.heard_seconds * SAMPLE_RATE):
                self._wait_audio.clear()
                self._sliding = False
        while self._wait_audio and self._wait_audio[0].start < self.verified_commit_seconds - 1e-8:
            self._wait_audio.popleft()
            self._sliding = False
        if not self._sliding:
            primary = self._decode_turn(history, pcm, False)
            _, parsed, history = primary
            if not self._natural_wait(parsed):
                # A gap bypasses _append_audio_turn, so break the streak here too.
                self._wait_audio.clear()
                return primary
            if len(self._wait_audio) < self._wait_audio.maxlen:
                return primary

        first = self._wait_audio[0] if self._wait_audio else None
        merged = merge_wait_audio(self._wait_audio, pcm, source_samples)
        stats = {"mode": "wait_review", "input_mode": "merged_audio",
                 "phase": "sliding" if self._sliding else "initial",
                 "wait_threshold": self.options.recovery_wait_turns,
                 "start_seconds": first.start if first else self.heard_seconds,
                 "end_seconds": self.heard_seconds + source_samples / SAMPLE_RATE,
                 "start_turn": first.number if first else self.turn_count + 1,
                 "end_turn": self.turn_count + 1}
        generated = None
        try:
            if not self._sliding and not self._wait_audio and not history:
                # At a threshold of one, the primary already used this exact fresh prompt.
                generated = primary[0]
            else:
                messages, audios = self._context([], merged)
                generated = self.backend.generate(messages, audios)
            stats["raw_text"] = generated["text"] if isinstance(generated, dict) else generated
            parsed = self._parse_generation(generated, False)
            if parsed["action"] == "DIRECT":
                _, reason = novel_continuation(parsed["text"].removeprefix(DIRECT),
                                               self.committed_tail, has_overlap=False)
                if not reason:
                    stats["status"] = "accepted"
                    parsed["recovery"] = stats
                    parsed["_accepted_window"] = merged
                    return generated, parsed, history
                stats.update(status="rejected", reason=reason)
            else:
                stats["status"] = "wait"
        except GenerationTruncated as exc:
            stats.update(status="truncated", raw_text=exc.candidate_text or "", **exc.as_dict())
        except (ValueError, TypeError, KeyError) as exc:
            stats.update(status="rejected", reason=str(exc))
        except Exception as exc:
            if isinstance(exc, MemoryError) or not getattr(self.backend, "ready", True):
                raise
            stats.update(status="error", reason=str(exc))
        parsed = self._model_reply(WAIT, False)
        parsed["recovery"] = stats
        return generated, parsed, history

    def _append_audio_turn(self, turn, parsed):
        if self._wait_audio is None:
            return super()._append_audio_turn(turn, parsed)
        review = parsed.get("recovery")
        if review:
            if not self._sliding and review["status"] not in ("accepted", "wait"):
                # A failed initial review did not confirm WAIT. Start a new streak.
                self._wait_audio.clear()
                return super()._append_audio_turn(turn, parsed)
            # Keep only the original tail chunks for the next independent review.
            # A failed window's model inputs and reply never enter a later prompt.
            self.evicted_this_turn |= bool(self.history)
            self.history.clear()
            self._sliding = review["status"] != "accepted"
            if not self._sliding:
                self._wait_audio.clear()
                self.history.append(replace(turn, start=review["start_seconds"],
                                            audio=parsed.pop("_accepted_window")))
                return
        if self._natural_wait(parsed):
            self._wait_audio.append(turn)
        else:
            self._wait_audio.clear()
            self._sliding = False
        super()._append_audio_turn(turn, parsed)

    def _history_for_audio(self, duration):
        if self._sliding:
            return []
        return super()._history_for_audio(duration)

    def _decode_turn(self, history, pcm, end_of_audio):
        if self._sliding and end_of_audio:
            # The final sliding window was already reviewed and has no accepted text.
            return None, self._model_reply(WAIT, True), history
        return super()._decode_turn(history, pcm, end_of_audio)

    def close(self):
        if self._wait_audio is not None:
            self._wait_audio.clear()
        super().close()
