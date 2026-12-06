"""Incremental text-only ASR with bounded acoustic history."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import time

import numpy as np

from .runtime.streaming import GenerationTruncated, SAMPLE_RATE, StreamOptions, StreamSession
from .protocol import DIRECT, SPK_CHANGE, WAIT, get_protocol
from .recovery import WaitRecovery, novel_continuation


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

    def _quiet_decision(self):
        return "tail" if self.allow_silence_tail else "skip"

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
                decision = self._quiet_decision()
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
