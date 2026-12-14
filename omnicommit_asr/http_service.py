"""HTTP transport for OmniCommit's streaming protocol. One meeting owns one acoustic history."""
import asyncio
import base64
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
import io
import json
import logging
import math
import sys
import time
import traceback
from typing import Optional
from urllib.parse import quote
from uuid import uuid4
import wave

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StrictBool
from starlette.requests import ClientDisconnect

from .debug_backend import DebugBackend
from .http_debug import (DebugArchive, TurnJournal, REJECTIONS, response_fields, turn_fields,
                         wait_review_fields, window_change_fields)
from .http_logging import request_event
from .http_output_guard import DEFAULT_REPEAT_EARLY_STOP_COUNT, repeated_tail
from .http_vllm import capture_decode_timings
from .http_repetition import DEFAULT_REPETITION_TURNS, RepeatedTurns, phrase_key, wait_review_rejection
from .http_speaker_delivery import PendingSpeaker, SpeakerState, split_speakers
from .protocol import DIRECT, SPK_CHANGE, WAIT
from .recovery import merge_wait_audio
from .runtime.streaming import ContextBudgetError, GenerationTruncated, SAMPLE_RATE
from .service_session import MeetingStreamSession


PCM_TYPES = {"audio/pcm", "application/octet-stream"}
WAV_TYPES = {"audio/wav", "audio/wave", "audio/x-wav"}
WAIT_AUDIO_THRESHOLD = 10
CLOSED_RESULT_RETENTION_SECONDS = 600
logger = logging.getLogger(__name__)


class Transcript(BaseModel):
    src: str


class EndSignal(BaseModel):
    post_msg_end_msg: StrictBool = False


class PacketRejected(HTTPException):
    """A refused packet with the same diagnostic fields in the log and on the wire."""


def exception_message(exc):
    message = str(exc)[:512] or type(exc).__name__
    if exc.__cause__ is not None:
        cause = exc.__cause__
        message += f" ({type(cause).__name__}: {str(cause)[:256]})"
    return message


class HTTPStreamSession(MeetingStreamSession):
    max_input_seconds = 8.0

    # HTTP can flush a short tail and then continue the same model history.
    requires_eos_after_short_tail = False

    def __init__(self, backend, options, *, repetition_turns=DEFAULT_REPETITION_TURNS,
                 repeat_early_stop_count=DEFAULT_REPEAT_EARLY_STOP_COUNT):
        super().__init__(backend, options)
        self.repeated_turns = RepeatedTurns(repetition_turns)
        self.repeat_early_stop_count = repeat_early_stop_count
        self._thank_you_wait_turn = None
        threshold = self.options.recovery_wait_seconds
        if type(threshold) not in (int, float) or not 0 < threshold <= self.max_input_seconds:
            raise ValueError("recovery_wait_seconds must be greater than zero and at most eight seconds")
        self.wait_review_enabled = self.recovery is not None
        self.recovery = None
        self._review_waits = deque()
        self._sliding_wait_review = False
        self.wait_review_start_seconds = None
        self.failed_wait_review = None
        self.pending_speaker = None
        self.speaker_redecode_start_seconds = None
        self._speaker_delay_active = False

    def _parse_generation(self, generated, end_of_audio):
        raw = generated["text"] if isinstance(generated, dict) else generated
        early = generated.get("early_stop") if isinstance(generated, dict) else None
        if early:
            before = early["candidate_text"]
            prefix = early.get("prefix", "")
            if prefix and not before.startswith(prefix):
                before = prefix + before
            guard = {k: v for k, v in early.items() if k not in ("candidate_text", "prefix")}
            guard.update(reason="generation_loop", before=before,
                         during_generation=early.get("engine_finish_reason") is None)
        else:
            parsed = self._model_reply(raw, end_of_audio=False)
            if parsed["action"] == "WAIT":
                return parsed
            if parsed["display_text"].strip() == "Thank you.":
                # turn_count still identifies the previous committed audio turn here.
                if not end_of_audio and self._thank_you_wait_turn == self.turn_count:
                    parsed["thank_you_confirmed_after"] = self._thank_you_wait_turn
                    return parsed
                guard = {"reason": "exact_thank_you", "before": raw, "during_generation": False}
            else:
                # Also cover backends that deliver the entire turn in one reply.
                match = repeated_tail(parsed["text"], self.repeat_early_stop_count, final=True)
                if match is None:
                    return self._model_reply(raw, True) if end_of_audio else parsed
                unit, repeats = match
                guard = {"reason": "generation_loop", "before": raw, "during_generation": False,
                         "unit": unit, "repeats": repeats, "threshold": self.repeat_early_stop_count}
        waiting = self._model_reply(WAIT, end_of_audio)
        guard["after"] = WAIT
        waiting["output_guard"] = guard
        return waiting

    def step(self, *args, speaker_packet=None, **kwargs):
        self.wait_review_start_seconds = None
        self.speaker_redecode_start_seconds = None
        self._speaker_delay_active = speaker_packet is not None and self.protocol.speaker_changes
        before = self._speaker_state() if self._speaker_delay_active else None
        try:
            result = super().step(*args, **kwargs)
        except Exception:
            self._reset_review_window()
            raise
        if result["event"] != "audio":
            self._reset_review_window()
            return result
        if self._speaker_delay_active:
            self._deliver_speaker(result, speaker_packet, before)
        self._thank_you_wait_turn = (result["turn"]
                                     if result.get("output_guard", {}).get("reason") == "exact_thank_you"
                                     else None)
        if self.wait_review_enabled:
            if self._sliding_wait_review or (result.get("primary_model_wait") and "recovery" not in result):
                self._review_waits.append(self.history[-1])
            else:
                self._reset_review_window()
        return result

    def _reset_review_window(self):
        self._review_waits.clear()
        self._sliding_wait_review = False

    def close(self):
        self._reset_review_window()
        self.failed_wait_review = None
        self.pending_speaker = None
        super().close()

    def _speaker_state(self):
        return SpeakerState(self.committed_tail, self.repeated_turns.copy())

    def _set_speaker_state(self, state, number=None, body=None):
        # Replacing a reply must also replace its evidence for both text guards.
        self._text_tail = state.tail
        self.repeated_turns = state.repeats.copy()
        if body:
            self._text_tail = (state.tail + body.replace(SPK_CHANGE, " "))[-2048:]
            self.repeated_turns.observe(number, body.replace(SPK_CHANGE, ""))

    def _restore_pending(self):
        pending = self.pending_speaker
        if len(self.history) < pending.history_size:
            return
        source = self.history[-pending.history_size]
        if source.number == pending.turn:
            source.reply = pending.full_reply
            self._set_speaker_state(pending.before, pending.turn, pending.opening + pending.text)

    def flush_speaker(self):
        """A pause can resume on this same history, so commit the released words."""
        if not self.pending_speaker:
            return ""
        self._restore_pending()
        text = self.pending_speaker.text
        self.pending_speaker = None
        return text

    def _deliver_speaker(self, result, packet, before):
        previous = self.pending_speaker
        body = result["text"].removeprefix(DIRECT) if result["action"] == "DIRECT" else ""
        if not previous and SPK_CHANGE not in body:
            return
        decision = result.setdefault("speaker_delivery", {})
        if decision.get("deferred"):
            self.pending_speaker = replace(previous, waited=True)
            decision["src"] = ""
            return
        continuing = decision.get("accepted", False)
        if continuing and previous.mode == "merge":
            before = previous.before
        elif "_restored_state" in result:
            before = result.pop("_restored_state")
        elif result.get("repetition", {}).get("history_cropped"):
            before = SpeakerState("", RepeatedTurns(self.repeated_turns.threshold))

        ready, held = split_speakers(body, continuing=continuing)
        decision["src"] = (previous.text if previous and not continuing else "") + ready
        self.pending_speaker = None
        if held:
            # Read the committed timeline, not the WAIT recovery queue. A successful
            # five-second review already replaced its input waves with one turn.
            preceding = 0
            if not ready:
                index = len(self.history) - 1
                preceding = index - self._wait_start(self.history, index, self.history[index].start)
            self.pending_speaker = PendingSpeaker(packet, self.turn_count, ready, held, before,
                                                  preceding_waits=preceding)
        if body:
            # A lone opening is provisional until replaced by joint audio.
            # For A + change + B, the full audio stays paired with A alone.
            kept = ready or held
            if kept != body:
                self.history[-1].reply = DIRECT + kept
                self._set_speaker_state(before, self.turn_count, kept)

    def speaker_mode(self, samples):
        pending = self.pending_speaker
        if not pending:
            return None
        size = pending.history_size
        if len(self.history) < size + pending.preceding_waits or self.history[-size].number != pending.turn:
            return "fallback"
        source, last = self.history[-size], self.history[-1]
        if (abs(last.end - self.heard_seconds) > 1e-8 or
                (pending.waited and (last.reply != WAIT or abs(source.end - last.start) > 1e-8))):
            return "fallback"
        if self.options.context_policy == "window":
            earliest = self.history[-(size + pending.preceding_waits)]
            total = round((last.end - earliest.start) * SAMPLE_RATE) + samples
            if total > round(self.options.window_seconds * SAMPLE_RATE) or self._audio_slots() < 2:
                return "fallback"
        # Extra pre-change WAITs can stay as audio/WAIT pairs if one merged
        # waveform would overflow the backend. The draft itself must fit.
        core_count = pending.merge_count - pending.preceding_waits
        start = self.history[-core_count].start if core_count else last.end
        limit = getattr(self.backend, "max_audio_seconds", None) or 3 * self.max_input_seconds
        if round((last.end - start) * SAMPLE_RATE) + samples > round(limit * SAMPLE_RATE):
            return "fallback"
        return pending.mode

    def _speaker_redecode_inputs(self, history, source_samples):
        """Keep the last delivered reply, then re-hear all uncommitted speech once."""
        pending = self.pending_speaker
        first = len(history) - pending.merge_count
        prefix = []
        if first > 0:
            previous = history[first - 1]
            start = history[first].start if first < len(history) else self.heard_seconds
            if (previous.reply.startswith(DIRECT) and abs(previous.end - start) <= 1e-8
                    and previous.start >= max(self._last_gap_end, self.verified_commit_seconds)):
                prefix.append(previous)
        # Example: 4s WAIT + three 8s packets exceeds a 24s item limit.
        # Carry that WAIT in the prompt; never truncate a wave or send it twice.
        limit = getattr(self.backend, "max_audio_seconds", None) or 3 * self.max_input_seconds
        for turn in history[first:first + pending.preceding_waits]:
            if round((self.heard_seconds - turn.start) * SAMPLE_RATE) + source_samples <= round(limit * SAMPLE_RATE):
                break
            prefix.append(turn)
            first += 1
        return (history if len(prefix) == len(history) else prefix), history[first:]

    def _speaker_call(self, kind, history, pcm):
        if isinstance(self.backend, DebugBackend):
            self.backend.next_kind = "speaker_" + kind
        generated, parsed, _ = self._decode_turn(history, pcm, False, single_attempt=True)
        return generated, parsed

    def _release_speaker(self, info, history, pcm, decoded=None):
        """Keep the original audio/replies and release the draft exactly once."""
        self._restore_pending()
        restored = self._speaker_state()
        if decoded is None:
            decoded = self._speaker_call("fallback", history, pcm)
        generated, parsed = decoded
        generated, parsed, history = self._guard_repeated(generated, parsed, history, pcm)
        parsed.update(speaker_delivery=info, primary_model_wait=False, _restored_state=restored)
        return generated, parsed, history

    def _decode_speaker(self, history, pcm, source_samples):
        """Probe the next packet once. After a real WAIT go straight to the final decode."""
        pending = self.pending_speaker
        mode = self.speaker_mode(source_samples)
        info = {"mode": mode, "accepted": False}
        single = self._reserve_audio_slot(history) if self.options.context_policy == "window" else history
        if mode == "fallback":
            info["reason"] = "原音频已不连续或超出上下文容量"
            return self._release_speaker(info, single, pcm)

        probe = None
        if not pending.waited:
            # Include the draft in this prompt only. A change here denotes a new
            # speaker, whereas a leading marker in a re-decode completes the draft.
            full = [*single[:-1], replace(single[-1], reply=pending.full_reply)]
            generated, candidate = self._speaker_call("probe", full, pcm)
            if self._is_model_wait(candidate):
                info.update(deferred=True, reason="预判为WAIT，下一包直接重解")
                candidate.update(speaker_delivery=info, primary_model_wait=False)
                # A leading merge will replace both last waves. Keep the
                # original prefix even if the probe had to reserve an extra slot.
                return generated, candidate, single if pending.opening else history
            if pending.opening and candidate["text"].startswith(pending.full_reply):
                # The full draft is already in the probe's input. Do not treat
                # its verbatim replay as a newly detected speaker change.
                info["echo_removed"] = pending.opening
                candidate = self._model_reply(DIRECT + candidate["text"][len(pending.full_reply):], False)
            if pending.opening and candidate["action"] == "DIRECT":
                # Check against what was actually sent, before releasing the
                # draft. A discarded probe must not advance the repetition count.
                before = self._speaker_state()
                generated, candidate, _ = self._guard_repeated(generated, candidate, single, pcm)
                self._set_speaker_state(before)
            probe = generated, candidate
            if candidate["action"] == "DIRECT" and SPK_CHANGE in candidate["text"]:
                info["reason"] = "预判发现新的换人，释放上一人"
                return self._release_speaker(info, single, pcm, probe)
            if candidate["action"] == "WAIT":
                info["reason"] = "预判被输出保护拦截，不再等待"
                return self._release_speaker(info, single, pcm, probe)

        # Only the most recent delivered DIRECT belongs in the new prompt.
        # For a mid-packet change this is the original wave plus the sent opening.
        # For a leading change all intervening WAIT audio joins the new wave.
        prefix, prior = self._speaker_redecode_inputs(history, source_samples)
        if self.options.context_policy == "window" and len(prefix) >= self._audio_slots():
            info["reason"] = "换人重解的独立音频条数超限，恢复原暂存"
            return self._release_speaker(info, single, pcm, probe)
        info["context_direct_turn"] = next((t.number for t in prefix if t.reply != WAIT), None)
        info["preceding_wait_turns"] = [t.number for t in prior if t.reply == WAIT and t.number < pending.turn]
        if any(t.reply == WAIT for t in prefix):
            info["unmerged_wait_turns"] = [t.number for t in prefix if t.reply == WAIT]
        self.speaker_redecode_start_seconds = prior[0].start if prior else self.heard_seconds
        audio = merge_wait_audio(prior, pcm, source_samples)
        generated, parsed = self._speaker_call(mode, prefix, audio)
        if parsed["action"] == "DIRECT":
            if pending.opening and parsed["text"].startswith(DIRECT + pending.opening + SPK_CHANGE):
                # Only remove an exact, already-sent marked prefix. The new
                # speaker's words may have changed languages on re-decode.
                info["echo_removed"] = pending.opening
                parsed = self._model_reply(DIRECT + parsed["text"][len(DIRECT + pending.opening):], False)
            if not pending.opening:
                self._set_speaker_state(pending.before)
            generated, parsed, _ = self._guard_repeated(generated, parsed, history, pcm)
            if parsed["action"] == "DIRECT":
                info["accepted"] = True
                if prior:
                    info["start_seconds"] = prior[0].start
                    parsed["_speaker_audio"] = audio
                parsed.update(speaker_delivery=info, primary_model_wait=False)
                # Adopt exactly what was decoded. The fallback paths below still
                # have the original history if the shortened prompt does not work.
                return generated, parsed, prefix

        # Never run a third decode. A usable probe includes the new packet's
        # words. A failed three-packet call has no probe, so retry the new packet alone.
        if probe is not None and (probe[1]["action"] == "DIRECT" or parsed["action"] is None):
            info["reason"] = "重解未得到有效正文，沿用逐包结果"
            return self._release_speaker(info, single, pcm, probe)
        if parsed["action"] is None:
            info["reason"] = "等待后重解异常，回退单包"
            return self._release_speaker(info, single, pcm)
        info["reason"] = "重解无正文，释放原暂存"
        return self._release_speaker(info, single, pcm, (generated, parsed))

    @staticmethod
    def _is_model_wait(parsed):
        return parsed["action"] == "WAIT" and not any(
            key in parsed for key in ("output_guard", "reply_normalization", "truncation", "repetition"))

    def _decode_live_audio(self, history, pcm, source_samples):
        if self.pending_speaker:
            return self._decode_speaker(history, pcm, source_samples)
        sliding = self._sliding_wait_review
        primary_wait = False
        if sliding:
            generated, parsed = self._review_wait(None, None, history, pcm, source_samples)
        else:
            generated, parsed, history = self._decode_turn(history, pcm, False)
            primary_wait = self._is_model_wait(parsed)
            if primary_wait and self.wait_review_enabled:
                first_start = self._review_waits[0].start if self._review_waits else self.heard_seconds
                samples = round((self.heard_seconds - first_start) * SAMPLE_RATE) + source_samples
                if samples >= round(self.options.recovery_wait_seconds * SAMPLE_RATE):
                    generated, parsed = self._review_wait(generated, parsed, history, pcm, source_samples)
        generated, parsed, history = self._guard_repeated(generated, parsed, history, pcm)
        review = parsed.get("recovery")
        # Rotation on a WAIT or the first draft can otherwise lose the last
        # DIRECT before the change is detected. Do not undo a review or retry.
        if (self._speaker_delay_active and self.options.context_policy == "window"
                and len(history) < len(self.history)
                and not review and "repetition" not in parsed and "truncation" not in parsed):
            body = parsed["text"].removeprefix(DIRECT) if parsed["action"] == "DIRECT" else ""
            opening, held = split_speakers(body, continuing=False)
            if primary_wait or (held and not opening):
                first = self._wait_start(self.history, len(self.history), self.heard_seconds)
                history = self._retain_speaker_tail(history, first, source_samples / SAMPLE_RATE)
        self._sliding_wait_review = bool(review and parsed["action"] == "WAIT"
                                         and (sliding or review["status"] in ("wait", "skipped_identical")))
        if review and parsed["action"] == "WAIT" and not self._sliding_wait_review:
            review["recount_from_turn"] = self.turn_count + 2
        parsed["primary_model_wait"] = primary_wait
        return generated, parsed, history

    def _review_wait(self, generated, primary, history, pcm, source_samples):
        sliding = primary is None
        number = self.turn_count + 1
        end_sample = round(self.heard_seconds * SAMPLE_RATE) + source_samples
        # Advance by one whole packet, then evict more only if the new window is too long.
        if sliding and self._review_waits:
            self._review_waits.popleft()
        while self._review_waits:
            duration_samples = end_sample - round(self._review_waits[0].start * SAMPLE_RATE)
            if duration_samples <= round(self.max_input_seconds * SAMPLE_RATE):
                break
            self._review_waits.popleft()
        prior = list(self._review_waits)
        self.wait_review_start_seconds = prior[0].start if prior else self.heard_seconds
        info = {"mode": "wait_review", "input_mode": "merged_audio", "merged_history": False,
                "phase": "sliding" if sliding else "initial",
                "wait_threshold_seconds": self.options.recovery_wait_seconds,
                "window_limit_seconds": self.max_input_seconds,
                "start_turn": prior[0].number if prior else number, "end_turn": number,
                "start_seconds": self.wait_review_start_seconds, "end_seconds": end_sample / SAMPLE_RATE,
                "retry_text": ""}
        if sliding:
            primary = self._model_reply(WAIT, False)
        else:
            info["primary_text"] = primary["text"]
        primary["recovery"] = info
        if not sliding and not prior and not history:
            # The primary already decoded this single packet with an empty history.
            info.update(status="skipped_identical", reason="same_prompt")
            return generated, primary
        try:
            review_audio = merge_wait_audio(prior, pcm, source_samples)
            messages, audios = self._context([], review_audio)
            retry = self.backend.generate(messages, audios)
            raw = retry.get("text") if isinstance(retry, dict) else retry
            info["retry_text"] = raw
            parsed = self._parse_generation(retry, False)
        except GenerationTruncated as exc:
            info.update(status="truncated", reason=exception_message(exc), retry_text=exc.candidate_text or "",
                        **exc.as_dict())
        except Exception as exc:
            info.update(status="error", reason=exception_message(exc))
            if isinstance(exc, MemoryError) or not getattr(self.backend, "ready", True):
                self.failed_wait_review = info
                raise
            if isinstance(exc, (ValueError, KeyError, TypeError)):
                info["status"] = "rejected"
        else:
            guard = parsed.get("output_guard")
            if guard:
                info.update(status="rejected", reason=guard["reason"], retry_text=guard["before"])
                primary["output_guard"] = guard
            elif raw == WAIT:
                info["status"] = "wait"
                return retry, primary
            else:
                candidate = parsed["text"].removeprefix(DIRECT) if parsed["action"] == "DIRECT" else ""
                reason = wait_review_rejection(candidate, self.committed_tail)
                if reason:
                    info.update(status="rejected", reason=reason)
                else:
                    info["status"] = "accepted"
                    parsed["recovery"] = info
                    parsed["_merged_review_audio"] = review_audio
                    return retry, parsed
        return generated, primary

    def _append_audio_turn(self, turn, parsed):
        joint = parsed.pop("_speaker_audio", None)
        if joint is not None:
            start = parsed["speaker_delivery"]["start_seconds"]
            self.history.append(replace(turn, start=start, audio=joint))
            return
        review_audio = parsed.pop("_merged_review_audio", None)
        if self._sliding_wait_review:
            # Retain original PCM for the next window, never the overlapping merged WAIT.
            # The next generation has one merged audio and no assistant history.
            raw_window = [*self._review_waits, turn]
            self.evicted_this_turn |= bool(self.history and self.history[0] is not raw_window[0])
            self.history = raw_window
            return
        if review_audio is None:
            super()._append_audio_turn(turn, parsed)
            return
        # The output guards have accepted this reply. Extend the exact review
        # prompt on the next request, including the same immutable acoustic item.
        info = parsed["recovery"]
        self.evicted_this_turn |= bool(self.history)
        self.history[:] = [replace(turn, start=info["start_seconds"], audio=review_audio)]
        info["merged_history"] = True

    def _guard_repeated(self, generated, parsed, history, pcm):
        if parsed["action"] is None or "thank_you_confirmed_after" in parsed:
            self.repeated_turns.reset()
        if not self.protocol.prefix or parsed["action"] != "DIRECT":
            return generated, parsed, history
        number = self.turn_count + 1
        kind = self.repeated_turns.observe(number, parsed["display_text"])
        if kind is None:
            return generated, parsed, history

        local_history = self._pending_repeat_audio(history)
        info = {"kind": kind, "candidate": parsed["display_text"],
                "threshold": self.repeated_turns.threshold, "matched_turns": list(self.repeated_turns.turns),
                "current_turn": number, "history_start_turn": local_history[0].number if local_history else number,
                "history_cropped": len(local_history) < len(history), "retry_wait_turns": [], "retry_attempted": False,
                "retry_text": "", "retry_seconds": 0.}
        if self.pending_speaker:
            # The prior speaker must still be released. Cropping to the local
            # WAIT suffix here would remove its original waveform and reply.
            info.update(status="suppressed", reason="speaker_pending", history_cropped=False,
                        history_start_turn=history[0].number if history else number)
            waiting = self._model_reply(WAIT, False)
            waiting["repetition"] = info
            return generated, waiting, history
        if "recovery" in parsed:
            # This candidate already used the turn's second decode. Keep the
            # primary WAIT and its full history if the cross-turn guard fires.
            parsed["recovery"].update(status="rejected", reason="cross_turn_repetition")
            info.update(status="suppressed", reason="retry_already_used", history_cropped=False,
                        history_start_turn=history[0].number if history else number)
            waiting = self._model_reply(WAIT, False)
            waiting.update(recovery=parsed["recovery"], repetition=info)
            return generated, waiting, history
        retry, corrected, next_history = self._retry_repeated(generated, parsed, local_history, pcm, info)
        if corrected.get("output_guard") or "thank_you_confirmed_after" in corrected:
            info.update(history_start_turn=history[0].number if history else number, history_cropped=False)
            return retry, corrected, history
        self._text_tail = ""
        return retry, corrected, next_history

    def _wait_start(self, history, start, end):
        """Return the start of the uninterrupted WAIT run ending just before start."""
        boundary = max(self._last_gap_end, self.verified_commit_seconds)
        while start:
            turn = history[start - 1]
            if turn.reply != WAIT or turn.start < boundary or abs(turn.end - end) > 1e-8:
                break
            start -= 1
            end = turn.start
        return start

    def _pending_repeat_audio(self, history):
        """Keep contiguous WAIT audio after the last commit or gap, with explicit WAIT replies."""
        start = self._wait_start(history, len(history), self.heard_seconds)
        return [replace(turn, omit_wait_in_prompt=False) if turn.omit_wait_in_prompt else turn
                for turn in history[start:]]

    def _retry_repeated(self, generated, parsed, history, pcm, info):
        # StreamSession.step adopts the returned history, even when the retry is suppressed.
        retry = None
        if parsed.get("truncation", {}).get("status") == "recovered":
            # A context-shortening retry has already used this turn's second decode.
            info.update(status="suppressed", reason="retry_already_used")
        else:
            started = time.perf_counter()
            try:
                messages, audios = self._context(history, pcm)
                info.update(retry_attempted=True, retry_wait_turns=[turn.number for turn in history])
                retry = self.backend.generate_with_prefix(messages, audios, DIRECT)
                corrected = self._parse_generation(retry, False)
                if corrected.get("output_guard"):
                    guard = corrected["output_guard"]
                    info.update(status="suppressed", reason=guard["reason"], retry_text=guard["before"])
                    corrected["repetition"] = info
                    return retry, corrected, history
                info["retry_text"] = corrected["display_text"]
                # A speaker marker added during a retry still refers to the same repeated words.
                retry_phrase = phrase_key(corrected["display_text"]) if corrected["action"] == "DIRECT" else ()
                if "thank_you_confirmed_after" in corrected:
                    self.repeated_turns.reset()
                if retry_phrase and retry_phrase != self.repeated_turns.phrase:
                    info["status"] = "accepted"
                    corrected["repetition"] = info
                    self.repeated_turns.observe(info["current_turn"], corrected["display_text"])
                    return retry, corrected, history
                info.update(status="suppressed", reason="still_repeated" if retry_phrase else "no_text")
            except Exception as exc:
                if isinstance(exc, MemoryError) or not getattr(self.backend, "ready", True):
                    raise
                info.update(status="error", reason=exception_message(exc))
                gap = {"status": "gap", "reason": "repetition_retry_error",
                       "error_type": type(exc).__name__, "error": info["reason"],
                       "start_seconds": self.heard_seconds, "preserve_history": True}
                return retry, {"action": None, "text": "", "display_text": "", "segments": [],
                               "truncation": gap, "repetition": info}, history
            finally:
                info["retry_seconds"] = time.perf_counter() - started
        waiting = self._model_reply(WAIT, False)
        waiting["repetition"] = info
        if "truncation" in parsed:
            waiting["truncation"] = parsed["truncation"]
            return generated, waiting, history
        return retry, waiting, history

    def verify_commit(self, through_seconds, *, verified=False):
        super().verify_commit(through_seconds, verified=verified)
        while self._review_waits and self._review_waits[0].start < self.verified_commit_seconds - 1e-8:
            self._review_waits.popleft()
            self._sliding_wait_review = False

    def _audio_slots(self):
        limit = math.ceil(self.options.window_seconds / self.options.chunk_seconds)
        return min(limit, getattr(self.backend, "max_audio_turns", None) or limit)

    def _reserve_audio_slot(self, history):
        limit = self._audio_slots()
        return history[len(history) - limit + 1:] if len(history) >= limit else history

    def _retain_speaker_tail(self, history, first, duration):
        """Avoid discarding the last DIRECT and pending waves just to round up a window cut."""
        if first > 0 and self.history[first - 1].reply.startswith(DIRECT):
            first -= 1
        cutoff = self.heard_seconds + duration - self.options.window_seconds
        while first < len(self.history) and self.history[first].start < cutoff - 1e-8:
            first += 1
        return self.history[first:] if first < len(self.history) - len(history) else history

    def _history_for_audio(self, duration):
        if self._sliding_wait_review:
            # The independently bounded review window is the entire model input.
            return self.history
        history = super()._history_for_audio(duration)
        if self.options.context_policy == "window":
            mode = self.speaker_mode(round(duration * SAMPLE_RATE))
            if mode in ("merge", "incremental"):
                # A full-window rotation may discard more turns than necessary.
                # Protect the pending span and the last DIRECT if it still fits.
                pending = self.pending_speaker
                size = pending.history_size + pending.preceding_waits
                if pending.opening:
                    return self.history[-size:] if len(history) < size else history
                return self._retain_speaker_tail(history, len(self.history) - size, duration)
            return self._reserve_audio_slot(history)
        return history

    def _decode_turn(self, history, pcm, end_of_audio, *, single_attempt=False):
        if end_of_audio and self._sliding_wait_review:
            # No new audio arrived after the independent window's WAIT.
            return None, self._model_reply(WAIT, True), history
        try:
            if single_attempt:
                generated, parsed = self._generate_turn(history, pcm, end_of_audio)
                return generated, parsed, history
            generated, parsed, selected = super()._decode_turn(history, pcm, end_of_audio)
            if parsed.get("output_guard") or "thank_you_confirmed_after" in parsed:
                return generated, parsed, history
            return generated, parsed, selected
        except Exception as exc:
            if isinstance(exc, MemoryError) or not getattr(self.backend, "ready", True):
                raise
            # The shared worker is still accepting requests. Consume this input once and
            # report the missing reply without discarding the rest of its HTTP packet.
            over_budget = isinstance(exc, ContextBudgetError)
            gap = {"status": "gap", "reason": "context_budget" if over_budget else "turn_decode_error",
                   "error_type": type(exc).__name__, "error": exception_message(exc),
                   "start_seconds": (max(self.last_text_end, self._last_gap_end, self.verified_commit_seconds)
                                     if over_budget else self.heard_seconds)}
            if not over_budget:
                gap["preserve_history"] = True
            return None, {"action": None, "text": "", "display_text": "", "segments": [],
                          "truncation": gap}, history

    def _model_reply(self, reply, end_of_audio):
        original = reply
        if isinstance(reply, str) and reply != WAIT:
            prefix = self.protocol.prefix
            # Check for an action without words, including a WAIT stop token after an empty DIRECT.
            body = reply.strip().removeprefix(prefix).strip()
            if self.protocol.speaker_changes:
                body = body.replace(SPK_CHANGE, "").strip()
            if body in ("", WAIT):
                reply = WAIT
            elif self.protocol.speaker_changes and reply.startswith(prefix) and SPK_CHANGE in reply:
                # Keep the original words and their spacing; a dangling speaker marker has no text to attach to.
                opening, *changes = reply.split(SPK_CHANGE)
                reply = opening + "".join(SPK_CHANGE + part for part in changes if part.strip())
        # Use the same canonical reply for the HTTP result and the next turn's model history.
        result = super()._model_reply(reply, end_of_audio)
        if reply != original:
            result["reply_normalization"] = "wait" if reply == WAIT else "empty_speaker_span"
        return result


def decode_json_audio(body, sample_limit):
    try:
        packet = json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(400, "Invalid JSON audio packet") from exc
    encoded = packet.get("data") if isinstance(packet, dict) else None
    if not isinstance(encoded, str) or not encoded:
        raise HTTPException(400, "Send a JSON object with a nonempty base64 string in data")
    if len(encoded) > 4 * ((sample_limit * 4 + 2) // 3):
        raise HTTPException(413, "Float32 audio packet exceeds configured duration")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise HTTPException(400, "data must contain standard base64") from exc
    if len(raw) > sample_limit * 4:
        raise HTTPException(413, "Float32 audio packet exceeds configured duration")
    if not raw or len(raw) % 4:
        raise HTTPException(400, "Decoded data must contain whole float32 samples")
    samples = np.frombuffer(raw, dtype="<f4")
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) > 1.001:
        raise HTTPException(400, "Decoded float32 samples must be finite and normalized to [-1, 1]")
    silence_fields = [key for key in ("tail_silence", "silence_ms", "trailing_silence_ms") if key in packet]
    if not silence_fields:
        return samples, None
    if len(silence_fields) > 1:
        raise HTTPException(400, "Provide only one silence measurement per audio packet")
    key = silence_fields[0]
    value = packet[key]
    scale_to_ms = 1000 if key == "tail_silence" else 1
    if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max / scale_to_ms:
        raise HTTPException(400, f"{key} must be a nonnegative number representable in finite milliseconds")
    if key == "tail_silence":
        # Decimal scaling keeps a caller's 1.001 seconds exactly at the 1001 ms boundary.
        value = float(Decimal(str(value)) * scale_to_ms)
    return samples, value


async def read_packet_body(request, sample_limit):
    media = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media == "application/json":
        # Base64 expands each three bytes to four characters. Allow a small JSON envelope.
        limit = 4 * ((sample_limit * 4 + 2) // 3) + 4096
    elif media in PCM_TYPES | WAV_TYPES:
        limit = sample_limit * 2 + (65536 if media in WAV_TYPES else 0)
    else:
        raise HTTPException(415, "Send JSON base64 float32 LE, raw PCM16 LE, or PCM16 WAV (mono, 16000 Hz)")
    declared = request.headers.get("content-length")
    if declared is not None:
        if not declared.isdecimal():
            raise HTTPException(400, "Invalid Content-Length")
        if int(declared) > limit:
            raise HTTPException(413, "Audio packet exceeds configured size limit")
    body = bytearray()
    async for piece in request.stream():
        if len(body) + len(piece) > limit:
            raise HTTPException(413, "Audio packet exceeds configured size limit")
        body.extend(piece)
    return media, body


def decode_packet(media, body, sample_limit):
    if media == "application/json":
        return decode_json_audio(body, sample_limit)
    if media in WAV_TYPES:
        if len(body) < 12 or int.from_bytes(body[4:8], "little") + 8 > len(body):
            raise HTTPException(400, "Incomplete WAV container")
        try:
            with wave.open(io.BytesIO(body), "rb") as wav:
                if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth(), wav.getcomptype()) != (
                        1, SAMPLE_RATE, 2, "NONE"):
                    raise HTTPException(415, "WAV must be mono 16000 Hz uncompressed signed PCM16")
                frames = wav.getnframes()
                if frames > sample_limit:
                    raise HTTPException(413, "WAV duration exceeds configured limit")
                body = wav.readframes(frames + 1)  # Also detect an odd trailing byte in a PCM16 data chunk.
                if len(body) != frames * 2:
                    raise HTTPException(400, "Truncated WAV data")
        except (wave.Error, EOFError, RuntimeError) as exc:
            raise HTTPException(400, "Invalid PCM16 WAV container") from exc
    if not body or len(body) % 2:
        raise HTTPException(400, "Send at least one whole PCM16 sample")
    samples = np.frombuffer(body, dtype="<i2").astype(np.float32)
    samples /= 32768.0
    return samples, None


@dataclass
class PacketRequest:
    meeting_id: str
    operation: str
    peer: Optional[str]
    archive: Optional[DebugArchive] = None
    packet_number: Optional[int] = None
    request_id: str = field(default_factory=lambda: uuid4().hex)
    started: float = field(default_factory=time.perf_counter)
    phase: str = "upload"
    final_request_id: Optional[str] = None
    active_turn: Optional[tuple[int, float]] = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None

    def elapsed_ms(self):
        return round((time.perf_counter() - self.started) * 1000, 1)

    @property
    def detailed(self):
        return self.archive is not None and self.archive.detailed

    def note(self, event, *, include_id=True, **fields):
        if self.archive is not None:
            packet = {"包": self.packet_number} if self.operation == "chunks" else {"操作": "收尾"}
            self.archive.note(event, self.request_id if include_id else None, **packet, **fields)

    def debug(self, event, **fields):
        if self.detailed:
            self.archive.event(self.request_id, event, operation=self.operation, **fields)

    def log(self, event, *, level=logging.INFO, **fields):
        try:
            request_event(event, level=level, meeting_id=self.meeting_id[:256], request_id=self.request_id,
                          operation=self.operation, peer=self.peer, **fields)
        except Exception:
            logger.exception("Could not log %s for request %s", event, self.request_id)
        self.debug(event, peer=self.peer, **fields)

    def reject(self, code, detail, reason, *, blocking_packet=None, **fields):
        body = {"detail": detail, "reason": reason, "meeting_id": self.meeting_id,
                "request_id": self.request_id, "accepted": False, **fields}
        self.log("request_rejected", level=logging.WARNING, status_code=code, reason=reason,
                 detail=detail, duration_ms=self.elapsed_ms(), **fields)
        self.debug("response", status_code=code, body=body)
        if self.archive is not None:
            row = {"HTTP": code, "原因": REJECTIONS.get(reason, detail), "错误码": reason}
            if reason in ("invalid_packet", "request_setup_failed"):
                row["详情"] = detail
            if "blocking_request_id" in fields:
                if blocking_packet is not None:
                    row["占用包"] = blocking_packet
                if "blocking_turn" in fields:
                    row["占用轮"] = fields["blocking_turn"]
                else:
                    row["占用阶段"] = "接收上传" if fields["blocking_phase"] == "upload" else "处理中"
                row["占用包已耗时_ms"] = fields["blocking_elapsed_ms"]
            else:
                row["耗时_ms"] = self.elapsed_ms()
            if "limit" in fields:
                row["已占用"] = fields["used"]
                row["上限"] = fields["limit"]
            if "last_request_id" in fields:
                row["前次请求号"] = fields["last_request_id"]
            self.note("拒绝", **row)
        raise PacketRejected(code, body, headers={"X-Request-ID": self.request_id})

    def log_processing_error(self, exc):
        self.error_type = type(exc).__name__
        self.error_message = exception_message(exc)
        stack = [f"{frame.filename}:{frame.lineno} in {frame.name}"
                 for frame in traceback.extract_tb(exc.__traceback__)]
        self.log("processing_error", level=logging.ERROR, error_type=self.error_type,
                 error=self.error_message, stack=stack)
        self.debug("exception", error_type=self.error_type, error=self.error_message, stack=stack)


@dataclass
class ClosedMeeting:
    closed_at: float
    outcome: tuple
    last_request_id: Optional[str]
    archive: Optional[DebugArchive]


@dataclass
class Meeting:
    meeting_id: str
    session: HTTPStreamSession
    touched: float
    last: object = None
    job: object = None
    last_request_id: Optional[str] = None
    archive: Optional[DebugArchive] = None
    received_samples: int = 0
    consecutive_waits: int = 0
    recording_audio: bool = False
    save_wait_audio: bool = False
    recording_review_audio: bool = False
    recent_review_audio: deque = field(default_factory=deque)
    review_audio_samples: int = 0
    flushed: bool = False
    speaker_delay_enabled: bool = True

    def resume_after_packet_error(self):
        """Discard uncertain context while keeping this meeting's clock, ID and journal."""
        old = self.session
        consumed_samples = round(old.heard_seconds * SAMPLE_RATE)
        missing = max(0, self.received_samples - consumed_samples)
        # A failed packet reserves exactly one turn, regardless of its duration.
        resume_turn = old.turn_count + int(missing > 0)
        fresh = HTTPStreamSession(old.backend, old.options, repetition_turns=old.repeated_turns.threshold,
                                  repeat_early_stop_count=old.repeat_early_stop_count)
        fresh.turn_count = resume_turn
        fresh.heard_seconds = self.received_samples / SAMPLE_RATE
        fresh._last_gap_end = fresh.heard_seconds
        fresh.last_text_end = old.last_text_end
        fresh.pending_speaker = old.pending_speaker
        self.session = fresh
        old.close()
        self.consecutive_waits = 0
        self.recent_review_audio.clear()
        self.review_audio_samples = 0

    def record_turn_audio(self, trace, turn, audio, *, model_wait, recovery=None):
        fields = {}
        self.consecutive_waits = self.consecutive_waits + 1 if model_wait else 0
        if model_wait:
            fields["连续WAIT轮数"] = self.consecutive_waits
        watch_review = self.session.wait_review_enabled
        review = recovery and recovery.get("mode") == "wait_review"
        if self.save_wait_audio and not self.recording_audio and self.consecutive_waits > WAIT_AUDIO_THRESHOLD:
            self.recording_audio = True
            if not self.recording_review_audio:
                trace.note("开始保存音频", 触发轮=turn, 连续WAIT轮数=self.consecutive_waits)

        path = None
        if self.recording_audio or self.recording_review_audio:
            path = trace.archive.write_turn_audio(turn, audio, trace.request_id, review=watch_review)
        if watch_review and not self.recording_review_audio:
            if model_wait or review:
                self.recent_review_audio.append((turn, audio, trace.request_id, path))
                self.review_audio_samples += len(audio)
                while self.review_audio_samples > 8 * SAMPLE_RATE and self.recent_review_audio:
                    self.review_audio_samples -= len(self.recent_review_audio.popleft()[1])
                if review:
                    self.recording_review_audio = True
                    files = []
                    for number, samples, request_id, existing in self.recent_review_audio:
                        if number >= recovery["start_turn"]:
                            saved = existing or trace.archive.write_turn_audio(number, samples, request_id, review=True)
                            files.append({"轮": number, "音频文件": saved})
                            if number == turn:
                                path = saved
                    trace.note("开始保存音频", 原因="连续WAIT复核", 触发轮=turn,
                               触发音频轮次=[recovery["start_turn"], turn], 回补音频=files)
            if self.recording_review_audio or not (model_wait or review):
                self.recent_review_audio.clear()
                self.review_audio_samples = 0
        if path:
            fields["音频文件"] = path
        elif self.recording_audio or self.recording_review_audio:
            fields["音频留档异常"] = "该轮 WAV 尚不可用，详情见请求日志的 debug_archive_error"
        return fields

    def step(self, trace, audio, *, final_chunk=False):
        session = self.session
        packet = (trace.packet_number or session.turn_count + 1) if self.speaker_delay_enabled else None
        if trace.archive is None:
            return session.step(audio, final_chunk=final_chunk, speaker_packet=packet)
        turn = session.turn_count + 1
        start_seconds = session.heard_seconds
        backend = session.backend
        if trace.detailed:
            start = round(session.heard_seconds * SAMPLE_RATE)
            trace.debug("turn_started", turn=turn, start_sample=start, end_sample=start + len(audio),
                        sample_rate=SAMPLE_RATE, final_chunk=final_chunk, end_of_audio=False)
        interval = [round(start_seconds, 7), round(start_seconds + len(audio) / SAMPLE_RATE, 7)]
        journal = TurnJournal(trace, session, turn, interval, review_history=session._review_waits)
        detail = (lambda event, **fields: trace.debug(event, turn=turn, **fields)) if trace.detailed else None
        kind = "wait_review" if session._sliding_wait_review else "primary"
        observer = DebugBackend(backend, detail, length_observer=journal, call_observer=journal.observe_call,
                                first_call_kind=kind)
        session.backend = observer
        started = time.perf_counter()
        try:
            with capture_decode_timings() as decodes:
                result = session.step(audio, final_chunk=final_chunk, speaker_packet=packet)
        except Exception as exc:
            recovery = session.failed_wait_review
            fields = self.record_turn_audio(trace, turn, audio, model_wait=bool(recovery), recovery=recovery)
            if recovery:
                fields["连续WAIT复核"] = wait_review_fields(recovery, "轮失败", "")
            fields["新增音频_s"] = interval
            fields["实际模型调用"] = journal.calls_with_timings(decodes)
            if observer.marked_candidates:
                fields["说话人切换"] = dict(observer.marked_candidates, 本步采纳="")
            trace.note("轮失败", 轮=turn, 动作="轮失败", 模型正文="", 原因=exception_message(exc),
                       本轮耗时_ms=round((time.perf_counter() - started) * 1000, 1), **fields)
            trace.debug("turn_error", turn=turn, error_type=type(exc).__name__, error=str(exc), decodes=decodes)
            raise
        finally:
            session.backend = backend
        change = window_change_fields(result)
        if change:
            trace.note("窗口裁剪", include_id=False, **change)
        model_wait = (result["action"] == "WAIT" and "recovery" not in result and "repetition" not in result
                      and "speaker_delivery" not in result
                      and "output_guard" not in result
                      and result.get("silence_gate", {}).get("decision") != "skip")
        row = turn_fields(result)
        latest = session.history[-1] if session.history and session.history[-1].number == turn else None
        if observer.marked_candidates:
            committed = latest.reply.removeprefix(DIRECT) if latest and result["action"] == "DIRECT" else ""
            row["说话人切换"] = dict(observer.marked_candidates, 本步采纳=committed)
        row["实际模型调用"] = journal.calls_with_timings(decodes)
        row["本步写入模型历史"] = ({"音频_s": [round(latest.start, 7), round(latest.end, 7)],
                                 "回复": latest.reply} if latest is not None else None)
        row["本轮耗时_ms"] = round((time.perf_counter() - started) * 1000, 1)
        if journal.retry is not None:
            row["重试"] = dict(journal.retry, 动作=row["动作"])
        if session.wait_review_enabled:
            review = result.get("recovery", {})
            model_wait = (result["primary_model_wait"] or
                          (review.get("phase") == "sliding" and review.get("status") == "wait"))
        row.update(self.record_turn_audio(trace, turn, audio, model_wait=model_wait, recovery=result.get("recovery")))
        if "音频文件" in row:
            row["模型正文"] = result["display_text"]
        trace.note("逐轮", include_id=False, **row)
        trace.debug("turn_finished", turn=turn, turn_result=result, decodes=decodes)
        return result

    def response_text(self, body, trace, previous, *, ending, decision):
        if not self.speaker_delay_enabled or not self.session.protocol.speaker_changes:
            return body
        outgoing = self.session.flush_speaker() if ending else decision.get("src", body)
        pending = self.session.pending_speaker
        if trace.archive and (previous or pending):
            fields = {}
            if previous:
                mode = decision.get("mode")
                if ending:
                    fields["上次暂存处理"] = "收尾释放"
                elif decision.get("deferred"):
                    fields["上次暂存处理"] = "保留暂存，再等一包"
                elif decision.get("accepted"):
                    fields["上次暂存处理"] = "合并音频解码" if mode == "merge" else "增量解码"
                else:
                    fields["上次暂存处理"] = "恢复原文"
                if "reason" in decision:
                    fields["原因"] = decision["reason"]
                if "context_direct_turn" in decision:
                    fields["重解保留DIRECT轮"] = decision["context_direct_turn"]
                    fields["合并的换人前WAIT轮"] = decision["preceding_wait_turns"]
                    if "unmerged_wait_turns" in decision:
                        fields["单条音频超限，按原轮保留的WAIT"] = decision["unmerged_wait_turns"]
                if "echo_removed" in decision:
                    fields["跳过已发送前文"] = decision["echo_removed"]
                if ending or not (decision.get("accepted") or decision.get("deferred")):
                    fields["释放的暂存正文"] = previous.text
                    if previous.opening:
                        restored = next((t for t in reversed(self.session.history)
                                         if t.number == previous.turn), None)
                        if restored:
                            fields["恢复的历史回复"] = restored.reply
            if pending:
                if pending.waited:
                    fields["下一包处理"] = ("合并未出字的音频、换人包及后续两包重解" if pending.mode == "merge"
                                            else "保留已发前文，合并后两包音频解码")
                else:
                    fields["下一包处理"] = "带完整临时回复预判是否再次换人"
            trace.note("换人回包", 上次暂存来源包=previous.source_packet if previous else None,
                       上次暂存=previous.text if previous else "", 本包模型正文=body,
                       本次返回正文=outgoing, 本包结束后暂存=pending.text if pending else "",
                       待发说话段数=int(bool(pending)), **fields)
        return outgoing

    def process(self, audio, ending, trace, silence_ms=None):
        """One admitted /chunks packet is one acoustic turn and one HTTP response."""
        turns = []
        body = ""
        code, status, error = 200, "flushed" if ending else "ok", None
        previous = self.session.pending_speaker
        try:
            if not ending:
                trace.active_turn = (self.session.turn_count + 1, time.monotonic())
                try:
                    turn = self.step(trace, audio)
                finally:
                    trace.active_turn = None
                turns.append(turn)
                if turn["action"] == "DIRECT":
                    body = turn["text"].removeprefix(self.session.protocol.prefix)
            text = self.response_text(body, trace, previous, ending=ending,
                                      decision=turns[0].get("speaker_delivery", {}) if turns else {})
        except Exception as exc:
            # Preserve a previous packet's pending speaker if this packet failed.
            text = ""
            code, status, error = 500, "error", str(exc)
            trace.log_processing_error(exc)
        gaps = [dict(turn["truncation"], turn=turn["turn"], event=turn["event"]) for turn in turns
                if turn.get("truncation", {}).get("status") == "gap"]
        for gap in gaps:
            logger.warning("Meeting %r ASR gap at %.3f-%.3f seconds (turn %d)",
                           self.meeting_id, gap["start_seconds"], gap["end_seconds"], gap["turn"])
        if gaps and status == "ok":
            status = "partial"
        action = None
        if error is None:
            if text:
                action = "DIRECT"
            elif turns and not gaps and all(turn["action"] == "WAIT" for turn in turns):
                action = "WAIT"
        payload = dict(meeting_id=self.meeting_id, status=status, action=action, text=text, turns=turns, gaps=gaps,
                       heard_seconds=self.session.heard_seconds,
                       buffered_seconds=0.0)
        if silence_ms is not None:
            payload["silence_ms"] = silence_ms
        if error is not None:
            payload["error"] = error
            payload["unprocessed_seconds"] = len(audio) / SAMPLE_RATE
        return code, payload


def create_app(backend_factory, options, *, max_meetings=16, max_in_flight=8, repetition_turns=DEFAULT_REPETITION_TURNS,
               repeat_early_stop_count=DEFAULT_REPEAT_EARLY_STOP_COUNT,
               idle_timeout_seconds=None, max_packet_seconds=8.0,
               upload_timeout_seconds=10, debug_dir=None, debug_model=None, event_log_mode="readable",
               save_wait_audio=False, speaker_delay_enabled=True):
    """Create one shared inference adapter. Legacy idle_timeout_seconds is accepted and ignored."""
    if type(repetition_turns) is not int or repetition_turns < 2:
        raise ValueError("repetition_turns must be an integer of at least 2")
    if type(speaker_delay_enabled) is not bool:
        raise ValueError("speaker_delay_enabled must be a boolean")
    if type(repeat_early_stop_count) is not int or (repeat_early_stop_count != 0 and repeat_early_stop_count < 2):
        raise ValueError("repeat_early_stop_count must be zero or at least two")
    for name, value in (("max_meetings", max_meetings), ("max_in_flight", max_in_flight)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (("max_packet_seconds", max_packet_seconds), ("upload_timeout_seconds", upload_timeout_seconds)):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if max_packet_seconds > 8:
        raise ValueError("max_packet_seconds cannot exceed 8 seconds")
    sample_limit = int(max_packet_seconds * SAMPLE_RATE)
    if sample_limit < 1:
        raise ValueError("max_packet_seconds must allow at least one PCM sample")
    active = {}
    terminal = OrderedDict()
    reserved = {}  # Maps meeting ID to the one request uploading or processing audio.
    backend = executor = None
    if event_log_mode not in ("readable", "detailed"):
        raise ValueError("event_log_mode must be readable or detailed")

    def remember_closed(key, outcome, request_id, archive):
        terminal[key] = ClosedMeeting(time.monotonic(), outcome, request_id, archive)
        while len(terminal) > 2 * max_meetings:
            terminal.popitem(last=False)

    def retire(meeting, outcome):
        active.pop(meeting.meeting_id)
        meeting.session.close()
        remember_closed(meeting.meeting_id, outcome, meeting.last_request_id, meeting.archive)

    def release_flushed(meeting, reason):
        active.pop(meeting.meeting_id)
        meeting.session.close()
        request_event("flushed_context_released", meeting_id=meeting.meeting_id, reason=reason)
        if meeting.archive is not None:
            meeting.archive.note("释放收尾后闲置上下文", 原因=reason)

    def reclaimable():
        return [meeting for key, meeting in active.items()
                if meeting.flushed and key not in reserved and meeting.job is None]

    def prune_closed_results():
        cutoff = time.monotonic() - CLOSED_RESULT_RETENTION_SECONDS
        while terminal and next(iter(terminal.values())).closed_at < cutoff:
            terminal.popitem(last=False)

    @asynccontextmanager
    async def lifespan(app):
        nonlocal backend, executor
        backend = await asyncio.to_thread(backend_factory)
        executor = ThreadPoolExecutor(max_workers=min(max_meetings, max_in_flight),
                                      thread_name_prefix="omnicommit-meeting")
        try:
            yield
        finally:
            jobs = [meeting.job for meeting in active.values() if meeting.job is not None]
            if jobs:
                await asyncio.gather(*jobs, return_exceptions=True)
            executor.shutdown(wait=True)
            for meeting in active.values():
                meeting.session.close()
            active.clear()
            terminal.clear()
            reserved.clear()
            if callable(getattr(backend, "close", None)):
                await asyncio.to_thread(backend.close)
            backend = None

    app = FastAPI(title="OmniCommit ASR", lifespan=lifespan)

    @app.exception_handler(PacketRejected)
    async def rejected_packet(request, exc):
        return JSONResponse(exc.detail, status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # The only typed request body is /end. Never log input values from validation errors.
        key = request.path_params.get("meeting_id", "")
        trace = PacketRequest(key, "end", request.client.host if request.client else None)
        owner = reserved.get(key) or active.get(key) or terminal.get(key)
        trace.archive = owner.archive if owner else None
        errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        body = {"reason": "invalid_end_signal", "detail": errors, "request_id": trace.request_id,
                "meeting_id": key, "accepted": False}
        trace.log("request_rejected", level=logging.WARNING, status_code=422, reason=body["reason"], detail=errors)
        trace.note("拒绝", HTTP=422, 原因="结束请求格式无效", 错误码=body["reason"], 详情=errors)
        return respond((422, body), trace.request_id)

    @app.get("/health")
    async def health():
        return {"ready": backend is not None and getattr(backend, "ready", True), "service": "omnicommit_asr",
                "scheduling_mode": getattr(backend, "scheduling_mode", "synchronous"),
                "backend": getattr(backend, "backend_name", type(backend).__name__),
                "enforce_eager": getattr(backend, "enforce_eager", None),
                "cudagraph_mode": getattr(backend, "cudagraph_mode", None),
                "max_new_tokens": getattr(backend, "max_new_tokens", None),
                "forced_max_new_tokens": getattr(backend, "forced_max_new_tokens", None),
                "repeat_early_stop_count": getattr(backend, "repeat_early_stop_count", repeat_early_stop_count),
                "max_context_tokens": getattr(backend, "max_context_tokens", None),
                "action_protocol": options.protocol, "context_policy": options.context_policy,
                "speaker_delay_enabled": speaker_delay_enabled, "speaker_delay_packets": int(speaker_delay_enabled),
                "speaker_delay_max_packets": 2 if speaker_delay_enabled else 0,
                "repetition_turns": repetition_turns,
                "gap_recovery": options.enable_recovery and options.protocol in ("speaker", "explicit"),
                "recovery_wait_seconds": options.recovery_wait_seconds,
                "recovery_window_seconds": HTTPStreamSession.max_input_seconds,
                "recovery_mode": "merged_audio",
                "decode_unit": "whole_packet", "window_seconds": options.window_seconds,
                "discard_seconds": options.discard_seconds,
                "max_meetings": max_meetings, "active_meetings": len(active),
                "max_in_flight": max_in_flight, "in_flight": len(reserved),
                "max_batch_size": getattr(backend, "max_batch_size", 1),
                "batch_wait_ms": getattr(backend, "batch_wait_ms", 0),
                "batch_stats": backend.stats() if hasattr(backend, "stats") else {},
                "debug_capture_configured": debug_dir is not None,
                "wait_review_audio_capture": (debug_dir is not None and options.enable_recovery
                                              and options.protocol in ("speaker", "explicit")),
                "save_wait_audio": save_wait_audio and debug_dir is not None,
                "event_log_mode": event_log_mode if debug_dir is not None else "off",
                "idle_timeout_seconds": None,
                "max_packet_seconds": max_packet_seconds, "upload_timeout_seconds": upload_timeout_seconds}

    def respond(outcome, request_id=None):
        code, body = outcome
        headers = {"Cache-Control": "no-store"}
        if request_id is not None:
            headers["X-Request-ID"] = request_id
        return JSONResponse(body, status_code=code, headers=headers)

    def empty_end(trace, *, ended=False):
        trace.log("request_finished", status_code=200, status="ended" if ended else "flushed", action=None,
                  audio_seconds=0., turns=0, src_chars=0, duration_ms=trace.elapsed_ms())
        trace.note("返回", HTTP=200, src="", post_msg_end_msg=bool(trace.final_request_id),
                   说明="会议已结束" if ended else "无待处理尾音，会议可继续",
                   整包耗时_ms=trace.elapsed_ms())
        trace.debug("response", status_code=200, body={"src": ""})
        return respond((200, {"src": ""}), trace.request_id)

    def pending(key):
        url = "/v1/meetings/" + quote(key, safe="") + "/result"
        return JSONResponse({"meeting_id": key, "status": "processing", "action": None, "result_url": url},
                            status_code=202, headers={"Location": url, "Cache-Control": "no-store"})

    def attach_archive(trace, archive, request):
        trace.archive = archive
        if trace.operation == "chunks":
            trace.packet_number = next(archive.packet_numbers)
        trace.debug("request_received", peer=trace.peer, content_type=request.headers.get("content-type"),
                    content_length=request.headers.get("content-length"))

    def reserve(trace):
        key = trace.meeting_id
        if not getattr(backend, "ready", True):
            trace.reject(503, "Model worker is unavailable", "model_unavailable")
        if key in terminal:
            closed = terminal[key]
            _, body = closed.outcome
            trace.reject(409, f"Meeting has {body['status']}. Use a new meeting_id", body["status"],
                         last_request_id=closed.last_request_id, closed_ms_ago=round((time.monotonic() - closed.closed_at) * 1000, 1))
        meeting = active.get(key)
        if key in reserved:
            blocking = reserved[key]
            turn_info = {}
            active_turn = blocking.active_turn
            if active_turn is not None:
                turn, start = active_turn
                turn_info = {"blocking_turn": turn, "blocking_turn_elapsed_ms": round((time.monotonic() - start) * 1000, 1)}
            trace.reject(409, "A packet is still being processed for this meeting", "in_flight",
                         blocking_packet=blocking.packet_number,
                         blocking_request_id=blocking.request_id, blocking_operation=blocking.operation,
                         blocking_phase=blocking.phase, blocking_elapsed_ms=blocking.elapsed_ms(), **turn_info)
        if not meeting and len(active.keys() | reserved.keys()) - len(reclaimable()) >= max_meetings:
            trace.reject(429, "Meeting capacity reached; packet not accepted", "meeting_capacity",
                         used=len(active.keys() | reserved.keys()) - len(reclaimable()), limit=max_meetings)
        if len(reserved) >= max_in_flight:
            trace.reject(429, "Inference capacity reached; packet not accepted", "inference_capacity",
                         used=len(reserved), limit=max_in_flight)
        reserved[key] = trace

    async def dispatch(meeting, pcm, ending, trace, upload_ms, silence_ms):
        submitted = time.perf_counter()
        worker_wait_ms = None

        def process_packet():
            nonlocal worker_wait_ms
            worker_wait_ms = round((time.perf_counter() - submitted) * 1000, 1)
            return meeting.process(pcm, ending, trace, silence_ms)

        try:
            meeting.received_samples += len(pcm)
            try:
                outcome = await asyncio.get_running_loop().run_in_executor(executor, process_packet)
            except Exception as exc:
                trace.log_processing_error(exc)
                outcome = (500, {"meeting_id": meeting.meeting_id, "status": "error", "action": None,
                                 "text": "", "error": str(exc), "turns": []})
            code, body = outcome
            if code >= 500:
                meeting.resume_after_packet_error()
                body.update(heard_seconds=meeting.session.heard_seconds, buffered_seconds=0.,
                            resume_turn=meeting.session.turn_count + 1, accepted=True, request_id=trace.request_id,
                            reason=("packet_processing_error" if getattr(backend, "ready", True)
                                    else "model_unavailable_during_decode"),
                            error_type=trace.error_type, error=trace.error_message or body["error"])
                trace.note("会议继续", 下一轮=body["resume_turn"], 下包起点_s=body["heard_seconds"],
                           原因="当前包处理异常，已重置转录窗口")
            meeting.last = outcome
            meeting.last_request_id = trace.request_id
            meeting.touched = time.monotonic()
            meeting.flushed = ending and code == 200
            if meeting.flushed and trace.final_request_id:
                body["status"] = "ended"
                meeting.last_request_id = trace.final_request_id
                retire(meeting, outcome)
                trace.note("会议已结束", 终止请求号=trace.final_request_id)
            trace.log("request_finished", level=logging.ERROR if code >= 500 else logging.INFO,
                      status_code=code, status=body["status"], action=body["action"],
                      audio_seconds=round(len(pcm) / SAMPLE_RATE, 6), turns=len(body["turns"]),
                      src_chars=len(body["text"]), upload_ms=upload_ms, worker_wait_ms=worker_wait_ms,
                      duration_ms=trace.elapsed_ms())
            if trace.archive is not None:
                trace.note("返回", **response_fields(code, body), 整包耗时_ms=trace.elapsed_ms())
            if trace.detailed:
                trace.debug("response", status_code=code, body={"src": body["text"]} if code == 200 else body,
                            heard_seconds=body.get("heard_seconds"), buffered_seconds=body.get("buffered_seconds"))
            return outcome
        finally:
            meeting.job = None
            reserved.pop(meeting.meeting_id, None)

    async def post(key, request, ending, *, final=False):
        trace = PacketRequest(key, "end" if ending else "chunks", request.client.host if request.client else None)
        if final:
            trace.final_request_id = trace.request_id
        if not key.strip() or len(key) > 256 or key in {".", ".."}:
            trace.reject(422, "Invalid meeting_id", "invalid_meeting_id")
        prune_closed_results()
        if debug_dir is not None:
            # A conflict may arrive while the first upload is still creating its meeting.
            owner = reserved.get(key) or active.get(key) or terminal.get(key)
            if owner is not None and owner.archive is not None:
                attach_archive(trace, owner.archive, request)
        # A flush has no new audio. Wait until its tail commits before admitting
        # the next packet so a late model reply cannot overwrite newer history.
        while (blocker := reserved.get(key)) is not None and blocker.operation == "end":
            if final and not blocker.final_request_id:
                blocker.final_request_id = trace.request_id
            code, _ = await asyncio.shield(active[key].job)
            if ending and code == 200:
                return empty_end(trace, ended=bool(blocker.final_request_id))
        if ending and key not in reserved:
            if key in terminal and terminal[key].outcome[1]["status"] == "ended":
                return empty_end(trace, ended=True)
            if key not in active and key not in terminal:
                if final:
                    remember_closed(key, (200, {"meeting_id": key, "status": "ended", "text": "", "turns": [],
                                               "action": None, "gaps": [], "heard_seconds": 0., "buffered_seconds": 0.}),
                                    trace.request_id, trace.archive)
                return empty_end(trace, ended=final)
            if key in active and active[key].flushed and not final:
                return empty_end(trace)
        reserve(trace)
        job = None
        try:
            if debug_dir is not None and not ending and trace.archive is None:
                # Publish the first admitted packet's archive before awaiting any upload bytes.
                archive = DebugArchive(debug_dir, key, trace.request_id, detailed=event_log_mode == "detailed")
                attach_archive(trace, archive, request)
            trace.log("request_started")
            if ending:
                trace.note("会议结束请求" if final else "收尾请求", post_msg_end_msg=final)
                pcm = np.empty(0, dtype=np.float32)
                silence_ms = None
                upload_ms = 0.0
            else:
                try:
                    read_start = time.perf_counter()
                    media, body = await asyncio.wait_for(read_packet_body(request, sample_limit), upload_timeout_seconds)
                    upload_ms = round((time.perf_counter() - read_start) * 1000, 1)
                    if trace.detailed:
                        trace.debug("request_body", content_type=media, body_bytes=len(body))
                    decode_start = time.perf_counter()
                    pcm, silence_ms = decode_packet(media, body, sample_limit)
                    decode_ms = round((time.perf_counter() - decode_start) * 1000, 1)
                    del body
                except asyncio.TimeoutError:
                    trace.reject(408, "Upload timed out; packet not accepted", "upload_timeout")
                except HTTPException as exc:
                    trace.reject(exc.status_code, exc.detail, "invalid_packet", detail_message=exc.detail)
            meeting = active.get(key)
            if meeting is None:
                if len(active) >= max_meetings:
                    candidates = reclaimable()
                    if not candidates:
                        trace.reject(429, "Meeting capacity reached; packet not accepted", "meeting_capacity",
                                     used=len(active), limit=max_meetings)
                    release_flushed(min(candidates, key=lambda item: item.touched), "meeting_capacity")
                session = HTTPStreamSession(backend, options, repetition_turns=repetition_turns,
                                            repeat_early_stop_count=getattr(backend, "repeat_early_stop_count",
                                                                            repeat_early_stop_count))
                meeting = active[key] = Meeting(key, session, time.monotonic(),
                                                archive=trace.archive, save_wait_audio=save_wait_audio,
                                                speaker_delay_enabled=speaker_delay_enabled)
                if trace.detailed:
                    trace.debug("session_started", model=debug_model, options=asdict(options),
                                speaker_delay_enabled=speaker_delay_enabled,
                                repetition_turns=repetition_turns,
                                backend=getattr(backend, "backend_name", type(backend).__name__),
                                max_context_tokens=getattr(backend, "max_context_tokens", None),
                                max_new_tokens=getattr(backend, "max_new_tokens", None),
                                forced_max_new_tokens=getattr(backend, "forced_max_new_tokens", None),
                                repeat_early_stop_count=session.repeat_early_stop_count)
            if trace.archive is not None and not ending:
                start = meeting.received_samples
                trace.note("收包", 录音区间_s=[start / SAMPLE_RATE, (start + len(pcm)) / SAMPLE_RATE])
                trace.debug("packet_audio", start_sample=start, end_sample=start + len(pcm),
                            sample_rate=SAMPLE_RATE, silence_ms=silence_ms, upload_ms=upload_ms, decode_ms=decode_ms)
            trace.phase = "processing"
            job = meeting.job = asyncio.create_task(dispatch(meeting, pcm, ending, trace, upload_ms,
                                                             silence_ms))
        except (ClientDisconnect, asyncio.CancelledError):
            trace.note("接收中断", 耗时_ms=trace.elapsed_ms())
            trace.log("request_interrupted", level=logging.WARNING, phase=trace.phase, duration_ms=trace.elapsed_ms())
            raise
        except HTTPException:
            raise
        except Exception as exc:
            trace.log_processing_error(exc)
            trace.reject(500, trace.error_message, "request_setup_failed", error_type=trace.error_type)
        finally:
            if job is None:
                reserved.pop(key, None)
        # A disconnected caller must not cancel work that can already have advanced the session.
        try:
            code, body = await asyncio.shield(job)
        except asyncio.CancelledError:
            trace.note("等待响应已取消", 耗时_ms=trace.elapsed_ms())
            trace.log("response_wait_cancelled", level=logging.WARNING, duration_ms=trace.elapsed_ms())
            raise
        response = respond((code, {"src": body["text"]} if code == 200 else body), trace.request_id)
        if body.get("gaps"):
            response.headers["X-ASR-Gap-Count"] = str(len(body["gaps"]))
        return response

    @app.post("/v1/meetings/{meeting_id}/chunks", summary="Transcribe one audio packet",
              response_model=Transcript,
              openapi_extra={"requestBody": {"required": True,
                  "description": "16 kHz mono audio. JSON uses base64 raw little-endian float32. Binary uses PCM16.",
                  "content": {
                      "application/json": {"schema": {"type": "object", "required": ["data"], "properties": {
                          "data": {"type": "string", "format": "byte",
                                   "description": "Standard base64 of normalized mono float32 LE samples"},
                          "tail_silence": {"type": "number", "minimum": 0,
                                  "description": "Caller-reported silence duration for this packet in seconds. "
                                                 "Recorded for diagnostics. Send only one silence field per packet."},
                          "silence_ms": {"type": "number", "minimum": 0,
                                  "description": "Alternative silence measurement in milliseconds for diagnostics."},
                          "trailing_silence_ms": {"type": "number", "minimum": 0,
                                  "description": "Legacy measurement field accepted in place of silence_ms."}}}},
                      **{media: {"schema": {"type": "string", "format": "binary"}}
                         for media in ("audio/pcm", "audio/wav", "application/octet-stream")}}}},
              responses={200: {"description": "Transcript to append now; may include a previous packet's deferred speaker text"},
                         409: {"description": "Outstanding audio request or explicitly ended meeting"},
                         429: {"description": "Capacity reached; packet was not accepted"}})
    async def chunk(meeting_id: str, request: Request):
        return await post(meeting_id, request, False)

    @app.post("/v1/meetings/{meeting_id}/end", response_model=Transcript,
              summary="Deliver pending text; post_msg_end_msg=true also closes the meeting")
    async def end(meeting_id: str, request: Request, signal: Optional[EndSignal] = None):
        return await post(meeting_id, request, True, final=signal is not None and signal.post_msg_end_msg)

    @app.get("/v1/meetings/{meeting_id}/result", include_in_schema=False)
    async def result(meeting_id: str):
        prune_closed_results()
        if meeting_id in terminal:
            return respond(terminal[meeting_id].outcome)
        meeting = active.get(meeting_id)
        if meeting is None and meeting_id not in reserved:
            raise HTTPException(404, "Unknown meeting or result has expired")
        if meeting_id in reserved or meeting.last is None:
            return pending(meeting_id)
        return respond(meeting.last)

    return app
