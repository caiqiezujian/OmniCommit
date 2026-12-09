"""HTTP transport for Fourth's streaming protocol. One meeting owns one acoustic history."""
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
from .http_repetition import DEFAULT_REPETITION_TURNS, RepeatedTurns, phrase_key
from .http_speaker_delivery import SpeakerDelivery, SpeakerGuardState, SpeakerReviewSource, speaker_groups
from .protocol import DIRECT, SPK_CHANGE, WAIT
from .recovery import merge_wait_audio, novel_continuation
from .runtime.audio_identity import snapshot_audio
from .runtime.streaming import AudioTurn, ContextBudgetError, GenerationTruncated, SAMPLE_RATE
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
    # HTTP can flush a short tail and then continue the same model history.
    requires_eos_after_short_tail = False

    def __init__(self, backend, options, *, repetition_turns=DEFAULT_REPETITION_TURNS,
                 repeat_early_stop_count=DEFAULT_REPEAT_EARLY_STOP_COUNT):
        super().__init__(backend, options)
        self.repeated_turns = RepeatedTurns(repetition_turns)
        self.repeat_early_stop_count = repeat_early_stop_count
        self._thank_you_wait_turn = None
        # HTTP coordinates WAIT recovery with its output guards and speaker delivery.
        self.wait_review_enabled = self.recovery is not None
        self.recovery = None
        self._review_waits = deque(maxlen=self.options.recovery_wait_turns - 1)
        self._review_locked = False
        self._sliding_wait_review = False
        self._speaker_delay_active = False
        self.failed_wait_review = None
        self.capture_speaker_review = True
        self.speaker_review_source = None
        self.speaker_decode_usage = {}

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

    def step(self, *args, speaker_pending=False, **kwargs):
        self.speaker_review_source = None
        self._speaker_delay_active = speaker_pending
        try:
            result = super().step(*args, **kwargs)
        except Exception:
            self._reset_review_window()
            raise
        finally:
            self._speaker_delay_active = False
        if result["event"] != "audio":
            self._reset_review_window()
            return result
        # Only a committed, filtered turn arms the following one. Retries within
        # this turn and other meetings must never confirm this phrase.
        self._thank_you_wait_turn = (result["turn"]
                                     if result.get("output_guard", {}).get("reason") == "exact_thank_you"
                                     else None)
        if self.wait_review_enabled:
            if self._review_locked and result["action"] == "DIRECT" and phrase_key(result["display_text"]):
                self._review_locked = False
                result["recovery_rearmed"] = True
            if speaker_pending and result.get("primary_model_wait"):
                result["wait_excluded_by_speaker_delay"] = True
            if (self._sliding_wait_review or
                    (not speaker_pending and result.get("primary_model_wait")
                     and not self._review_locked and "recovery" not in result)):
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
        self.speaker_review_source = None
        super().close()

    def review_speaker_audio(self, history, audio):
        """Decode a delivery candidate once, without committing or updating any turn state."""
        messages, audios = self._context(history, audio)
        generated = self.backend.generate(messages, audios)
        self.speaker_decode_usage = {"模型原始输出": generated.get("text") if isinstance(generated, dict) else generated}
        if isinstance(generated, dict):
            if generated.get("early_stop"):
                self.speaker_decode_usage["模型原始输出"] = generated["early_stop"]["candidate_text"]
            self.speaker_decode_usage.update({key: generated[key] for key in ("prompt_tokens", "num_cached_tokens")
                                              if generated.get(key) is not None})
        parsed = self._parse_generation(generated, end_of_audio=False)
        if parsed.get("output_guard") or (parsed["action"] == "WAIT" and parsed.get("reply_normalization")):
            raise ValueError("Speaker review candidate suppressed by output validation")
        return parsed["text"]

    def _speaker_state(self, review_locked_before_turn):
        repetition = tuple((item["turn"], item["text"]) for item in self.repeated_turns.turns)
        return SpeakerGuardState(self._text_tail, self.last_text_end, self.inferred_commit_seconds, repetition,
                                 review_locked_before_turn)

    def speaker_review_repeats(self, source, reply):
        """Test the merged answer against the evidence preceding its audio interval."""
        if reply == WAIT:
            return False
        if source.prior_state is not None:
            previous = source.prior_state.repetition
        else:
            previous = ((t.number, self.protocol.parse_reply(t.reply).replace(SPK_CHANGE, ""))
                        for t in source.history if t.reply != WAIT)
        tracker = RepeatedTurns(self.repeated_turns.threshold)
        for number, body in previous:
            tracker.observe(number, body)
        body = self.protocol.parse_reply(reply).replace(SPK_CHANGE, "")
        return tracker.observe(self.turn_count, body) is not None

    def _observe_adopted_turn(self, turn):
        if turn.reply == WAIT:
            return
        body = self.protocol.parse_reply(turn.reply)
        self._text_tail = (self._text_tail + body.replace(SPK_CHANGE, " "))[-2048:]
        self.last_text_end = turn.end
        if phrase_key(body.replace(SPK_CHANGE, "")):
            self._review_locked = False
        self.repeated_turns.observe(turn.number, body.replace(SPK_CHANGE, ""))
        if self.options.context_policy == "rolling":
            self.inferred_commit_seconds = max(self.inferred_commit_seconds, turn.end - self.options.rolling_tail_seconds)

    def _speaker_interval_can_replace_history(self, source, samples):
        start = round(source.start_seconds * SAMPLE_RATE)
        protected = round(max(self.verified_commit_seconds, self._last_gap_end) * SAMPLE_RATE)
        return (0 < len(source.audio) <= samples and start >= protected
                and (not source.history or round(source.history[-1].end * SAMPLE_RATE) <= start))

    def adopt_speaker_review(self, source, merged_pcm, reply, start_turn, end_turn):
        """Adopt the authoritative result after its final single-chunk decode."""
        start = round(source.start_seconds * SAMPLE_RATE)
        stop = start + len(merged_pcm)
        clock = round(self.heard_seconds * SAMPLE_RATE)
        if (not 0 < start_turn <= end_turn == self.turn_count or stop != clock
                or not self._speaker_interval_can_replace_history(source, len(merged_pcm))):
            return False
        self.protocol.parse_reply(reply)
        merged = AudioTurn(source.start_seconds, stop / SAMPLE_RATE, snapshot_audio(merged_pcm), reply, number=end_turn)
        self._restore_speaker_state(source.prior_state, source.history)
        self._observe_adopted_turn(merged)
        self.history = [*source.history, merged]
        self.last_gated_turn = None
        return True

    def _restore_speaker_state(self, state, history):
        self._reset_review_window()
        self._thank_you_wait_turn = None
        self.repeated_turns.reset()
        if state is not None:
            self._text_tail = state.text_tail
            self.last_text_end = state.last_text_end
            self.inferred_commit_seconds = state.inferred_commit
            self._review_locked = state.review_locked
            for number, text in state.repetition:
                self.repeated_turns.observe(number, text)
        else:
            self._text_tail = ""
            self.last_text_end = self.inferred_commit_seconds = 0.
            self._review_locked = False
            for t in history:
                self._observe_adopted_turn(t)

    def discard_speaker_drafts(self, source, start_turn, end_turn, retained_reply):
        """A failed review keeps the current PCM window and only words confirmed at the opening boundary."""
        self.protocol.parse_reply(retained_reply)
        prefix = [t for t in self.history if t.number < start_turn]
        self._restore_speaker_state(source.prior_state if source else None, prefix)
        if (source and retained_reply != WAIT
                and not any(turn.number == start_turn for turn in self.history)):
            # A window rotation can remove the shared chunk. Its already-delivered
            # opening still counts as spoken text, without reintroducing its audio.
            end = source.start_seconds + len(source.audio) / SAMPLE_RATE
            self._observe_adopted_turn(AudioTurn(source.start_seconds, end, source.audio,
                                                 retained_reply, number=start_turn))
        for i, turn in enumerate(self.history):
            if turn.number < start_turn:
                continue
            if turn.number <= end_turn:
                reply = retained_reply if turn.number == start_turn else WAIT
                clean = replace(turn, reply=reply, omit_wait_in_prompt=False)
                self.history[i] = clean
                if self.last_gated_turn is turn:
                    self.last_gated_turn = clean
                turn = clean
            self._observe_adopted_turn(turn)
        if source and source.start_seconds < self._last_gap_end and self.last_text_end <= self._last_gap_end:
            # The decode gap broke textual/repetition continuity. Rolling back
            # guesses must not revive the earlier echo evidence across that gap.
            self._text_tail = ""
            self.repeated_turns.reset()

    def _decode_live_audio(self, history, pcm, source_samples):
        review_locked_before_turn = self._review_locked
        sliding = self._sliding_wait_review and not self._speaker_delay_active
        if sliding:
            primary_wait = False
            generated, parsed = self._review_wait(None, None, history, pcm, source_samples)
        else:
            generated, parsed, history = self._decode_turn(history, pcm, False)
            primary_wait = (parsed["action"] == "WAIT" and "output_guard" not in parsed
                            and "reply_normalization" not in parsed and "truncation" not in parsed)
            if (primary_wait and self.wait_review_enabled and not self._speaker_delay_active and not self._review_locked
                    and len(self._review_waits) == self.options.recovery_wait_turns - 1):
                generated, parsed = self._review_wait(generated, parsed, history, pcm, source_samples)
        state = (self._speaker_state(review_locked_before_turn)
                 if self.capture_speaker_review and parsed["action"] == "DIRECT" else None)
        generated, parsed, history = self._guard_repeated(generated, parsed, history, pcm)
        review = parsed.get("recovery", {})
        merged_wait = review.get("input_mode") == "merged_audio" and parsed["action"] == "WAIT"
        self._sliding_wait_review = merged_wait and (sliding or review["status"] in ("wait", "skipped_identical"))
        if merged_wait:
            self._review_locked = False
            if not self._sliding_wait_review:
                # An invalid first review is not a natural WAIT and must not lock
                # this meeting out of recovery for the rest of a silent streak.
                review["recount_from_turn"] = self.turn_count + 2
        if self.capture_speaker_review and parsed["action"] == "DIRECT" and SPK_CHANGE in parsed["text"]:
            if self.speaker_review_source is None:
                prefix = history
                truncation = parsed.get("truncation", {})
                if truncation.get("status") == "recovered":
                    # Non-window retention can keep more turns than the retry actually heard.
                    count = truncation["retry_history_turns"]
                    prefix = history[-count:] if count else ()
                if parsed.get("repetition", {}).get("status") == "accepted":
                    state = None  # Forced repetition recovery already discarded the preceding conversation.
                self.speaker_review_source = SpeakerReviewSource(tuple(prefix), pcm[:source_samples], self.heard_seconds,
                                                                 state)
            else:
                self.speaker_review_source = replace(self.speaker_review_source, prior_state=state)
        else:
            # A cross-turn guard may have suppressed a marked WAIT-review candidate.
            self.speaker_review_source = None
        # A delayed HTTP response never changes what the subsequent audio hears.
        parsed["primary_model_wait"] = primary_wait
        return generated, parsed, history

    def _review_wait(self, generated, primary, history, pcm, source_samples):
        prior = list(self._review_waits)
        self._review_locked = True
        sliding = primary is None
        number = self.turn_count + 1
        merged = self.options.recovery_mode == "merged_audio"
        info = {"mode": "wait_review", "input_mode": self.options.recovery_mode, "merged_history": False,
                "phase": "sliding" if sliding else "initial",
                "wait_threshold": self.options.recovery_wait_turns,
                "start_turn": prior[0].number if prior else number, "end_turn": number,
                "start_seconds": prior[0].start if prior else self.heard_seconds,
                "end_seconds": self.heard_seconds + source_samples / SAMPLE_RATE,
                "retry_text": ""}
        if sliding:
            primary = self._model_reply(WAIT, False)
        else:
            info["primary_text"] = primary["text"]
        primary["recovery"] = info
        # These are the actual committed AudioTurn objects from this session.
        # The same sequence and current PCM imply byte-identical inputs.
        same_items = len(prior) == len(history) and all(a is b for a, b in zip(prior, history))
        if not sliding and same_items and (not merged or not prior):
            info.update(status="skipped_identical", reason="same_prompt")
            return generated, primary

        try:
            if merged:
                review_audio = merge_wait_audio(prior, pcm, source_samples)
                messages, audios = self._context([], review_audio)
            else:
                messages, audios = self._context(prior, pcm)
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
                if merged:
                    self._review_locked = False  # The replacement session can count new audio after this gap.
                raise
            if isinstance(exc, (ValueError, KeyError, TypeError)):
                info["status"] = "rejected"
            elif not sliding and isinstance(exc, (OSError, RuntimeError)) and not isinstance(exc, ContextBudgetError):
                # No model decision was available. Start a fresh WAIT group on
                # the next audio turn, without retrying any of this group's audio.
                self._review_locked = False
                info["recount_from_turn"] = number + 1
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
                _, reason = novel_continuation(candidate, self.committed_tail, has_overlap=False)
                if reason:
                    info.update(status="rejected", reason=reason)
                else:
                    info["status"] = "accepted"
                    parsed["recovery"] = info
                    if self.capture_speaker_review and SPK_CHANGE in candidate:
                        # Both WAIT-review modes started fresh. The candidate may cover all
                        # pending WAITs, even when the primary history retained them as turns.
                        block = review_audio if merged else merge_wait_audio(prior, pcm, source_samples)
                        length = round((info["end_seconds"] - info["start_seconds"]) * SAMPLE_RATE)
                        self.speaker_review_source = SpeakerReviewSource((), block[:length], info["start_seconds"])
                    if merged:
                        parsed["_merged_review_audio"] = review_audio
                    return retry, parsed
        return generated, primary

    def _append_audio_turn(self, turn, parsed):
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
        if self._speaker_delay_active:
            # A clean-context repetition retry would replace the very prefix needed
            # by the pending speaker span. Its scheduled review already has the PCM.
            info.update(status="suppressed", reason="speaker_review_pending", history_cropped=False,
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

    def _pending_repeat_audio(self, history):
        """Keep contiguous WAIT audio after the last commit or gap, with explicit WAIT replies."""
        start = len(history)
        end = self.heard_seconds
        boundary = max(self._last_gap_end, self.verified_commit_seconds)
        while start:
            turn = history[start - 1]
            if turn.reply != WAIT or turn.start < boundary or abs(turn.end - end) > 1e-8:
                break
            start -= 1
            end = turn.start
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

    def _history_for_audio(self, duration):
        if self._sliding_wait_review and not self._speaker_delay_active:
            # The independently bounded review window is the entire model input.
            return self.history
        history = super()._history_for_audio(duration)
        if self.options.context_policy == "window":
            # Frequent short flushes can fill the audio slots before the time window.
            limit = math.ceil(self.options.window_seconds / self.options.chunk_seconds)
            limit = min(limit, getattr(self.backend, "max_audio_turns", None) or limit)
            if len(history) >= limit:
                return history[len(history) - limit + 1:]
        return history

    def _decode_turn(self, history, pcm, end_of_audio):
        if end_of_audio and self._sliding_wait_review:
            # No new audio arrived after the independent window's WAIT.
            return None, self._model_reply(WAIT, True), history
        try:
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
    tail: np.ndarray = None
    last: object = None
    job: object = None
    last_request_id: Optional[str] = None
    archive: Optional[DebugArchive] = None
    received_samples: int = 0
    tail_silence_ms: Optional[float] = None
    consecutive_waits: int = 0
    recording_audio: bool = False
    save_wait_audio: bool = False
    recording_review_audio: bool = False
    recent_review_audio: deque = field(init=False)
    flushed: bool = False
    speaker_delay_enabled: bool = True
    speaker_delay_turns: int = 2
    # Closed speaker spans in HTTP order, optionally followed by one open span.
    pending_delivery: deque = field(default_factory=deque)

    def __post_init__(self):
        self.recent_review_audio = deque(maxlen=self.session.options.recovery_wait_turns)
        self.session.capture_speaker_review = self.speaker_delay_enabled and self.session.protocol.speaker_changes

    def resume_after_packet_error(self):
        """Discard uncertain context while keeping this meeting's clock, ID and journal."""
        old = self.session
        consumed_samples = round(old.heard_seconds * SAMPLE_RATE)
        missing = max(0, self.received_samples - consumed_samples)
        step = round(old.options.chunk_seconds * SAMPLE_RATE)
        # A failure can happen before decoding, after committing a turn or during EOS.
        # Count only the accepted audio that has not already advanced the stream.
        resume_turn = old.turn_count + (missing + step - 1) // step
        fresh = HTTPStreamSession(old.backend, old.options, repetition_turns=old.repeated_turns.threshold,
                                  repeat_early_stop_count=old.repeat_early_stop_count)
        fresh._review_locked = old._review_locked
        fresh.capture_speaker_review = old.capture_speaker_review
        fresh.turn_count = resume_turn
        fresh.heard_seconds = self.received_samples / SAMPLE_RATE
        fresh._last_gap_end = fresh.heard_seconds
        fresh.last_text_end = old.last_text_end
        self.session = fresh
        old.close()
        self.tail = None
        self.tail_silence_ms = None
        self.consecutive_waits = 0
        self.recent_review_audio.clear()
        if self.pending_delivery and self.pending_delivery[-1].pending:
            self.pending_delivery.pop()  # Its acoustic prefix belongs to the failed session.

    def record_legacy_audio(self, trace, turn, *, model_wait):
        pcm = self.session.current_turn_audio
        if pcm is None:  # EOS and failures before a valid audio input was prepared.
            return {}
        fields = {}
        self.consecutive_waits = self.consecutive_waits + 1 if model_wait else 0
        if model_wait:
            fields["连续WAIT轮数"] = self.consecutive_waits
        if not self.save_wait_audio:
            return fields
        if not self.recording_audio:
            if self.consecutive_waits <= WAIT_AUDIO_THRESHOLD:
                return fields
            self.recording_audio = True
            trace.note("开始保存音频", 触发轮=turn, 连续WAIT轮数=self.consecutive_waits)
        path = trace.archive.write_turn_audio(turn, pcm, trace.request_id)
        if path:
            fields["音频文件"] = path
        else:
            fields["音频留档异常"] = "该轮 WAV 尚不可用，详情见请求日志的 debug_archive_error"
        return fields

    def record_turn_audio(self, trace, turn, audio, *, model_wait, recovery=None):
        fields = self.record_legacy_audio(trace, turn, model_wait=model_wait)
        if not self.session.wait_review_enabled:
            return fields
        review = recovery and recovery.get("mode") == "wait_review"
        if self.recording_review_audio:
            path = trace.archive.write_turn_audio(turn, audio, trace.request_id, review=True)
        elif model_wait or review:
            # Retain immutable input across model-window eviction. A short tail's
            # source WAV ends at the actual sample count, before any model padding.
            pcm = self.session.current_turn_audio
            self.recent_review_audio.append((turn, pcm[:len(audio)], trace.request_id))
            if not review:
                return fields
            self.recording_review_audio = True
            files = []
            for number, samples, request_id in self.recent_review_audio:
                if number >= recovery["start_turn"]:
                    path = trace.archive.write_turn_audio(number, samples, request_id, review=True)
                    files.append({"轮": number, "音频文件": path})
            self.recent_review_audio.clear()
            trace.note("开始保存音频", 原因="连续WAIT复核", 触发轮=turn,
                       触发音频轮次=[recovery["start_turn"], turn], 回补音频=files)
            path = files[-1]["音频文件"]
        else:
            self.recent_review_audio.clear()
            return fields
        if "音频文件" in fields:
            fields["旧版音频文件"] = fields.pop("音频文件")
        if path:
            fields["音频文件"] = path
        else:
            fields["音频留档异常"] = "该轮 WAV 尚不可用，详情见请求日志的 debug_archive_error"
        return fields

    def step(self, trace, audio, *, final_chunk=False):
        session = self.session
        span = self.pending_delivery[-1] if self.pending_delivery else None
        speaker_pending = span is not None and span.pending
        if trace.archive is None:
            return session.step(audio, final_chunk=final_chunk, speaker_pending=speaker_pending)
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
        observer = DebugBackend(backend, detail, length_observer=journal, call_observer=journal.observe_call,
                                first_call_kind="wait_review" if session._sliding_wait_review and not speaker_pending
                                else "primary")
        session.backend = observer
        started = time.perf_counter()
        try:
            with capture_decode_timings(enabled=trace.detailed) as decodes:
                result = session.step(audio, final_chunk=final_chunk, speaker_pending=speaker_pending)
        except Exception as exc:
            recovery = session.failed_wait_review
            fields = self.record_turn_audio(trace, turn, audio, model_wait=bool(recovery), recovery=recovery)
            if recovery:
                fields["连续WAIT复核"] = wait_review_fields(recovery, "轮失败", "")
            fields["新增音频_s"] = interval
            fields["实际模型调用"] = journal.calls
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
                      and "output_guard" not in result
                      and result.get("silence_gate", {}).get("decision") != "skip")
        row = turn_fields(result)
        if observer.marked_candidates:
            committed = result["text"].removeprefix(DIRECT) if result["action"] == "DIRECT" else ""
            row["说话人切换"] = dict(observer.marked_candidates, 本步采纳=committed)
        row["实际模型调用"] = journal.calls
        latest = session.history[-1] if session.history and session.history[-1].number == turn else None
        row["本步写入模型历史"] = ({"音频_s": [round(latest.start, 7), round(latest.end, 7)],
                                 "回复": latest.reply} if latest is not None else None)
        row["本轮耗时_ms"] = round((time.perf_counter() - started) * 1000, 1)
        if journal.retry is not None:
            row["重试"] = dict(journal.retry, 动作=row["动作"])
        if session.wait_review_enabled:
            review = result.get("recovery", {})
            model_wait = ((result["primary_model_wait"] or
                           (review.get("phase") == "sliding" and review.get("status") == "wait"))
                          and not result.get("wait_excluded_by_speaker_delay"))
            if result.get("wait_excluded_by_speaker_delay"):
                row["WAIT计数说明"] = "换人暂存中，本轮不计入连续WAIT复核"
        row.update(self.record_turn_audio(trace, turn, audio, model_wait=model_wait, recovery=result.get("recovery")))
        if "音频文件" in row:
            row["模型正文"] = result["display_text"]
        trace.note("逐轮", include_id=False, **row)
        trace.debug("turn_finished", turn=turn, turn_result=result, decodes=decodes)
        return result

    def observe_speakers(self, turn, trace, pcm, source):
        queue = self.pending_delivery
        number = turn["turn"]
        active = queue[-1] if queue and queue[-1].pending else None
        body = turn["text"].removeprefix(DIRECT) if turn["action"] == "DIRECT" else ""
        opening = ""
        previous_chunk_words = ""
        for prefix, words in speaker_groups(body):
            if prefix:
                if active is not None:
                    active.finish("已遇到后续换人", number)
                    trace.note("换人提前交付", 轮=number, 上一段起始轮=active.start_turn,
                               本轮划给前一人的正文=previous_chunk_words, 上一段就绪正文=active.response_text,
                               本轮保留在模型里的回复=turn["text"], 新人首段=words)
                options = self.session.options
                window = options.window_seconds if options.context_policy == "window" else options.max_context_seconds
                item_limit = getattr(self.session.backend, "max_audio_seconds", None)
                limit = min(window, item_limit) if item_limit is not None else window
                active = SpeakerDelivery(trace.packet_number, number, words, due_turn=number + self.speaker_delay_turns,
                                         source=source, opening=opening, max_samples=round(limit * SAMPLE_RATE),
                                         response_prefix=prefix)
                if source is not None and len(source.audio) > active.max_samples:
                    active.over_window = active.gap = True
                queue.append(active)
            elif queue and (queue[-1].text or queue[-1].pending):
                queue[-1].text += words
            else:
                if queue:
                    queue.pop()  # A prior review ended in WAIT and has nothing to deliver.
                queue.append(SpeakerDelivery(trace.packet_number, number, words))
            opening += prefix + words
            previous_chunk_words = words
        # A marker on this round, including one halfway through it, starts a
        # fresh span. Its captured source already contains this round's audio.
        if active is not None and active.start_turn < number:
            active.extend_audio(turn, pcm)
            if number >= active.due_turn:
                queue.extend(active.review("已到配置释放轮", number, self.session, trace))

    def response_text(self, turns, trace, had_queue, *, flush=False, failed=False):
        """A chunks response drains one ready speaker; an end response drains all."""
        if not self.speaker_delay_enabled or not self.session.protocol.speaker_changes:
            return "".join(turn["text"].removeprefix(self.session.protocol.prefix)
                           for turn in turns if turn["action"] == "DIRECT")

        queue = self.pending_delivery
        if not queue:
            return ""
        drain_all = flush or (failed and any(turn["display_text"] for turn in turns))
        if (drain_all or failed) and queue[-1].pending:
            queue.extend(queue[-1].review("收尾" if flush else "部分结果", self.session.turn_count,
                                          self.session, trace, allow_review=not failed))
        delivered = []
        while queue and (drain_all or (not failed and not queue[0].pending)):
            ready = queue.popleft()
            if ready.response_text:
                delivered.append(ready)
                if not drain_all:
                    break
        while queue and not queue[0].pending and not queue[0].response_text:
            queue.popleft()
        outgoing = "".join(span.response_text for span in delivered)

        if trace.archive and (had_queue or queue or any(s.due_turn for s in delivered)):
            fields = {}
            if delivered:
                fields.update(释放原因=delivered[0].release_reason or "逐轮正文已就绪",
                              触发释放轮=delivered[0].release_turn or delivered[0].start_turn)
            if queue and queue[-1].pending:
                fields.update(换人暂存起始轮=queue[-1].start_turn, 计划释放轮=queue[-1].due_turn)
            fields["已就绪段数"] = len(queue) - int(bool(queue and queue[-1].pending))
            if queue:
                first = queue[0]
                fields["下一待发段"] = {"来源包": first.packet, "起始轮": first.start_turn,
                                     "状态": "等待后续换人或到期" if first.pending else "已就绪，等下一次回包",
                                     "当前正文": first.response_text}
            trace.note("换人延迟回包", 配置等待轮数=self.speaker_delay_turns,
                       本次返回正文=outgoing, 已发送段来源轮=[s.start_turn for s in delivered],
                       待发说话段数=len(queue), **fields)
        return outgoing

    def process(self, audio, ending, trace, silence_ms=None):
        """Worker thread only. Never submit short intermediate packets as final model turns."""
        if self.tail is not None:
            if ending:
                silence_ms = self.tail_silence_ms
            audio = np.concatenate((self.tail, audio))
            self.tail = None
            self.tail_silence_ms = None
        step_samples = round(self.session.options.chunk_seconds * SAMPLE_RATE)
        packet_start_sample = round(self.session.heard_seconds * SAMPLE_RATE)
        offset = 0
        turns = []
        had_queue = bool(self.pending_delivery)
        try:
            while len(audio) - offset >= step_samples or (ending and offset < len(audio)):
                stop = min(len(audio), offset + step_samples)
                at_packet_end = stop == len(audio)
                chunk = audio[offset:stop]
                trace.active_turn = (self.session.turn_count + 1, time.monotonic())
                try:
                    result = self.step(trace, chunk, final_chunk=ending and at_packet_end)
                    if self.session.capture_speaker_review:
                        pcm = self.session.current_turn_audio[:len(chunk)]
                        self.observe_speakers(result, trace, pcm, self.session.speaker_review_source)
                        self.session.speaker_review_source = None
                except Exception:
                    if self.recording_review_audio and stop < len(audio):
                        path = trace.archive.write_unprocessed_audio(audio[stop:], trace.request_id)
                        trace.note("未推理音频", 失败轮=trace.active_turn[0], 音频文件=path,
                                   未推理音频_s=[(packet_start_sample + stop) / SAMPLE_RATE,
                                              (packet_start_sample + len(audio)) / SAMPLE_RATE])
                    raise
                finally:
                    trace.active_turn = None
                turns.append(result)
                offset = stop
            if offset < len(audio):
                self.tail = audio[offset:].copy()
                self.tail_silence_ms = silence_ms
            status = "flushed" if ending else ("ok" if turns else "buffered")
            code, error = 200, None
        except Exception as exc:
            # Some earlier turns in this same HTTP packet may have committed.
            # Preserve them for the caller. Dispatch will reset the uncertain window.
            code, status, error = 500, "error", str(exc)
            trace.log_processing_error(exc)
        text = self.response_text(turns, trace, had_queue, flush=ending and code == 200, failed=code >= 500)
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
                       buffered_seconds=self.tail.size / SAMPLE_RATE if self.tail is not None else 0.0)
        if silence_ms is not None:
            payload["silence_ms"] = silence_ms
        if error is not None:
            payload["error"] = error
            payload["unprocessed_seconds"] = (len(audio) - offset) / SAMPLE_RATE
        return code, payload


def create_app(backend_factory, options, *, max_meetings=16, max_in_flight=8, repetition_turns=DEFAULT_REPETITION_TURNS,
               repeat_early_stop_count=DEFAULT_REPEAT_EARLY_STOP_COUNT,
               idle_timeout_seconds=None, max_packet_seconds=8.0,
               upload_timeout_seconds=10, debug_dir=None, debug_model=None, event_log_mode="readable",
               save_wait_audio=False, speaker_delay_enabled=True, speaker_delay_turns=2):
    """Create one shared inference adapter. Legacy idle_timeout_seconds is accepted and ignored."""
    if type(repetition_turns) is not int or repetition_turns < 2:
        raise ValueError("repetition_turns must be an integer of at least 2")
    if type(speaker_delay_enabled) is not bool:
        raise ValueError("speaker_delay_enabled must be a boolean")
    if type(speaker_delay_turns) is not int or speaker_delay_turns < 1:
        raise ValueError("speaker_delay_turns must be a positive integer")
    if type(repeat_early_stop_count) is not int or (repeat_early_stop_count != 0 and repeat_early_stop_count < 2):
        raise ValueError("repeat_early_stop_count must be zero or at least two")
    for name, value in (("max_meetings", max_meetings), ("max_in_flight", max_in_flight)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (("max_packet_seconds", max_packet_seconds), ("upload_timeout_seconds", upload_timeout_seconds)):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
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
                                      thread_name_prefix="fourth-meeting")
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

    app = FastAPI(title="Fourth meeting ASR", lifespan=lifespan)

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
        return {"ready": backend is not None and getattr(backend, "ready", True), "service": "fourth_http",
                "scheduling_mode": getattr(backend, "scheduling_mode", "synchronous"),
                "backend": getattr(backend, "backend_name", type(backend).__name__),
                "max_new_tokens": getattr(backend, "max_new_tokens", None),
                "forced_max_new_tokens": getattr(backend, "forced_max_new_tokens", None),
                "repeat_early_stop_count": getattr(backend, "repeat_early_stop_count", repeat_early_stop_count),
                "max_context_tokens": getattr(backend, "max_context_tokens", None),
                "action_protocol": options.protocol, "context_policy": options.context_policy,
                "speaker_delay_enabled": speaker_delay_enabled, "speaker_delay_turns": speaker_delay_turns,
                "repetition_turns": repetition_turns,
                "gap_recovery": options.enable_recovery and options.protocol in ("speaker", "explicit"),
                "recovery_wait_turns": options.recovery_wait_turns,
                "recovery_mode": options.recovery_mode,
                "chunk_seconds": options.chunk_seconds, "window_seconds": options.window_seconds,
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
                                                speaker_delay_enabled=speaker_delay_enabled,
                                                speaker_delay_turns=speaker_delay_turns)
                if trace.detailed:
                    trace.debug("session_started", model=debug_model, options=asdict(options),
                                speaker_delay_enabled=speaker_delay_enabled, speaker_delay_turns=speaker_delay_turns,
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
                            sample_rate=SAMPLE_RATE, silence_ms=silence_ms, upload_ms=upload_ms, decode_ms=decode_ms,
                            buffered_before_samples=0 if meeting.tail is None else len(meeting.tail))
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
              summary="Flush buffered audio; post_msg_end_msg=true also closes the meeting")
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
