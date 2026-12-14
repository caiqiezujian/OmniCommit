"""Observe a single OmniCommit HTTP turn at the interface to the shared inference backend."""
import logging
import time
from uuid import uuid4

from .protocol import DIRECT, SPK_CHANGE
from .runtime.streaming import GenerationTruncated


logger = logging.getLogger(__name__)
CANDIDATE_LABELS = {
    "primary": "首次候选",
    "retry": "缩短历史重推",
    "repetition": "跨轮重复重推",
    "recovery": "连续WAIT恢复",
    "wait_review": "连续WAIT复核",
    "speaker_merge": "换人合并解码",
    "speaker_incremental": "换人增量解码",
    "speaker_fallback": "换人回退单包解码",
}


class DebugBackend:
    """Wrap one session.step() so retries and recovery refer to the same source turn."""

    def __init__(self, backend, callback=None, *, length_observer=None, call_observer=None,
                 first_call_kind="primary"):
        self.backend = backend
        self.callback = callback
        self.length_observer = length_observer
        self.call_observer = call_observer
        self.first_call_kind = first_call_kind
        self.saw_length = False
        self.primary_attempts = 0
        self.forced_attempts = 0
        self.marked_candidates = {}

    def _capture_speaker_markers(self, kind, raw):
        if isinstance(raw, str) and SPK_CHANGE in raw:
            self.marked_candidates[CANDIDATE_LABELS[kind]] = raw.removeprefix(DIRECT)

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def _record(self, event, **fields):
        try:
            self.callback(event, **fields)
        except Exception:
            logger.exception("Failed to record ASR debug event %s", event)

    def _observe_call(self, kind, messages, audios, prefix, raw, error):
        if self.call_observer is not None:
            try:
                self.call_observer(kind, messages, audios, prefix, raw, error)
            except Exception:
                logger.exception("Failed to summarize ASR model call")

    def generate(self, messages, audios):
        kind = self.first_call_kind
        if self.primary_attempts and kind in ("speaker_merge", "speaker_incremental"):
            kind = "speaker_fallback"
        elif self.primary_attempts:
            kind = "retry" if self.saw_length else "wait_review"
        self.primary_attempts += 1
        return self._call(messages, audios, kind, prefix="")

    def generate_with_prefix(self, messages, audios, prefix):
        kind = "repetition" if self.primary_attempts or self.forced_attempts else "recovery"
        self.forced_attempts += 1
        return self._call(messages, audios, kind, prefix)

    def _call(self, messages, audios, kind, prefix):
        if self.callback:
            ref = {"call_id": uuid4().hex, "kind": kind}
            self._record("model_call", **ref, backend=getattr(self.backend, "backend_name", type(self.backend).__name__),
                         messages=messages, audio_samples=[len(wave) for wave in audios], prefix=prefix)
        # Includes the time spent waiting for BatchBackend as well as model generation.
        started = time.perf_counter()
        failure = None
        try:
            if prefix:
                reply = self.backend.generate_with_prefix(messages, audios, prefix)
            else:
                reply = self.backend.generate(messages, audios)
        except Exception as exc:
            failure = exc
            self._observe_call(kind, messages, audios, prefix, getattr(exc, "candidate_text", None), exc)
            self.saw_length |= isinstance(exc, GenerationTruncated)
            if self.callback:
                fields = {"finish_reason": "length", **exc.as_dict()} if isinstance(exc, GenerationTruncated) else {}
                self._record("model_error", **ref, error_type=type(exc).__name__, error=str(exc),
                             elapsed_ms=round((time.perf_counter() - started) * 1000, 3), **fields)
            raise
        finally:
            if self.saw_length and self.length_observer:
                try:
                    self.length_observer(self.primary_attempts + self.forced_attempts, kind, messages, audios,
                                         prefix, failure, round((time.perf_counter() - started) * 1000, 1))
                except Exception:
                    logger.exception("Failed to journal a length-limited decode")
        # Capture the returned text before protocol parsing, including invalid tags,
        # leading spaces, and the supplied prefix for a forced decode.
        raw = reply.get("text") if isinstance(reply, dict) else reply
        early = reply.get("early_stop") if isinstance(reply, dict) else None
        if early:
            raw = early["candidate_text"]
            if prefix and not raw.startswith(prefix):
                raw = prefix + raw
        self._capture_speaker_markers(kind, raw)
        self._observe_call(kind, messages, audios, prefix, raw, None)
        if self.callback:
            metadata = ({key: reply[key] for key in ("prompt_tokens", "num_cached_tokens", "generated_tokens",
                                                     "finish_reason") if key in reply}
                        if isinstance(reply, dict) else {})
            if early:
                metadata.update(finish_reason="repeat_early_stop", generated_tokens=early["generated_tokens"])
            self._record("model_reply", **ref, raw_text=raw,
                         elapsed_ms=round((time.perf_counter() - started) * 1000, 3), **metadata)
        return reply
