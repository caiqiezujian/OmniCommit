"""Speech evidence for forcing the next Fourth audio turn after consecutive WAITs."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import unicodedata

import numpy as np

from .runtime.streaming import SAMPLE_RATE
from .protocol import SPK_CHANGE, WAIT


def check_recovery_dependencies():
    try:
        import webrtcvad
    except ImportError as exc:
        raise RuntimeError("DIRECT recovery needs webrtcvad-wheels. Install the Fourth web "
                           "requirements or pass --no-recovery.") from exc
    return webrtcvad


class SpeechActivity:
    """Feed 10 ms PCM16 frames once, including across non-multiple chunk sizes."""
    frame_samples = SAMPLE_RATE // 100

    def __init__(self):
        self.reset()

    def reset(self):
        self.vad = check_recovery_dependencies().Vad(2)
        self.tail = np.array([], dtype=np.int16)

    def observe(self, audio):
        """Return (first voiced sample relative to this chunk, total voiced samples)."""
        pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype("<i2")
        carry = len(self.tail)
        pcm = np.concatenate((self.tail, pcm))
        size = self.frame_samples
        end = len(pcm) // size * size
        self.tail = pcm[end:].copy()
        first, count = None, 0
        for offset in range(0, end, size):
            frame = pcm[offset:offset + size]
            if self.vad.is_speech(frame.tobytes(), SAMPLE_RATE) and np.any(frame):
                if first is None:
                    first = offset - carry
                count += size
        return first, count


def _lexemes(text):
    """Return comparable words/characters and their end offsets in the original."""
    out = []
    start = None
    # Keep offsets into the marked string when trimming lexical overlap.
    lexical_text = text.replace(SPK_CHANGE, " " * len(SPK_CHANGE))
    for i, char in enumerate(lexical_text + " "):
        code = ord(char)
        cjk = (0x3400 <= code <= 0x9FFF or 0x3040 <= code <= 0x30FF
               or 0x20000 <= code <= 0x2FA1F)
        if char.isalnum() and not cjk:
            if start is None:
                start = i
            continue
        if start is not None:
            if unicodedata.category(char).startswith("M"):
                continue
            out.append((unicodedata.normalize("NFKC", text[start:i]).casefold(), i))
            start = None
        if cjk and char.isalnum():
            out.append((char, i + 1))
    return out


def novel_continuation(candidate, previous, *, has_overlap):
    """Keep candidate spelling and whitespace; exact lexical overlap only."""
    new = _lexemes(candidate)
    if not new:
        return "", "no_words"
    old = _lexemes(previous)
    words = [word for word, _ in new]
    prior = [word for word, _ in old]
    for count in range(min(len(new), len(old)), 0, -1):
        if prior[-count:] != words[:count]:
            continue
        if count == len(words):
            return "", "already_committed"
        # A common single word or a single CJK character is ambiguous; do
        # not append a duplicate or silently delete a genuine repetition.
        if count == 1 or not has_overlap:
            return "", "ambiguous_overlap"
        end = new[count - 1][1]
        for char in previous[old[-1][1]:]:
            if char.isspace() or end == len(candidate) or candidate[end] != char:
                break
            end += 1
        return candidate[end:], None
    return candidate, None


@dataclass(frozen=True)
class WaitEvidence:
    start: int
    end: int
    onset: int | None
    voiced: int


class VoicedWaitRecovery:
    """Track VAD evidence for real WAITs. Selection consumes it before the next decode."""

    def __init__(self, options, activity=None):
        self.options = options
        self.activity = activity if activity is not None else SpeechActivity()
        self.reset()

    def reset(self):
        self.wait_count = 0
        self.evidence = deque()

    @property
    def first_voice(self):
        return next((e.onset / SAMPLE_RATE for e in self.evidence if e.voiced), None)

    @property
    def voiced_samples(self):
        return sum(e.voiced for e in self.evidence)

    def on_gap(self):
        self.reset()
        try:
            if hasattr(self.activity, "reset"):
                self.activity.reset()
        except Exception as exc:
            self._disable_activity("reset", exc)

    def _disable_activity(self, operation, exc):
        self.activity = None
        self.reset()
        logging.getLogger(__name__).warning(
            "Disabled optional WAIT recovery for this session after speech activity %s failed: %s",
            operation, exc, exc_info=True)

    def observe(self, session, result):
        if self.activity is None:
            return
        turn = session.history[-1]
        start, end = round(turn.start * SAMPLE_RATE), round(turn.end * SAMPLE_RATE)
        # The padding on a final short turn supplies no speech evidence.
        audio = turn.audio[:end - start]
        try:
            first, count = self.activity.observe(audio)
        except Exception as exc:
            self._disable_activity("observe", exc)
            result["recovery_activity_error"] = type(exc).__name__
            return
        if (self.options.context_policy == "rolling" and result["action"] == "WAIT"
                and not count and len(audio) >= SpeechActivity.frame_samples):
            if np.max(np.abs(audio)) <= .005 and np.mean(np.square(audio)) <= 1e-6:
                session.quiet_waits.add(turn.start)
        if (result["action"] != "WAIT" or result.get("recovery") or result.get("reply_normalization")
                or result.get("truncation", {}).get("status") == "gap"):
            self.reset()
            return
        if self.evidence and self.evidence[-1].end != start:
            self.reset()
        # VAD frames can straddle turns. Never credit samples from a
        # preceding DIRECT or an evicted turn to this turn's speech.
        if count:
            count = min(end - start, max(0, int(count) + min(0, int(first))))
        onset = start + max(0, int(first)) if count else None
        self.wait_count += 1
        self.evidence.append(WaitEvidence(start, end, onset, count))
        cutoff = max(end - round(self.options.recovery_window_seconds * SAMPLE_RATE),
                     round(session.history[0].start * SAMPLE_RATE))
        while self.evidence and self.evidence[0].start < cutoff:
            self.evidence.popleft()

    def select_start(self, history, end_seconds, *, verified_through=0.0):
        """Return the first complete pending audio turn to include in a forced decode."""
        if (self.wait_count < self.options.recovery_wait_turns or not history or not self.evidence
                or not self.evidence[-1].voiced):
            return None
        cutoff = max(round(verified_through * SAMPLE_RATE),
                     round(end_seconds * SAMPLE_RATE) - round(self.options.recovery_window_seconds * SAMPLE_RATE))
        start_index = len(history)
        voiced = 0
        for item, evidence in zip(reversed(history), reversed(self.evidence)):
            if (item.reply != WAIT or item.omit_wait_in_prompt or evidence.start < cutoff
                    or round(item.start * SAMPLE_RATE) != evidence.start
                    or round(item.end * SAMPLE_RATE) != evidence.end):
                break
            start_index -= 1
            voiced += evidence.voiced
        if voiced < round(self.options.recovery_voiced_seconds * SAMPLE_RATE) or start_index == len(history):
            return None
        self.reset()
        return start_index
