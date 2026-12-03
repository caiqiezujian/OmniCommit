"""HTTP delivery of one speaker's words, with an optional isolated audio review."""
from dataclasses import dataclass, field
import time
import unicodedata
from typing import Optional

import numpy as np

from .http_output_guard import repeated_tail
from .protocol import DIRECT, SPK_CHANGE, WAIT
from .runtime.streaming import AudioTurn, GenerationTruncated, SAMPLE_RATE


@dataclass(frozen=True, eq=False)
class SpeakerReviewSource:
    """The model prefix and real samples underlying the marked reply."""
    history: tuple[AudioTurn, ...]
    audio: np.ndarray
    start_seconds: float


def _anchor(text):
    # Allow changes in case, punctuation and spacing in the neighbouring speaker's text.
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold()
                   if ch.isalnum() or unicodedata.category(ch).startswith("M"))


def _select_speaker(reply, before, after, original):
    if reply == WAIT:
        return None, "复核等待"
    parts = [s for s in reply.removeprefix(DIRECT).split(SPK_CHANGE) if s.strip()]
    n = len(before)
    if len(parts) != n + 1 + len(after):
        return None, "换人段数不符"
    for observed, expected in zip(parts[:n] + parts[n + 1:], before + after):
        expected_words = _anchor(expected)
        if observed.strip() != expected.strip() and not (expected_words and expected_words == _anchor(observed)):
            return None, "相邻说话人正文无法对齐"
    words = parts[n]
    if not any(ch.isalnum() for ch in words):
        return None, "复核缺少正文"
    # Preserve the original join to already delivered and future text if the
    # merged decode omitted the outer whitespace (e.g. between English words).
    if not words[0].isspace():
        words = original[:len(original) - len(original.lstrip())] + words
    if not words[-1].isspace():
        words += original[len(original.rstrip()):]
    return words, "已匹配目标说话段"


@dataclass
class SpeakerDelivery:
    packet: Optional[int]
    start_turn: int
    text: str
    due_turn: Optional[int] = None
    release_reason: Optional[str] = None
    release_turn: Optional[int] = None
    source: Optional[SpeakerReviewSource] = None
    before: tuple[str, ...] = ()
    more_audio: list[np.ndarray] = field(default_factory=list)
    end_sample: Optional[int] = None
    gap: bool = False

    def __post_init__(self):
        if self.source is not None:
            self.end_sample = round(self.source.start_seconds * SAMPLE_RATE) + len(self.source.audio)

    def extend_audio(self, turn, pcm):
        if self.source is None or self.release_reason or self.gap:
            return
        if turn["action"] is None or self.end_sample != round(turn["start_seconds"] * SAMPLE_RATE):
            self.gap = True
            self.more_audio.clear()
            return
        self.more_audio.append(pcm)
        self.end_sample += len(pcm)

    def end_before(self, start_seconds):
        """A packet-leading change in a WAIT review may own several previous WAIT chunks."""
        if self.source is None or self.gap:
            return
        stop = round(start_seconds * SAMPLE_RATE)
        if self.end_sample <= stop:
            return
        while self.more_audio and self.end_sample > stop:
            self.end_sample -= len(self.more_audio.pop())
        if self.end_sample != stop:
            self.gap = True

    def release(self, reason, number, session, trace, *, after=(), allow_review=True):
        if self.release_reason is not None:
            return
        self.release_reason, self.release_turn = reason, number
        if self.due_turn is None:  # Ordinary speech preceding the first marker.
            return
        original = self.text
        source = self.source
        candidate = None
        outcome = "采用逐轮正文"
        started = time.perf_counter()
        if not allow_review or self.gap or source is None:
            detail = "音频或前缀不完整"
        elif not self.more_audio:
            detail = "只有原轮音频"
        else:
            trace.active_turn = (number, started)
            try:
                joined = np.concatenate([source.audio, *self.more_audio])
                candidate = session.review_speaker_audio(source.history, joined)
                words, detail = _select_speaker(candidate, self.before, after, original)
                if words is not None:
                    if words.strip() == "Thank you." or repeated_tail(words, session.repeat_early_stop_count, final=True):
                        detail = "复核正文触发输出保护"
                    else:
                        self.text = words
                        outcome = "采用复核正文"
            except GenerationTruncated as exc:
                candidate = exc.candidate_text
                detail = "复核解码触顶"
            except Exception as exc:
                detail = f"复核失败：{type(exc).__name__}: {str(exc)[:240]}"
            finally:
                trace.active_turn = None
        interval = [source.start_seconds, self.end_sample / SAMPLE_RATE] if source is not None else None
        trace.note("说话人合并复核", 换人起始轮=self.start_turn, 释放轮=number, 触发=reason,
                   复核音频_s=interval, 状态=outcome, 原因=detail, 原逐轮正文=original,
                   复核候选=candidate, 采用正文=self.text, 耗时_ms=round((time.perf_counter() - started) * 1000, 1))
        # Ready spans may wait in the HTTP delivery queue. They only need text.
        self.source = None
        self.more_audio.clear()
