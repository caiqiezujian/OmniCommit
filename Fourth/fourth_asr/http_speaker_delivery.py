"""Deliver a new speaker's words once they have been decoded from the held audio."""
from dataclasses import dataclass, field, replace
import time
import unicodedata
from typing import Optional

import numpy as np

from .http_output_guard import repeated_tail
from .http_repetition import phrase_key
from .protocol import DIRECT, SPK_CHANGE, WAIT
from .runtime.audio_identity import snapshot_audio
from .runtime.streaming import AudioTurn, GenerationTruncated, SAMPLE_RATE


@dataclass(frozen=True)
class SpeakerGuardState:
    text_tail: str
    last_text_end: float
    inferred_commit: float
    repetition: tuple


@dataclass(frozen=True, eq=False)
class SpeakerReviewSource:
    """The model prefix and real samples underlying the marked reply."""
    history: tuple[AudioTurn, ...]
    audio: np.ndarray
    start_seconds: float
    prior_state: Optional[SpeakerGuardState] = None
    repetition_interrupted: bool = False

    def observe_provisional(self, display_text):
        """Remember a change of words even if a later merged decode revises them."""
        if self.repetition_interrupted or not self.prior_state or not self.prior_state.repetition:
            return self
        phrase = phrase_key(display_text)
        previous = self.prior_state.repetition[-1][1]
        if phrase and phrase != phrase_key(previous):
            return replace(self, repetition_interrupted=True)
        return self


def _anchor(text):
    # Compare spoken content across changes in case, punctuation and spacing.
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold()
                   if ch.isalnum() or unicodedata.category(ch).startswith("M"))


def _select_speaker(reply, before, following_count):
    if reply == WAIT:
        if before or following_count:
            return None, "复核等待，无法核对相邻说话人"
        return "", "合并音频等待"
    parts = [s for s in reply.removeprefix(DIRECT).split(SPK_CHANGE) if s.strip()]
    n = len(before)
    if len(parts) != n + 1 + following_count:
        return None, "换人段数不符"
    for observed, expected in zip(parts[:n], before):
        if expected is None:
            continue  # Only the presence of this uncommitted speaker was observed.
        expected_words = _anchor(expected)
        if observed.strip() != expected.strip() and not (expected_words and expected_words == _anchor(observed)):
            return None, "相邻说话人正文无法对齐"
    words = parts[n]
    if not any(ch.isalnum() for ch in words):
        return None, "复核缺少正文"
    return words, "已匹配目标说话段"


@dataclass
class MergedSpeakerReply:
    source: SpeakerReviewSource
    audio: np.ndarray
    reply: Optional[str]
    error: Optional[str]
    elapsed_ms: float
    usage: dict = field(default_factory=dict)

    def select(self, before, following_count, repeat_limit):
        if self.error:
            return None, self.error
        words, detail = _select_speaker(self.reply, before, following_count)
        if words and (words.strip() == "Thank you." or repeated_tail(words, repeat_limit, final=True)):
            return None, "复核正文触发输出保护"
        return words, detail


@dataclass
class SpeakerDelivery:
    packet: Optional[int]
    start_turn: int
    text: str
    due_turn: Optional[int] = None
    release_reason: Optional[str] = None
    release_turn: Optional[int] = None
    source: Optional[SpeakerReviewSource] = None
    before: tuple[Optional[str], ...] = ()
    more_audio: list[np.ndarray] = field(default_factory=list)
    end_sample: Optional[int] = None
    gap: bool = False
    max_samples: Optional[int] = None
    over_window: bool = False
    response_prefix: str = ""

    def __post_init__(self):
        if self.source is not None:
            self.end_sample = round(self.source.start_seconds * SAMPLE_RATE) + len(self.source.audio)

    @property
    def response_text(self):
        return self.response_prefix + self.text if self.text.strip() else ""

    @property
    def end_turn(self):
        return self.start_turn + len(self.more_audio)

    def fits_window(self, extra_samples):
        if self.max_samples is None or self.source is None:
            return True
        start = round(self.source.start_seconds * SAMPLE_RATE)
        return self.end_sample + extra_samples - start <= self.max_samples

    def extend_audio(self, turn, pcm):
        if self.source is None or self.release_reason or self.gap:
            return
        if turn["action"] is None or self.end_sample != round(turn["start_seconds"] * SAMPLE_RATE):
            self.gap = True
            self.more_audio.clear()
            return
        if not self.fits_window(len(pcm)):
            self.over_window = self.gap = True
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

    def decode(self, session, extra=()):
        audio = snapshot_audio(np.concatenate([self.source.audio, *self.more_audio, *extra]))
        started = time.perf_counter()
        reply, error = None, None
        session.speaker_decode_usage = {}
        try:
            reply = session.review_speaker_audio(self.source.history, audio)
            if session.speaker_review_repeats(self.source, reply):
                error = "合并候选触发跨轮重复保护"
        except GenerationTruncated as exc:
            reply, error = exc.candidate_text, "复核解码触顶"
        except Exception as exc:
            error = f"复核失败：{type(exc).__name__}: {str(exc)[:240]}"
        return MergedSpeakerReply(self.source, audio, reply, error, (time.perf_counter() - started) * 1000,
                                  session.speaker_decode_usage)

    def release(self, reason, number, session, trace, *, following_count=0, allow_review=True, attempted=None,
                deadline_primary=False):
        if self.release_reason is not None:
            return
        self.release_reason, self.release_turn = reason, number
        if self.due_turn is None:  # Ordinary speech preceding the first marker.
            return
        source = self.source
        candidate = None
        outcome = "无可提交的合并正文"
        adopted = None
        elapsed = 0.
        if self.over_window:
            detail = "合并音频超过窗口或单段容量"
        elif not allow_review or self.gap or source is None:
            detail = "音频或前缀不完整"
        else:
            previous_active = trace.active_turn
            trace.active_turn = (number, time.monotonic())
            try:
                size = self.end_sample - round(source.start_seconds * SAMPLE_RATE)
                if attempted is None or attempted.source is not source or len(attempted.audio) != size:
                    attempted = self.decode(session)
                candidate, elapsed = attempted.reply, attempted.elapsed_ms
                words, detail = attempted.select(self.before, following_count, session.repeat_early_stop_count)
                if words is not None:
                    # A shared final chunk may contain the next speaker's first
                    # words. Only this speaker is ready for the official history.
                    committed = WAIT
                    response_prefix = ""
                    if words:
                        lead, marker, _ = candidate.removeprefix(DIRECT).partition(SPK_CHANGE)
                        first_prefix = lead + marker if marker and not lead.strip() else ""
                        # Noninitial groups follow an actual separator in the merged reply.
                        response_prefix = SPK_CHANGE if self.before else first_prefix
                        earlier = [w for w in self.before if w is not None]
                        history_prefix = first_prefix if earlier and self.before[0] is not None else response_prefix
                        committed = DIRECT + history_prefix + SPK_CHANGE.join([*earlier, words])
                    if session.adopt_speaker_review(source, attempted.audio, committed, self.start_turn, self.end_turn):
                        self.text = words
                        self.response_prefix = response_prefix
                        outcome = "采用复核正文"
                        adopted = attempted
                    else:
                        detail = "模型历史无法安全拼接"
            finally:
                trace.active_turn = previous_active
        interval = [source.start_seconds, self.end_sample / SAMPLE_RATE] if source is not None else None
        trace.note("说话人合并复核", 换人起始轮=self.start_turn, 释放轮=number, 触发=reason,
                   复核音频_s=interval, 状态=outcome, 原因=detail,
                   复核候选=candidate, 采用正文=self.text, 耗时_ms=round(elapsed, 1),
                   合并历史已采用=adopted is not None, 到期轮直接合并解码=deadline_primary,
                   **(attempted.usage if candidate is not None else {}))
        # Ready spans may wait in the HTTP delivery queue. They only need text.
        self.source = None
        self.more_audio.clear()
        return adopted
