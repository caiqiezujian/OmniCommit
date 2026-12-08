"""Queue speaker spans for HTTP while normal decoding continues on real replies."""
from dataclasses import dataclass, field
import time
import unicodedata
from typing import Optional

import numpy as np

from .http_output_guard import repeated_tail
from .http_debug import history_log_fields
from .protocol import DIRECT, SPK_CHANGE, WAIT
from .runtime.audio_identity import snapshot_audio
from .runtime.streaming import AudioTurn, GenerationTruncated, SAMPLE_RATE


@dataclass(frozen=True)
class SpeakerGuardState:
    text_tail: str
    last_text_end: float
    inferred_commit: float
    repetition: tuple
    review_locked: bool = False


@dataclass(frozen=True, eq=False)
class SpeakerReviewSource:
    """The model prefix and real samples underlying the marked reply."""
    history: tuple[AudioTurn, ...]
    audio: np.ndarray
    start_seconds: float
    prior_state: Optional[SpeakerGuardState] = None


def _anchor(text):
    # Compare spoken content across changes in case, punctuation and spacing.
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold()
                   if ch.isalnum() or unicodedata.category(ch).startswith("M"))


def speaker_groups(body):
    """Yield (leading marker, words) while retaining literal inter-word spaces."""
    opening, *changes = body.split(SPK_CHANGE)
    if opening.strip():
        yield "", opening
    for i, words in enumerate(changes):
        prefix = opening + SPK_CHANGE if i == 0 and not opening.strip() else SPK_CHANGE
        yield prefix, words


def _requires_word_boundary(ch):
    if not (ch.isalnum() or unicodedata.category(ch).startswith("M")):
        return False
    # These scripts routinely have no spaces at a phrase boundary. Other
    # scripts, including Cyrillic and Arabic, must not split inside a word.
    name = unicodedata.name(ch, "")
    return not name.startswith(("CJK ", "IDEOGRAPHIC ", "HIRAGANA ", "KATAKANA ", "THAI "))


def unreported_groups(candidate, opening):
    """Remove only the already closed speakers from a shared starting chunk."""
    groups = list(speaker_groups(candidate))
    for _, expected in speaker_groups(opening):
        if not groups:
            raise ValueError("合并结果缺少已确认的前段")
        _, actual = groups.pop(0)
        if actual == expected or (_anchor(expected) and _anchor(actual) == _anchor(expected)):
            continue
        # The new decode can remove the tentative separator in the middle of
        # this chunk. Only strip a literal, complete opening at a word boundary.
        if actual.startswith(expected):
            tail = actual[len(expected):]
            if tail and _requires_word_boundary(tail[0]) and _requires_word_boundary(expected[-1]):
                raise ValueError("已确认的前段落在合并词语中间")
            if tail.strip():
                groups.insert(0, ("", tail))
            continue
        raise ValueError("相邻说话人正文无法对齐")
    return groups


@dataclass
class MergedSpeakerReply:
    audio: np.ndarray
    reply: Optional[str]
    error: Optional[str]
    elapsed_ms: float
    usage: dict = field(default_factory=dict)


@dataclass
class SpeakerDelivery:
    packet: Optional[int]
    start_turn: int
    text: str
    due_turn: Optional[int] = None
    release_reason: Optional[str] = None
    release_turn: Optional[int] = None
    source: Optional[SpeakerReviewSource] = None
    opening: str = ""  # Exact text before this boundary in the shared acoustic chunk.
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
    def pending(self):
        return self.due_turn is not None and self.release_reason is None

    def finish(self, reason, turn):
        self.release_reason = reason
        self.release_turn = turn
        self.source = None
        self.more_audio.clear()
        self.opening = ""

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

    def decode(self, session):
        audio = snapshot_audio(np.concatenate([self.source.audio, *self.more_audio]))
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
        return MergedSpeakerReply(audio, reply, error, (time.perf_counter() - started) * 1000,
                                  session.speaker_decode_usage)

    def review(self, reason, number, session, trace, *, allow_review=True):
        """Finalize the open tail, preserving any opening already queued for HTTP."""
        source = self.source
        attempt = None
        new_groups = []
        retained = DIRECT + self.opening if self.opening.strip() else WAIT
        canonical = retained
        adopted = False
        try:
            if self.over_window:
                raise ValueError("合并音频超过窗口或单段容量")
            if self.gap or source is None or not allow_review:
                raise ValueError("音频或前缀不完整")
            attempt = self.decode(session)
            if attempt.error:
                raise ValueError(attempt.error)
            body = session.protocol.parse_reply(attempt.reply)
            if body:
                new_groups = unreported_groups(body, self.opening)
                for _, words in new_groups:
                    if (not any(ch.isalnum() for ch in words) or words.strip() == "Thank you."
                            or repeated_tail(words, session.repeat_early_stop_count, final=True)):
                        raise ValueError("复核正文触发输出保护")
                canonical_body = self.opening + "".join(prefix + words for prefix, words in new_groups)
                canonical = DIRECT + canonical_body if canonical_body.strip() else WAIT
            adopted = session.adopt_speaker_review(source, attempt.audio, canonical, self.start_turn, number)
            if not adopted:
                raise ValueError("模型历史无法安全拼接")
            detail = "已匹配目标说话段" if new_groups else "合并音频没有新增正文"
        except ValueError as exc:
            detail = str(exc)
            new_groups = []
            canonical = retained
            session.discard_speaker_drafts(source, self.start_turn, number, retained)
        # Only accepted reviewed words from this span may leave the queue.
        groups = iter(new_groups)
        self.response_prefix, self.text = next(groups, ("", ""))
        extra = [SpeakerDelivery(self.packet, self.start_turn, words, release_reason=reason,
                                 release_turn=number, response_prefix=prefix) for prefix, words in groups]
        interval = [source.start_seconds, source.start_seconds + len(attempt.audio) / SAMPLE_RATE] if attempt else None
        rollback = {"回退后的模型历史": history_log_fields(session.history)} if trace.archive and not adopted else {}
        trace.note("说话人合并复核", 换人起始轮=self.start_turn, 释放轮=number, 触发=reason,
                   复核音频_s=interval, 状态="采用复核正文" if adopted else "无可提交的合并正文", 原因=detail,
                   复核候选=attempt.reply if attempt else None, 采用正文="".join(w for _, w in new_groups),
                   已确认的同块前文=self.opening, 新增待发正文=[p + w for p, w in new_groups],
                   合并历史已采用=adopted, 后续历史采用的回复=canonical,
                   耗时_ms=round(attempt.elapsed_ms, 1) if attempt else 0.,
                   **rollback, **(history_log_fields(source.history) if trace.archive and attempt else {}),
                   **(attempt.usage if attempt else {}))
        self.finish(reason, number)
        return extra
