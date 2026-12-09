"""Prepare audio windows and validate text for consecutive WAIT recovery."""
import unicodedata

import numpy as np

from .protocol import SPK_CHANGE, WAIT
from .runtime.audio_identity import snapshot_audio
from .runtime.streaming import SAMPLE_RATE


def merge_wait_audio(prior, pcm, source_samples):
    """Join real samples in turn order; padding in a short chunk is not elapsed time."""
    if not prior:
        return pcm
    parts = [turn.audio[:round((turn.end - turn.start) * SAMPLE_RATE)] for turn in prior]
    merged = np.concatenate([*parts, pcm[:source_samples]])
    if len(merged) < len(pcm):
        merged = np.pad(merged, (0, len(pcm) - len(merged)))
    return snapshot_audio(merged)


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


class WaitRecovery:
    def __init__(self, options):
        self.required_turns = options.recovery_wait_turns
        self.reset()

    def reset(self):
        self.wait_count = 0
        self.last_end_sample = None

    def observe(self, session, result):
        if (result["action"] != "WAIT" or result.get("recovery")
                or result.get("truncation", {}).get("status") == "gap"):
            self.reset()
            return
        turn = session.history[-1]
        start = round(turn.start * SAMPLE_RATE)
        if self.last_end_sample != start:
            self.wait_count = 0
        self.wait_count += 1
        self.last_end_sample = round(turn.end * SAMPLE_RATE)

    def select_start(self, history, *, verified_through=0.0):
        """Select the contiguous part of this WAIT streak still present in the prompt."""
        if self.wait_count < self.required_turns:
            return None
        expected_end = self.last_end_sample
        confirmed = round(verified_through * SAMPLE_RATE)
        index = len(history)
        for _ in range(min(self.wait_count, len(history))):
            turn = history[index - 1]
            start = round(turn.start * SAMPLE_RATE)
            if (turn.reply != WAIT or turn.omit_wait_in_prompt
                    or start < confirmed or round(turn.end * SAMPLE_RATE) != expected_end):
                break
            index -= 1
            expected_end = start
        if index == len(history):
            return None
        self.reset()
        return index
