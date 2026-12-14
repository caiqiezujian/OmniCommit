"""One unconfirmed speaker per HTTP meeting. No waveform or word-level cuts."""
from dataclasses import dataclass

from .http_repetition import RepeatedTurns
from .protocol import SPK_CHANGE


@dataclass(frozen=True)
class SpeakerState:
    """Text guards just before the replaceable audio/reply pair."""
    tail: str
    repeats: RepeatedTurns


@dataclass(frozen=True)
class PendingSpeaker:
    source_packet: int
    turn: int
    opening: str  # Already sent, possibly including several speakers.
    text: str     # Includes the last speaker marker.
    before: SpeakerState

    @property
    def mode(self):
        return "incremental" if self.opening else "merge"


def split_speakers(body, *, continuing):
    """Return (ready, pending). Only a genuinely later marker can delay again."""
    if continuing and not body.lstrip().startswith(SPK_CHANGE):
        # The first words complete the previously deferred speaker. Carry over
        # the boundary, but never prepend that speaker's tentative words.
        body = SPK_CHANGE + body
    opening, marker, last = body.rpartition(SPK_CHANGE)
    if not marker:
        return body, ""
    if not opening.strip():
        return (body, "") if continuing else ("", body)
    return opening, marker + last
