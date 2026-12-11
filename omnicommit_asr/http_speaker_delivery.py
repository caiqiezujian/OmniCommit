"""HTTP-only speaker delivery; keep at most the last marked span for one packet."""
from dataclasses import dataclass
from typing import Optional

from .protocol import SPK_CHANGE


@dataclass
class SpeakerOutbox:
    text: str = ""
    source_packet: Optional[int] = None

    def deliver(self, body, packet, *, flush=False):
        previous = self.text
        opening, marker, last = body.rpartition(SPK_CHANGE)
        if marker and not flush:
            if not opening.strip():
                marker = opening + marker
                opening = ""
            self.text = marker + last
            self.source_packet = packet
            return previous + opening
        self.text = ""
        self.source_packet = None
        return previous + body
