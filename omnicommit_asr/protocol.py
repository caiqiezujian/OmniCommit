"""OmniCommit streaming-ASR protocols shared by data construction, SFT and serving."""

from dataclasses import dataclass

WAIT = "<|WAIT|>"
DIRECT = "<|DIRECT|>"
SPK_CHANGE = "<|SPK_CHANGE|>"
EOS = "<end_of_audio>"
# Keep the speaker prompt byte-for-byte aligned with Fourth's ENTITY_SPEAKER_DIGITS.
# Other protocols share the language policy but must not request unsupported tokens.
TRANSCRIPTION_INSTRUCTION = (
    "Transcribe speech exactly as spoken. Always follow the language of the current speech, "
    "regardless of the language of previous transcripts. Preserve all language switches. "
    "Never translate or paraphrase.\n\n"
)
DIRECT_INSTRUCTION = f"Use {DIRECT} for new text and {WAIT} when no text is ready."
PLAIN_INSTRUCTION = f"Output new text directly and use {WAIT} when no text is ready."
ENTITY_INSTRUCTION = (
    " A user turn may start with an Entity Reference list. It is a hint only: use a listed word only "
    "when it is spoken and sounds like it, never copy a listed word that is not spoken."
)
SPEAKER_SYSTEM_PROMPT = (
    f"{TRANSCRIPTION_INSTRUCTION}{DIRECT_INSTRUCTION} "
    f"Insert {SPK_CHANGE} when the speaker or language changes. Use digits for numbers.{ENTITY_INSTRUCTION}"
)


def _check_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonempty OmniCommit transcript text")
    if "<" in text or ">" in text:
        raise ValueError("Unexpected tag or reserved angle bracket in OmniCommit transcript")


@dataclass(frozen=True)
class ASRProtocol:
    name: str
    prefix: str
    speaker_changes: bool = False

    @property
    def tokens(self):
        if self.speaker_changes:
            return (WAIT, DIRECT, SPK_CHANGE)
        return (WAIT, self.prefix) if self.prefix else (WAIT,)

    def system_prompt(self, number_format="verbatim"):
        return self.meeting_system_prompt(number_format)

    def meeting_system_prompt(self, number_format="verbatim"):
        numbers = {"verbatim": "Preserve spoken numbers.", "normalized": "Use digits for numbers."}
        if number_format not in numbers:
            raise ValueError("number_format must be verbatim or normalized")
        if self.speaker_changes:
            return SPEAKER_SYSTEM_PROMPT
        action = DIRECT_INSTRUCTION if self.prefix else PLAIN_INSTRUCTION
        return f"{TRANSCRIPTION_INSTRUCTION}{action} {numbers[number_format]}{ENTITY_INSTRUCTION}"

    def parse_reply(self, reply):
        """Return exact new text, or an empty string for a standalone WAIT."""
        if reply == WAIT:
            return ""
        if not isinstance(reply, str) or not reply.startswith(self.prefix):
            raise ValueError(f"Expected {self.prefix} and transcript text, or standalone {WAIT}")
        text = reply[len(self.prefix):]
        self._validate_body(text)
        return text

    def _validate_body(self, text):
        if self.speaker_changes and isinstance(text, str) and SPK_CHANGE in text:
            opening, *changes = text.split(SPK_CHANGE)
            if opening.strip():
                _check_text(opening)
            for new_speech in changes:
                _check_text(new_speech)
        else:
            _check_text(text)

    def format_text(self, text):
        self._validate_body(text)
        return self.prefix + text

    def render_reply(self, spans, state=None):
        """Join newly completed source spans; preserve separators across turns."""
        if not spans:
            return WAIT, state
        if self.speaker_changes:
            parts = []
            for _, speaker, text in spans:
                if text.strip():
                    if state is not None and speaker != state:
                        parts.append(SPK_CHANGE)
                    state = speaker
                parts.append(text)
            return self.format_text("".join(parts)), state
        return self.format_text("".join(text for _, _, text in spans)), None

    def training_tokens(self, units):
        return set(self.tokens)

    def sort_tokens(self, inventory):
        if set(inventory) != set(self.tokens):
            raise ValueError(f"Unexpected token inventory for OmniCommit {self.name}")
        return self.tokens


PROTOCOLS = {
    "speaker": ASRProtocol("speaker", DIRECT, speaker_changes=True),
    "explicit": ASRProtocol("explicit", DIRECT),
    "plain": ASRProtocol("plain", ""),
}


def get_protocol(name):
    try:
        return PROTOCOLS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown OmniCommit protocol: {name}") from exc


def protocol_for_tokens(tokens):
    ordered = tuple(tokens)
    for protocol in PROTOCOLS.values():
        if ordered == protocol.tokens:
            return protocol
    raise ValueError(f"OmniCommit token inventory must exactly match one of {[p.tokens for p in PROTOCOLS.values()]}")


# The original module-level API names the plain protocol used by existing callers.
system_prompt = PROTOCOLS["plain"].system_prompt
parse_reply = PROTOCOLS["plain"].parse_reply
render_reply = PROTOCOLS["plain"].render_reply
training_tokens = PROTOCOLS["plain"].training_tokens
sort_tokens = PROTOCOLS["plain"].sort_tokens
