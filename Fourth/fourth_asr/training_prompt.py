"""Instructions stored in Fourth training data. The SFT template reads them verbatim."""
from .protocol import DIRECT, PROTOCOLS, SPK_CHANGE, WAIT


LEGACY_SPEAKER_DIGITS = (f"Transcribe new speech. Use {DIRECT} for text, {WAIT} to wait, "
                         f"and insert {SPK_CHANGE} when the speaker changes. Use digits for numbers.")
SPEAKER_DIGITS = LEGACY_SPEAKER_DIGITS + " Transcribe in the original language. Do not translate."
FOCUSED_SPEAKER_DIGITS = (
    "Transcribe speech exactly as spoken. Always follow the language of the current speech, "
    "regardless of the language of previous transcripts. Preserve all language switches. "
    "Never translate or paraphrase.\n\n"
    f"Use {DIRECT} for new text and {WAIT} when no text is ready. "
    f"Insert {SPK_CHANGE} when the speaker or language changes. Use digits for numbers."
)
ENTITY_SPEAKER_DIGITS = (
    FOCUSED_SPEAKER_DIGITS
    + " A user turn may start with an Entity Reference list. It is a hint only: use a listed word only "
      "when it is spoken and sounds like it, never copy a listed word that is not spoken."
)
ENTITY_PREFIX = "Entity Reference: "


def audio_user_prefix(content, instruction):
    """Return the exact text before one live audio placeholder, including its newline."""
    if content == "<audio>":
        return ""
    if (instruction == ENTITY_SPEAKER_DIGITS and content.startswith(ENTITY_PREFIX)
            and content.endswith("\n<audio>")):
        hint = content[len(ENTITY_PREFIX):-len("\n<audio>")]
        if hint.strip() and not any(c in hint for c in "<>\r\n\x00"):
            return content[:-len("<audio>")]
    raise ValueError("Expected one live audio placeholder, optionally after a single Entity Reference list")


def training_system_prompt(protocol, number_format):
    if protocol.speaker_changes and number_format == "normalized":
        return SPEAKER_DIGITS
    return protocol.system_prompt(number_format)


# Existing datasets and the opt-in prompt migration share the same token inventory.
PROMPT_FORMATS = {training_system_prompt(p, mode): (p, mode) for p in PROTOCOLS.values()
                  for mode in ("normalized", "verbatim")}
PROMPT_FORMATS[LEGACY_SPEAKER_DIGITS] = (PROTOCOLS["speaker"], "normalized")
PROMPT_FORMATS[FOCUSED_SPEAKER_DIGITS] = (PROTOCOLS["speaker"], "normalized")
PROMPT_FORMATS[ENTITY_SPEAKER_DIGITS] = (PROTOCOLS["speaker"], "normalized")
