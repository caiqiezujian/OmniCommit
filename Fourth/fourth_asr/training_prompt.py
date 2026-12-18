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


def training_system_prompt(protocol, number_format):
    if protocol.speaker_changes and number_format == "normalized":
        return SPEAKER_DIGITS
    return protocol.system_prompt(number_format)


# Existing datasets and the opt-in prompt migration share the same token inventory.
PROMPT_FORMATS = {training_system_prompt(p, mode): (p, mode) for p in PROTOCOLS.values()
                  for mode in ("normalized", "verbatim")}
PROMPT_FORMATS[LEGACY_SPEAKER_DIGITS] = (PROTOCOLS["speaker"], "normalized")
PROMPT_FORMATS[FOCUSED_SPEAKER_DIGITS] = (PROTOCOLS["speaker"], "normalized")
