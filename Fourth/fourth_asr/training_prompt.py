"""Instructions stored in Fourth training data. The SFT template reads them verbatim."""
from .protocol import DIRECT, PROTOCOLS, SPK_CHANGE, WAIT


LEGACY_SPEAKER_DIGITS = (f"Transcribe new speech. Use {DIRECT} for text, {WAIT} to wait, "
                         f"and insert {SPK_CHANGE} when the speaker changes. Use digits for numbers.")
SPEAKER_DIGITS = LEGACY_SPEAKER_DIGITS + " Transcribe in the original language. Do not translate."


def training_system_prompt(protocol, number_format):
    if protocol.speaker_changes and number_format == "normalized":
        return SPEAKER_DIGITS
    return protocol.system_prompt(number_format)


# Both versions describe the same protocol. Validation and dataset tools can
# identify either version without rewriting the instruction read from disk.
PROMPT_FORMATS = {training_system_prompt(p, mode): (p, mode) for p in PROTOCOLS.values()
                  for mode in ("normalized", "verbatim")}
PROMPT_FORMATS[LEGACY_SPEAKER_DIGITS] = (PROTOCOLS["speaker"], "normalized")
