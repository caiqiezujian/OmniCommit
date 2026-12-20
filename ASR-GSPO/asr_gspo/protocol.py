"""Actor prompts and reply grammar shared with the Fourth speaker-change SFT model."""
from fourth_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT, get_protocol
from fourth_asr.training_prompt import FOCUSED_SPEAKER_DIGITS, LEGACY_SPEAKER_DIGITS, SPEAKER_DIGITS

PROTOCOL = get_protocol("speaker")
parse_reply = PROTOCOL.parse_reply


def total_turns(task):
    policy = task.get("end_policy", "eof")
    if policy not in ("eof", "annotation_end"):
        raise ValueError("Unknown end_policy")
    return len(task["chunks"]) + int(policy == "eof")


def initial_messages():
    return [{"role": "system", "content": FOCUSED_SPEAKER_DIGITS},
            {"role": "user", "content": "<audio>"}]


def valid_initial_messages(messages, task):
    """New tasks must match SFT exactly. Upgrade only known older prompt versions."""
    expected = initial_messages()
    if messages == expected:
        return True
    if task.get("timing_mode") == "span-first":
        return False
    return any(messages == [{"role": "system", "content": prompt}, expected[1]]
               for prompt in (LEGACY_SPEAKER_DIGITS, SPEAKER_DIGITS))
