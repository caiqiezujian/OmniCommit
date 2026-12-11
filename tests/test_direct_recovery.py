"""Verify one decode per input and stable history after an inline forced DIRECT."""
from pathlib import Path
import sys

import numpy as np
import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))
from omnicommit_asr.runtime.streaming import GenerationTruncated, SAMPLE_RATE
from omnicommit_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from omnicommit_asr.recovery import novel_continuation
from omnicommit_asr.service_session import ASRStreamOptions, ASRStreamSession


class Backend:
    def __init__(self, replies, recoveries):
        self.replies = iter(replies)
        self.recoveries = iter(recoveries)
        self.calls = []
        self.requests = []
        self.history = None

    def record(self, messages, audios, prefix):
        self.history = [m["content"] for m in messages]
        self.requests.append((prefix, [(m["role"], m["content"]) for m in messages], list(audios)))

    def generate(self, messages, audios):
        self.record(messages, audios, "")
        return {"text": next(self.replies)}

    def generate_with_prefix(self, messages, audios, prefix):
        assert prefix == DIRECT
        self.record(messages, audios, prefix)
        self.calls.append(list(audios))
        raw = next(self.recoveries)
        if isinstance(raw, Exception):
            raise raw
        return {"text": raw}


def block(value, seconds=.8):
    return np.full(round(seconds * SAMPLE_RATE), value, dtype=np.float32)


def make_session(replies, recoveries, **opts):
    backend = Backend(replies, recoveries)
    options = ASRStreamOptions(**{"protocol": "explicit", "chunk_seconds": .8, "enable_recovery": True, **opts})
    return ASRStreamSession(backend, options), backend


def test_ten_audio_inputs_use_ten_calls_and_extend_the_recovered_prompt():
    confirmed = [DIRECT + word for word in ("one", " two", " three")]
    recovered = DIRECT + " nine"
    normal = confirmed + [WAIT] * 5 + [DIRECT + " ten"]
    session, backend = make_session(normal, [recovered], chunk_seconds=1.)
    waves = [block(i / 16, 1.) for i in range(1, 11)]
    rows = [session.step(wave) for wave in waves]
    assert [r["turn"] for r in rows] == list(range(1, 11))
    assert [r["text"] for r in rows] == normal[:-1] + [recovered, normal[-1]]
    assert [prefix for prefix, _, _ in backend.requests] == [""] * 8 + [DIRECT, ""]
    messages, audios = backend.requests[8][1:]
    prefix = [item for text in confirmed for item in [("user", "<audio>"), ("assistant", text)]]
    assert messages[1:] == prefix + [("user", "<audio>")] * 6
    assert backend.requests[9][1] == messages + [("assistant", recovered), ("user", "<audio>")]
    assert len(audios) == 9 and len(backend.requests[9][2]) == 10
    for expected, actual in zip(waves[:9], audios):
        np.testing.assert_array_equal(expected, actual)
    for expected, actual in zip(waves, backend.requests[9][2]):
        np.testing.assert_array_equal(expected, actual)
    assert all("recovery" not in row for row in rows[:8])
    assert "primary_text" not in rows[8]
    stats = rows[8]["recovery"]
    assert (stats["mode"], stats["status"], stats["start_seconds"], stats["end_seconds"]) == (
        "inline", "accepted", 3, 9)


@pytest.mark.parametrize("candidate,status", [
    (DIRECT, "rejected"), (WAIT, "rejected"), (DIRECT + "!", "rejected"),
    (DIRECT + "Thank you!", "rejected"), (RuntimeError("inference failed"), "error"),
    (GenerationTruncated("vLLM", 256, 400, 256, 4096), "truncated")])
def test_failed_force_preserves_history_and_retries_only_after_new_waits(candidate, status):
    first = DIRECT + "Thank you."
    session, backend = make_session([first] + [WAIT] * 10, [candidate, DIRECT + "Recovered."],
                                    chunk_seconds=1.)
    for _ in range(6):
        session.step(block(.2, 1.))
    row = session.step(block(.3, 1.))
    assert row["recovery"]["status"] == status and row["text"] == WAIT
    assert len(backend.requests) == 7 and backend.requests[-1][0] == DIRECT
    for _ in range(5):
        assert session.step(block(.2, 1.))["text"] == WAIT
    assert [text for role, text in backend.requests[7][1] if role == "assistant"] == [first] + [WAIT] * 6
    assert session.step(block(.2, 1.))["text"] == DIRECT + "Recovered."
    assert [p for p, _, _ in backend.requests] == [""] * 6 + [DIRECT] + [""] * 5 + [DIRECT]


@pytest.mark.parametrize("required_turns,seconds", [(3, .1), (5, 2.)])
def test_count_of_normal_waits_triggers_on_next_turn_even_for_zero_pcm(required_turns, seconds):
    normal = [WAIT] * required_turns
    session, backend = make_session(normal, [DIRECT + "heard"], chunk_seconds=seconds,
                                    recovery_wait_turns=required_turns)
    for _ in range(required_turns):
        assert session.step(block(0., seconds))["text"] == WAIT
    result = session.step(block(0., seconds))
    assert result["text"] == DIRECT + "heard"
    assert [req[0] for req in backend.requests] == [""] * required_turns + [DIRECT]
    assert result["recovery"]["start_turn"] == 1
    assert result["recovery"]["end_turn"] == required_turns + 1
    assert len(backend.calls[0]) == required_turns + 1


def test_real_direct_between_waits_restarts_the_count():
    initial = [WAIT, WAIT, DIRECT + "first", WAIT, WAIT, WAIT]
    session, backend = make_session(initial, [DIRECT + "second"], recovery_wait_turns=3)
    assert [session.step(block(.1))["text"] for _ in initial] == initial
    row = session.step(block(0.))
    assert (row["text"], row["recovery"]["start_turn"], row["recovery"]["end_turn"]) == (
        DIRECT + "second", 4, 7)
    assert [r[0] for r in backend.requests] == [""] * len(initial) + [DIRECT]


def test_eos_is_not_a_sixth_audio_input():
    session, backend = make_session([WAIT] * 6, [])
    for _ in range(5):
        session.step(block(.1))
    assert session.step(end_of_audio=True)["action"] == "WAIT"
    assert backend.requests[-1][1][-1] == ("user", "<end_of_audio>") and not backend.calls


def test_no_recovery_when_disabled():
    session, backend = make_session([WAIT] * 10, [], enable_recovery=False)
    for _ in range(10):
        assert "recovery" not in session.step(block(.1))
    assert not backend.calls


def test_rollover_only_uses_the_retained_suffix_of_the_wait_streak():
    confirmed = DIRECT + "first"
    session, backend = make_session([confirmed] + [WAIT] * 5 + [WAIT], [DIRECT + "Hallo"],
                                    chunk_seconds=1., window_seconds=6., discard_seconds=3.)
    for value in range(1, 7):
        session.step(block(value / 16, 1.))
    result = session.step(block(7 / 16, 1.))
    assert result["text"] == DIRECT + "Hallo" and result["window_start_seconds"] == 3
    assert (result["recovery"]["start_turn"], result["recovery"]["end_turn"]) == (4, 7)
    assert [round(x[0] * 16) for x in backend.calls[0]] == [4, 5, 6, 7]
    assert session.step(block(8 / 16, 1.))["text"] == WAIT
    assert backend.requests[-1][1] == backend.requests[-2][1] + [
        ("assistant", DIRECT + "Hallo"), ("user", "<audio>")]


def test_overlap_is_only_removed_with_acoustic_and_lexical_evidence():
    assert novel_continuation("End now. Guten Morgen!", "End now.", has_overlap=True) == (" Guten Morgen!", None)
    assert novel_continuation("End now. Guten Morgen!", "End now.", has_overlap=False)[0] == ""
    assert novel_continuation("now, maybe", "End now.", has_overlap=True)[0] == ""


def test_inline_recovery_keeps_speaker_transcript_in_next_prompt():
    first = DIRECT + "Hello there."
    recovered = DIRECT + SPK_CHANGE + "我知道。"
    session, backend = make_session([first] + [WAIT] * 5 + [DIRECT + "下一句。"],
                                    [recovered], protocol="speaker")
    for _ in range(6):
        session.step(block(.1))
    result = session.step(block(.3))
    assert result["recovery"]["status"] == "accepted"
    assert result["text"] == recovered
    assert result["transcript_parts"] == [{"text": "我知道。", "speaker_change": True}]
    assert session.committed_tail == "Hello there. 我知道。"
    assert session.step(block(.1))["display_text"] == "下一句。"
    assert backend.history[1:] == ["<audio>", first] + ["<audio>"] * 6 + [recovered, "<audio>"]
    assert len(backend.calls) == 1
