"""Verify one decode per input and stable history after an inline forced DIRECT."""
from pathlib import Path
import sys

import numpy as np
import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))
from fourth_asr.runtime.streaming import GenerationTruncated, SAMPLE_RATE
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.recovery import SpeechActivity, novel_continuation
from fourth_asr.service_session import FourthStreamOptions, FourthStreamSession


class Activity:
    def observe(self, pcm):
        voiced = np.flatnonzero(np.abs(pcm) > .01)
        return (int(voiced[0]), len(voiced)) if len(voiced) else (None, 0)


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
    options = FourthStreamOptions(**{"protocol": "explicit", "chunk_seconds": .8, "enable_recovery": True, **opts})
    return FourthStreamSession(backend, options, activity=Activity()), backend


@pytest.mark.parametrize("primary", [DIRECT + "primary", WAIT])
def test_faulty_speech_activity_cannot_lose_successful_primary_turns(primary, caplog):
    class BrokenActivity:
        calls = 0

        def observe(self, audio):
            self.calls += 1
            raise RuntimeError("voice detector unavailable")

    detector = BrokenActivity()
    session, backend = make_session([primary, WAIT, DIRECT + "next"], [])
    session.recovery.activity = detector
    first = session.step(block(.5))
    assert first["text"] == primary
    assert first["recovery_activity_error"] == "RuntimeError"
    assert session.step(block(.1))["text"] == WAIT
    assert session.step(block(.1))["display_text"] == "next"
    assert detector.calls == 1 and not backend.calls
    assert [t.reply for t in session.history] == [primary, WAIT, DIRECT + "next"]
    assert sum("speech activity observe failed" in record.getMessage() for record in caplog.records) == 1


def test_gap_reset_failure_disables_only_optional_speech_activity(caplog):
    class BrokenReset(Activity):
        resets = 0

        def reset(self):
            self.resets += 1
            raise OSError("detector reset failed")

    class FirstTurnTruncated(Backend):
        def generate(self, messages, audios):
            if self.history is None:
                self.history = []
                raise GenerationTruncated("vLLM", 8, 16, 8, 256)
            return super().generate(messages, audios)

    backend = FirstTurnTruncated([DIRECT + "still here", WAIT], [])
    options = FourthStreamOptions(protocol="explicit", chunk_seconds=.8, enable_recovery=True)
    detector = BrokenReset()
    session = FourthStreamSession(backend, options, activity=detector)
    assert session.step(block(.1))["truncation"]["status"] == "gap"
    assert session.step(block(.4))["display_text"] == "still here"
    assert session.step(end_of_audio=True)["action"] == "WAIT"
    assert detector.resets == 1 and session.recovery.activity is None
    assert sum("speech activity reset failed" in record.getMessage() for record in caplog.records) == 1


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
def test_failed_force_preserves_history_and_retries_only_after_new_voiced_waits(candidate, status):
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


def test_background_pause_compacts_without_forcing_speech():
    session, backend = make_session([WAIT] * 65, [], context_policy="rolling", max_pending_seconds=3.2,
                                    recent_seconds=1.6, max_context_seconds=3.2)
    for _ in range(65):
        result = session.step(block(.0002))
    assert result["vad_quiet_evicted_seconds"] > 0 and not backend.calls
    assert result["retained_audio_seconds"] <= 3.2 + 1e-8
    assert len(session.quiet_waits) <= 4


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


def test_only_retained_voiced_waits_can_trigger_after_window_eviction():
    session, backend = make_session([WAIT] * 8, [DIRECT + "Hallo"], chunk_seconds=1.,
                                    window_seconds=6., discard_seconds=3., recovery_voiced_seconds=2.4)
    for value in (.3, .3, 0., 0., 0., .3, .3, .3):
        row = session.step(block(value, 1.))
        assert row["text"] == WAIT
    assert row["window_start_seconds"] == 3
    result = session.step(block(.3, 1.))
    assert result["text"] == DIRECT + "Hallo" and len(backend.calls) == 1
    assert result["recovery"]["start_seconds"] >= 3


def test_carry_vad_frames_across_odd_chunk_and_exclude_literal_silence():
    class Vad:
        def is_speech(self, frame, rate):
            assert len(frame) == 320 and rate == 16000
            return True

    activity = SpeechActivity.__new__(SpeechActivity)
    activity.vad, activity.tail = Vad(), np.zeros(0, dtype=np.int16)
    assert activity.observe(block(.1, .009)) == (None, 0)
    assert activity.observe(block(.1, .011)) == (-144, 320)
    assert activity.observe(block(0, .01)) == (None, 0)


def test_overlap_is_only_removed_with_acoustic_and_lexical_evidence():
    assert novel_continuation("End now. Guten Morgen!", "End now.", has_overlap=True) == (" Guten Morgen!", None)
    assert novel_continuation("End now. Guten Morgen!", "End now.", has_overlap=False)[0] == ""
    assert novel_continuation("now, maybe", "End now.", has_overlap=True)[0] == ""


def test_packet_comma_updates_inline_speaker_transcript_in_next_prompt():
    first = DIRECT + "Hello there."
    recovered = DIRECT + SPK_CHANGE + "我知道。"
    corrected = DIRECT + SPK_CHANGE + "我知道，"
    session, backend = make_session([first] + [WAIT] * 5 + [DIRECT + "下一句。"],
                                    [recovered], protocol="speaker")
    for _ in range(6):
        session.step(block(.1))
    previous_text = session.committed_tail
    result = session.step(block(.3))
    assert session.apply_packet_comma(result, previous_text)
    assert result["recovery"]["status"] == "accepted"
    assert result["text"] == corrected
    assert result["transcript_parts"] == [{"text": "我知道，", "speaker_change": True}]
    assert session.committed_tail == "Hello there. 我知道，"
    assert session.step(block(.1))["display_text"] == "下一句。"
    assert backend.history[1:] == ["<audio>", first] + ["<audio>"] * 6 + [corrected, "<audio>"]
    assert len(backend.calls) == 1


def test_period_only_turn_remains_a_commit_when_changed_to_comma():
    first = DIRECT + "我知道"
    session, backend = make_session(
        [first, DIRECT + "。", WAIT], [], protocol="speaker", enable_recovery=False,
        context_policy="rolling", rolling_tail_seconds=.2,
    )
    session.step(block(.1))
    previous_text = session.committed_tail
    result = session.step(block(.2))
    watermark = session.inferred_commit_seconds
    assert session.apply_packet_comma(result, previous_text)
    assert result["action"] == "DIRECT" and result["display_text"] == "，"
    assert result["text"] == session.history[-1].reply == DIRECT + "，"
    assert result["transcript_parts"] == [{"text": "，", "speaker_change": False}]
    assert session.committed_tail == "我知道，" and session.last_text_end == result["end_seconds"]
    assert result["inferred_commit_seconds"] == session.inferred_commit_seconds == watermark

    session.step(end_of_audio=True)
    assert backend.history[1:] == ["<audio>", first, "<audio>", DIRECT + "，", "<end_of_audio>"]


def test_removing_standalone_period_restores_text_watermark_and_keeps_audio():
    session, backend = make_session(
        [DIRECT + "我知道", DIRECT + "。", WAIT], [], protocol="speaker", enable_recovery=False,
        context_policy="rolling", rolling_tail_seconds=.2,
    )
    first = session.step(block(.1))
    before = session.packet_text_state()
    result = session.step(block(.2))
    assert session.apply_packet_period(result, *before, silence_ms=80, comma_ms=450, remove_ms=150)
    assert result["action"] == "WAIT" and result["transcript_parts"] == []
    assert session.packet_text_state() == before
    assert session.last_text_end == first["end_seconds"] and session.heard_seconds == result["end_seconds"]
    assert [turn.reply for turn in session.history] == [DIRECT + "我知道", WAIT]
    session.step(end_of_audio=True)
    assert backend.history[1:] == ["<audio>", DIRECT + "我知道", "<audio>", WAIT, "<end_of_audio>"]
