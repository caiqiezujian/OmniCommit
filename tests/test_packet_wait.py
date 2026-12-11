"""Verify actual HTTP model inputs at whole-packet WAIT window boundaries."""
import numpy as np
import pytest

from omnicommit_asr.http_service import HTTPStreamSession
from omnicommit_asr.protocol import DIRECT, WAIT
from omnicommit_asr.runtime.streaming import SAMPLE_RATE
from omnicommit_asr.service_session import ASRStreamOptions


class Backend:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def generate(self, messages, audios):
        self.calls.append(([msg["content"] for msg in messages if msg["role"] == "assistant"], list(audios)))
        return {"text": next(self.replies)}


def make_session(replies, **kwargs):
    backend = Backend(replies)
    session = HTTPStreamSession(backend, ASRStreamOptions(enable_recovery=True, **kwargs))
    return session, backend


def packet(seconds, marker):
    return np.full(round(seconds * SAMPLE_RATE), marker, dtype=np.float32)


@pytest.mark.parametrize(("incoming", "included"), [(6, [1, 2]), (7, [2]), (8, [2])])
def test_slide_preserves_whole_packets_and_adopts_only_successful_waveform(incoming, included):
    recovered = DIRECT + "Wir beginnen."
    session, backend = make_session([WAIT, WAIT, WAIT, recovered, DIRECT + " Weiter."])
    packets = [packet(seconds, index / 10) for index, seconds in enumerate([3, 2, incoming, 1])]
    assert "recovery" not in session.step(packets[0])
    first = session.step(packets[1])["recovery"]
    assert (first["status"], first["start_seconds"], first["end_seconds"]) == ("wait", 0, 5)
    assert len(backend.calls) == 3
    assert backend.calls[2][0] == []
    np.testing.assert_array_equal(backend.calls[2][1][0], np.concatenate(packets[:2]))
    result = session.step(packets[2])
    assert result["text"] == recovered and result["recovery"]["merged_history"]
    assert result["recovery"]["phase"] == "sliding"
    replies, audios = backend.calls[-1]
    assert replies == [] and len(audios) == 1
    np.testing.assert_array_equal(audios[0], np.concatenate([packets[i] for i in included]))
    assert session.history[0].start == (3 if incoming == 6 else 5)
    session.step(packets[3])
    assert backend.calls[-1][0] == [recovered]
    assert backend.calls[-1][1][0] is audios[0]
    assert len(backend.calls) == 5


def test_one_large_packet_and_short_next_slide_do_not_wait_for_five_new_seconds():
    session, backend = make_session([WAIT, WAIT, DIRECT + "Ready"])
    assert session.step(packet(8, .1))["recovery"]["status"] == "skipped_identical"
    assert len(backend.calls) == 1
    result = session.step(packet(.75, .2))
    assert result["recovery"]["phase"] == "sliding"
    assert (result["recovery"]["start_seconds"], result["recovery"]["end_seconds"]) == (8, 8.75)
    assert session.step(packet(1, .3))["text"] == DIRECT + "Ready"
    assert all(not prior and len(audios) == 1 for prior, audios in backend.calls)


def test_first_large_wait_after_committed_text_rechecks_clean_context():
    session, backend = make_session([DIRECT + "Hello", WAIT, DIRECT + "Bonjour"])
    session.step(packet(2, .1))
    result = session.step(packet(8, .2))
    assert result["recovery"]["status"] == "accepted"
    assert [prior for prior, _ in backend.calls] == [[], [DIRECT + "Hello"], []]
    assert (session.history[0].start, session.history[0].end) == (2, 10)


def test_irregular_packets_use_real_time_and_omit_artificial_short_tail_padding():
    session, backend = make_session([WAIT, WAIT, WAIT, DIRECT + "Ready"])
    packets = [packet(d, i / 10) for i, d in enumerate([.125, 2.5, 2.375])]
    for p in packets[:-1]:
        assert "recovery" not in session.step(p)
    assert session.step(packets[-1])["recovery"]["end_seconds"] == 5
    assert len(backend.calls) == 4
    np.testing.assert_array_equal(backend.calls[-1][1][0], np.concatenate(packets))


def test_short_direct_slide_then_new_wait_streak_has_no_stale_audio_or_counter():
    recovered = DIRECT + "Yes."
    session, backend = make_session([WAIT, recovered, WAIT, WAIT, DIRECT + "Another."])
    session.step(packet(8, .1))
    current = packet(.75, .2)
    direct = session.step(current)
    assert direct["text"] == recovered
    assert direct["recovery"]["start_seconds"] == 8
    assert not session._sliding_wait_review and not session._review_waits
    assert session.step(packet(3, .3)).get("recovery") is None
    assert backend.calls[-1][0] == [recovered]
    np.testing.assert_array_equal(backend.calls[-1][1][0], current)
    new_review = session.step(packet(2, .4))["recovery"]
    assert (new_review["start_turn"], new_review["end_turn"]) == (3, 4)
    assert (new_review["start_seconds"], new_review["end_seconds"]) == (8.75, 13.75)


def test_window_rollover_drops_only_whole_variable_length_history_pairs():
    session, backend = make_session([DIRECT + f"sentence {i}" for i in range(9)])
    for i, length in enumerate([8] * 7 + [4], 1):
        session.step(packet(length, i / 10))
    assert session.heard_seconds == 60
    result = session.step(packet(8, .9))
    assert (result["start_seconds"], result["end_seconds"]) == (60, 68)
    assert result["window_start_seconds"] == 56
    assert [(turn.start, turn.end) for turn in session.history] == [(56, 60), (60, 68)]
    replies, audios = backend.calls[-1]
    assert replies == [DIRECT + "sentence 7"] and [len(a) for a in audios] == [4 * SAMPLE_RATE, 8 * SAMPLE_RATE]


def test_initial_threshold_crossed_with_over_eight_seconds_drops_oldest_whole_packet():
    session, backend = make_session([WAIT, WAIT, DIRECT + "Good morning."])
    session.step(packet(4, .1))
    result = session.step(packet(6, .2))
    assert result["text"] == DIRECT + "Good morning."
    assert (result["recovery"]["start_seconds"], result["recovery"]["end_seconds"]) == (4, 10)
    assert backend.calls[-1][0] == []
    assert len(backend.calls[-1][1]) == 1 and len(backend.calls[-1][1][0]) == 6 * SAMPLE_RATE
