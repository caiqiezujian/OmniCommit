"""Check the audio and prompt used to review and adopt one speaker's words."""
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("fastapi")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.http_service import HTTPStreamSession
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.runtime.streaming import GenerationTruncated
from fourth_asr.service_session import FourthStreamOptions


class Backend:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def generate(self, messages, audios):
        self.calls.append(([m["content"] for m in messages if m["role"] == "assistant"], tuple(audios)))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return {"text": reply}


def samples(value, count=16000):
    return np.full(count, value / 100, dtype="f4")


@pytest.mark.parametrize("mode", ["per_turn", "merged_audio"])
def test_marked_wait_review_source_uses_all_pending_real_samples(mode):
    mark = DIRECT + "Old." + SPK_CHANGE + "New."
    backend = Backend([DIRECT + "Start", WAIT, WAIT, mark, DIRECT + "Changed."])
    session = HTTPStreamSession(backend, FourthStreamOptions(enable_recovery=True, recovery_wait_turns=2,
                                                            recovery_mode=mode))
    session.step(samples(1))
    session.step(samples(2, 1600), final_chunk=True)
    session.step(samples(3))
    source = session.speaker_review_source
    assert source.history == () and source.start_seconds == 1
    np.testing.assert_array_equal(source.audio, np.concatenate([samples(2, 1600), samples(3)]))
    main_history = session.history.copy()
    assert session.review_speaker_audio(source.history, source.audio) == DIRECT + "Changed."
    assert backend.calls[-1][0] == []
    assert session.turn_count == 3 and session.committed_tail.endswith("New.")
    assert session.history == main_history and session.history[-1].reply == mark


@pytest.mark.parametrize("policy", ["window", "verified"])
def test_source_uses_exact_retry_prefix_under_both_retention_policies(policy):
    first, anchor = DIRECT + "One.", DIRECT + "Two."
    tagged = DIRECT + SPK_CHANGE + "Three."
    backend = Backend([first, anchor, GenerationTruncated("test", 8, 16, 8, 256), tagged, WAIT])
    session = HTTPStreamSession(backend, FourthStreamOptions(context_policy=policy))
    for i in range(1, 4):
        session.step(samples(i))
    source = session.speaker_review_source
    assert [t.reply for t in source.history] == [anchor]
    assert session.review_speaker_audio(source.history, source.audio) == WAIT
    before, after = backend.calls[-2:]
    assert before[0] == after[0] == [anchor]
    for a, b in zip(before[1], after[1]):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("aggregate", [DIRECT + "Hello, ", WAIT])
def test_final_single_chunk_precedes_merge_and_next_prompt_uses_only_the_authoritative_pair(aggregate):
    intro = DIRECT + "Intro."
    tagged = DIRECT + SPK_CHANGE + "Hello, "
    deadline = DIRECT + "Anna"
    backend = Backend([intro, tagged, WAIT, deadline, aggregate, DIRECT + "Next."])
    session = HTTPStreamSession(backend, FourthStreamOptions(enable_recovery=True, recovery_wait_turns=2))
    session.step(samples(1))
    assert session.step(samples(2))["text"] == tagged
    source = session.speaker_review_source
    session.step(samples(3), speaker_pending=True)
    assert session.step(samples(4), speaker_pending=True)["text"] == deadline
    assert backend.calls[-1][0] == [intro, tagged, WAIT]
    joined = np.concatenate([samples(2), samples(3), samples(4)])
    assert session.review_speaker_audio(source.history, joined) == aggregate
    assert backend.calls[-1][0] == [intro]
    assert session.adopt_speaker_review(source, joined, aggregate, 2, 4)
    assert [(t.start, t.end, t.number, t.reply) for t in session.history] == [
        (0., 1., 1, intro), (1., 4., 4, aggregate)]
    assert not session._review_waits
    assert session.last_text_end == (1. if aggregate == WAIT else 4.)
    assert session.committed_tail == ("Intro." if aggregate == WAIT else "Intro.Hello, ")
    assert session.turn_count == 4 and session.heard_seconds == 4.
    session.step(samples(5))
    prior, audios = backend.calls[-1]
    assert prior == [intro, aggregate]
    assert [len(pcm) for pcm in audios] == [16000, 48000, 16000]
    np.testing.assert_array_equal(audios[1], joined)


@pytest.mark.parametrize("retained", [WAIT, DIRECT + "old"])
def test_discard_rejected_review_keeps_all_audio_and_only_the_shared_opening(retained):
    intro = DIRECT + "Start."
    mark = DIRECT + ("" if retained == WAIT else "old") + SPK_CHANGE + "draft"
    model = Backend([intro, mark, DIRECT + " more", WAIT, DIRECT + "fresh"])
    session = HTTPStreamSession(model, FourthStreamOptions())
    session.step(samples(1))
    session.step(samples(2))
    source = session.speaker_review_source
    session.step(samples(3), speaker_pending=True)
    session.step(samples(4), speaker_pending=True)
    assert model.calls[-1][0] == [intro, mark, DIRECT + " more"]
    original_audio = [id(t.audio) for t in session.history]
    session.discard_speaker_drafts(source, 2, 4, retained)
    assert [id(t.audio) for t in session.history] == original_audio
    assert session.committed_tail == ("Start." if retained == WAIT else "Start.old")
    assert session.last_text_end == (1. if retained == WAIT else 2.)
    session.step(samples(5))
    assert model.calls[-1][0] == [intro, retained, WAIT, WAIT]


@pytest.mark.parametrize("opening", ["", "old"])
def test_failed_merge_after_window_rotation_cannot_reintroduce_evicted_audio_or_unpublished_words(opening):
    session = HTTPStreamSession(Backend([DIRECT + "Intro.", DIRECT + opening + SPK_CHANGE + "draft",
                                         DIRECT + "more", WAIT, WAIT]),
                                FourthStreamOptions(window_seconds=2, discard_seconds=2))
    session.step(samples(1))
    session.step(samples(2))
    source = session.speaker_review_source
    session.step(samples(3), speaker_pending=True)
    session.step(samples(4), speaker_pending=True)
    session.discard_speaker_drafts(source, 2, 4, DIRECT + opening if opening else WAIT)
    assert [(t.number, t.reply) for t in session.history] == [(3, WAIT), (4, WAIT)]
    assert session.committed_tail == "Intro." + opening
    assert session.last_text_end == (2. if opening else 1.)


@pytest.mark.parametrize("mode", ["per_turn", "merged_audio"])
def test_failed_speaker_review_keeps_actual_wait_review_audio_and_shared_opening(mode):
    intro = DIRECT + "Intro."
    marked = DIRECT + "old" + SPK_CHANGE + "draft"
    backend = Backend([intro, *([WAIT] * 5), marked, DIRECT + "extra", WAIT, WAIT])
    session = HTTPStreamSession(backend, FourthStreamOptions(enable_recovery=True, recovery_wait_turns=5,
                                                            recovery_mode=mode))
    for i in range(1, 7):
        session.step(samples(i))
    source = session.speaker_review_source
    assert source.start_seconds == 1 and len(source.audio) == 5 * 16000
    session.step(samples(7), speaker_pending=True)
    session.step(samples(8), speaker_pending=True)
    input_ranges = [(t.start, t.end) for t in session.history]
    session.discard_speaker_drafts(source, 6, 8, DIRECT + "old")
    assert [(t.start, t.end) for t in session.history] == input_ranges
    session.step(samples(9))
    expected = ([intro, WAIT, WAIT, WAIT, WAIT] if mode == "per_turn" else []) + [DIRECT + "old", WAIT, WAIT]
    assert backend.calls[-1][0] == expected
    assert session.committed_tail == "Intro.old"


def test_guarded_review_does_not_consume_or_substitute_the_next_audio_decode():
    backend = Backend([DIRECT, DIRECT + "Thank you.", WAIT, DIRECT + "Normal"])
    session = HTTPStreamSession(backend, FourthStreamOptions())
    for rejected in [DIRECT, DIRECT + "Thank you."]:
        with pytest.raises(ValueError, match="suppressed"):
            session.review_speaker_audio((), samples(1))
        assert session.speaker_decode_usage["模型原始输出"] == rejected
    assert session.review_speaker_audio((), samples(1)) == WAIT
    with pytest.raises(ValueError):
        session.step(np.zeros(0, dtype="f4"))
    assert session.step(samples(1))["text"] == DIRECT + "Normal"


def test_rollback_does_not_revive_text_guard_state_across_decode_gap():
    session = HTTPStreamSession(Backend([DIRECT + "Intro.", DIRECT + SPK_CHANGE + "draft",
                                         RuntimeError("model later resumed")]), FourthStreamOptions())
    session.step(samples(1))
    session.step(samples(2))
    source = session.speaker_review_source
    assert session.step(samples(3), speaker_pending=True)["action"] is None
    session.discard_speaker_drafts(source, 2, 3, WAIT)
    assert [t.reply for t in session.history] == [DIRECT + "Intro.", WAIT, WAIT]
    assert session.committed_tail == "" and not session.repeated_turns.turns


def test_cross_turn_repetition_during_speaker_delay_does_not_replace_primary_audio_history():
    first = DIRECT + "Intro."
    marked = DIRECT + SPK_CHANGE + "Repeat."
    backend = Backend([first, marked, DIRECT + "Repeat.", DIRECT + "New."])
    session = HTTPStreamSession(backend, FourthStreamOptions(), repetition_turns=2)
    session.step(samples(1))
    session.step(samples(2))
    guarded = session.step(samples(3), speaker_pending=True)
    assert guarded["text"] == WAIT
    assert guarded["repetition"]["reason"] == "speaker_review_pending"
    assert not guarded["repetition"]["retry_attempted"]
    session.step(samples(4), speaker_pending=True)
    assert backend.calls[-1][0] == [first, marked, WAIT]


@pytest.mark.parametrize("boundary", ["verified", "gap"])
def test_adoption_checks_source_clock_and_protected_boundary(boundary):
    backend = Backend([DIRECT + "Intro", DIRECT + SPK_CHANGE + "A", DIRECT + "Ordinary"])
    session = HTTPStreamSession(backend, FourthStreamOptions())
    session.step(samples(1))
    session.step(samples(2))
    source = session.speaker_review_source
    partial = samples(3, count=913)
    joined = np.concatenate([source.audio, partial])
    assert not session.adopt_speaker_review(source, joined, WAIT, 2, 3)
    assert session.step(partial, final_chunk=True)["text"] == DIRECT + "Ordinary"
    assert not session.adopt_speaker_review(source, joined[:-1], WAIT, 2, 3)
    if boundary == "verified":
        session.verify_commit(1.5, verified=True)
    else:
        session._last_gap_end = 1.5
    assert not session.adopt_speaker_review(source, joined, WAIT, 2, 3)
    assert len(backend.calls) == 3
