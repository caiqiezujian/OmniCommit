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
def test_merge_replaces_provisional_words_and_only_counts_one_authoritative_reply(aggregate):
    intro = DIRECT + "Intro."
    tagged = DIRECT + SPK_CHANGE + "Hello, "
    backend = Backend([intro, tagged, DIRECT + "ich bin Anna", aggregate, DIRECT + "Next."])
    session = HTTPStreamSession(backend, FourthStreamOptions(enable_recovery=True, recovery_wait_turns=5))
    session.step(samples(1))
    session.step(samples(2))
    source = session.speaker_review_source
    session.step(samples(3))
    joined = np.concatenate([samples(2), samples(3), samples(4)])
    assert session.can_adopt_upcoming_speaker_review(source, joined, 2, 4)
    session.predecoded_speaker_reply = session.review_speaker_audio(source.history, joined)
    result = session.step(samples(4))
    assert result["primary_model_wait"] is (aggregate == WAIT)
    assert len(backend.calls) == 4 and session.predecoded_speaker_reply is None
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


def test_adopt_preserves_real_suffix_and_rebases_new_speaker_state():
    first = DIRECT + SPK_CHANGE + "old"
    second = DIRECT + SPK_CHANGE + "B"
    model = Backend([first, DIRECT + " words", second])
    session = HTTPStreamSession(model, FourthStreamOptions())
    session.step(samples(1))
    source = session.speaker_review_source
    session.step(samples(2))
    session.step(samples(3))
    new_source = session.speaker_review_source
    assert session.adopt_speaker_review(source, np.concatenate([samples(1), samples(2)]), DIRECT + "Revised.", 1, 2)
    rebased = session.rebase_speaker_source(new_source)
    assert [t.reply for t in session.history] == [DIRECT + "Revised.", second]
    assert [t.reply for t in rebased.history] == [DIRECT + "Revised."]
    assert rebased.prior_state.text_tail == "Revised." and session.committed_tail == "Revised. B"
    before = session.history.copy()
    assert not session.adopt_speaker_review(source, samples(1, count=16001), WAIT, 1, 2)
    assert session.history == before


def test_revising_the_previous_speaker_cannot_undo_a_break_on_the_next_boundary():
    first = DIRECT + SPK_CHANGE + "明天几点开会？"
    second = DIRECT + SPK_CHANGE + "我知道。"
    session = HTTPStreamSession(Backend([first, WAIT, second, DIRECT + "我知道。"]), FourthStreamOptions())
    session.step(samples(1))
    source = session.speaker_review_source
    session.step(samples(2))
    session.step(samples(3))
    new_source = session.speaker_review_source
    # The earlier span is revised to match the words of the new speaker.
    assert session.adopt_speaker_review(source, np.concatenate([samples(1), samples(2)]), second, 1, 2)
    rebased = session.rebase_speaker_source(new_source)
    assert [t.reply for t in rebased.history] == [second]
    assert rebased.prior_state.repetition == ()
    assert "repetition" not in session.step(samples(4))
    assert [entry["turn"] for entry in session.repeated_turns.turns] == [3, 4]


def test_predecoded_reply_is_disarmed_on_bad_audio_and_guarded_wait_is_not_natural_wait():
    backend = Backend([DIRECT, DIRECT + "Thank you.", WAIT, DIRECT + "Normal"])
    session = HTTPStreamSession(backend, FourthStreamOptions())
    for _ in range(2):
        with pytest.raises(ValueError, match="suppressed"):
            session.review_speaker_audio((), samples(1))
    session.predecoded_speaker_reply = session.review_speaker_audio((), samples(1))
    with pytest.raises(ValueError):
        session.step(np.zeros(0, dtype="f4"))
    assert session.predecoded_speaker_reply is None
    assert session.step(samples(1))["text"] == DIRECT + "Normal"


@pytest.mark.parametrize("boundary", ["verified", "gap"])
def test_preflight_protects_confirmed_history_before_skipping_deadline_decode(boundary):
    backend = Backend([DIRECT + "Intro", DIRECT + SPK_CHANGE + "A", DIRECT + "Ordinary"])
    session = HTTPStreamSession(backend, FourthStreamOptions())
    session.step(samples(1))
    session.step(samples(2))
    source = session.speaker_review_source
    partial = samples(3, count=913)
    joined = np.concatenate([source.audio, partial])
    assert session.can_adopt_upcoming_speaker_review(source, joined, 2, 3)
    assert not session.can_adopt_upcoming_speaker_review(source, source.audio, 2, 3)
    assert not session.can_adopt_upcoming_speaker_review(source, joined, 2, 4)
    if boundary == "verified":
        session.verify_commit(1.5, verified=True)
    else:
        session._last_gap_end = 1.5
    assert not session.can_adopt_upcoming_speaker_review(source, joined, 2, 3)
    assert session.step(partial, final_chunk=True)["text"] == DIRECT + "Ordinary"
    assert not session.adopt_speaker_review(source, joined, WAIT, 2, 3)
    assert len(backend.calls) == 3
