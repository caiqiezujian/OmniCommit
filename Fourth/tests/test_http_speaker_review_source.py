"""Check the prompt and real PCM retained for a speaker-delivery-only review."""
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
