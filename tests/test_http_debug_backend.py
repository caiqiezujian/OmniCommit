"""Check the detailed logs of a length retry and a later HTTP WAIT review."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("fastapi")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnicommit_asr.debug_backend import DebugBackend
from omnicommit_asr.http_service import HTTPStreamSession
from omnicommit_asr.protocol import DIRECT, WAIT
from omnicommit_asr.runtime.streaming import GenerationTruncated
from omnicommit_asr.service_session import ASRStreamOptions


def test_length_retry_and_next_turn_wait_review_preserve_backend_inputs():
    records = []

    def record(event, **fields):
        records.append(json.loads(json.dumps(dict(event=event, **fields))))

    class Engine:
        backend_name = "test"
        replies = iter([DIRECT + "One.", GenerationTruncated("test", 8, 12, 8, 20), WAIT,
                        WAIT, DIRECT + " Two."])

        def generate(self, messages, audios):
            reply = next(self.replies)
            if isinstance(reply, Exception):
                raise reply
            return {"text": reply, "prompt_tokens": 12, "num_cached_tokens": 1}

    options = ASRStreamOptions(protocol="explicit", chunk_seconds=.5, enable_recovery=True,
                                 recovery_wait_seconds=.5)
    engine = Engine()
    session = HTTPStreamSession(engine, options)
    pcm = np.full(8000, .1, dtype=np.float32)
    session.step(pcm)
    session.backend = DebugBackend(engine, record)
    limited = session.step(pcm)
    assert limited["text"] == WAIT and "recovery" not in limited
    session.backend = DebugBackend(engine, record)
    result = session.step(pcm)
    assert result["recovery"]["status"] == "accepted" and result["text"] == DIRECT + " Two."
    assert [r["event"] for r in records] == ["model_call", "model_error", "model_call", "model_reply",
                                             "model_call", "model_reply", "model_call", "model_reply"]
    calls = records[::2]
    assert [r["kind"] for r in calls] == ["primary", "retry", "primary", "wait_review"]
    assert len(set(r["call_id"] for r in calls)) == 4
    assert [r["call_id"] for r in calls] == [r["call_id"] for r in records[1::2]]
    assert [r["audio_samples"] for r in calls] == [[8000, 8000], [8000], [8000, 8000], [8000]]
    assert [r["prefix"] for r in calls] == [""] * 4
    assert calls[0]["messages"][-2] == {"role": "assistant", "content": DIRECT + "One."}
    assert len(calls[1]["messages"]) == 2
    assert records[1]["finish_reason"] == "length" and records[1]["generated_tokens"] == 8
    assert records[3]["raw_text"] == WAIT and records[3]["num_cached_tokens"] == 1
    assert records[5]["raw_text"] == WAIT and records[7]["raw_text"] == DIRECT + " Two."


def test_debug_writer_failure_does_not_swallow_model_result_or_replace_its_error():
    def broken(event, **fields):
        raise OSError("write failed")

    class Engine:
        reply = {"text": "malformed model reply"}

        def generate(self, messages, audios):
            return self.reply

        def generate_with_prefix(self, messages, audios, prefix):
            raise ValueError("backend error")

    backend = DebugBackend(Engine(), broken)
    assert backend.generate([], []) is Engine.reply
    with pytest.raises(ValueError, match="backend error"):
        backend.generate_with_prefix([], [], DIRECT)


@pytest.mark.parametrize("raw", ["对，对，对，", DIRECT + "对，对，对，"])
def test_early_stop_raw_reply_keeps_the_candidate_and_returns_wait(raw):
    recorded = []

    class Engine:
        def generate_with_prefix(self, messages, audios, prefix):
            return {"text": WAIT, "early_stop": {"candidate_text": raw, "generated_tokens": 6}}

    backend = DebugBackend(Engine(), lambda event, **fields: recorded.append((event, fields)))
    assert backend.generate_with_prefix([], [], DIRECT)["text"] == WAIT
    event, entry = recorded[-1]
    assert event == "model_reply"
    assert (entry["raw_text"], entry["finish_reason"], entry["generated_tokens"]) == (
        DIRECT + "对，对，对，", "repeat_early_stop", 6)
