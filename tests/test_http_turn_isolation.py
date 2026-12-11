from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnicommit_asr.http_service import create_app
from omnicommit_asr.protocol import DIRECT, EOS, WAIT
from omnicommit_asr.runtime.streaming import ContextBudgetError
from omnicommit_asr.service_session import ASRStreamOptions


RATE = 16000
BASE = "/v1/meetings/"
PCM = {"Content-Type": "audio/pcm"}


class MarkedAudioBackend:
    """Use each block's first PCM16 sample to select the injected failure."""

    def __init__(self, failed_reply=None):
        self.failed_reply = failed_reply
        self.calls = []

    def generate(self, messages, audios):
        assert messages[-1]["content"] != EOS
        markers = [round(float(pcm[0]) * 32768) for pcm in audios]
        prior = [m["content"] for m in messages if m["role"] == "assistant"]
        self.calls.append((markers, prior))
        marker = markers[-1]
        if marker == 3:
            if isinstance(self.failed_reply, Exception):
                raise self.failed_reply
            return self.failed_reply
        return DIRECT + str(marker) + "."


def client_for(model, **settings):
    options = ASRStreamOptions(protocol="speaker", chunk_seconds=1, enable_recovery=False)
    return TestClient(create_app(lambda: model, options, **settings))


def send(client, meeting, *markers):
    data = np.repeat(np.array(markers, dtype="<i2"), RATE)
    return client.post(BASE + meeting + "/chunks", content=data.tobytes(), headers=PCM)


def assert_src(response, expected):
    assert response.status_code == 200, response.text
    assert response.json() == {"src": expected}


@pytest.mark.parametrize("failure", ["unmarked model reply", {}, RuntimeError("one decode failed"),
                                     TimeoutError("one decode timed out"), IndexError("no candidate returned")])
def test_single_turn_failure_consumes_only_its_audio_and_later_turns_continue(failure):
    model = MarkedAudioBackend(failure)
    with client_for(model) as client:
        assert_src(send(client, "A", 1), "1.")
        assert_src(send(client, "B", 101), "101.")
        assert_src(send(client, "A", 2), "2.")
        assert_src(send(client, "A", 3), "")
        result = client.get(BASE + "A/result").json()
        assert result["status"] == "partial" and result["heard_seconds"] == 3
        assert [t["turn"] for t in result["turns"]] == [3]
        bad = result["turns"][0]
        assert (bad["start_seconds"], bad["end_seconds"]) == (2, 3)
        assert bad["action"] is None and bad["display_text"] == ""
        gap, = result["gaps"]
        assert (gap["turn"], gap["status"], gap["reason"]) == (3, "gap", "turn_decode_error")
        assert_src(send(client, "A", 4), "4.")
        assert_src(send(client, "A", 5), "5.")
        followup = client.get(BASE + "A/result").json()
        assert followup["heard_seconds"] == 5 and followup["turns"][0]["start_seconds"] == 4
        assert_src(send(client, "B", 102), "102.")
        assert_src(client.post(BASE + "A/end"), "")
        assert_src(client.post(BASE + "B/end"), "")

    for markers, prior in model.calls:
        assert "unmarked model reply" not in prior
        if markers[-1] == 4:
            assert markers == [1, 2, 3, 4]
            assert prior == [DIRECT + "1.", DIRECT + "2.", WAIT]
        elif markers[-1] <= 5:
            assert all(m <= 5 for m in markers)
        elif markers[-1] == 102:
            assert markers == [101, 102] and prior == [DIRECT + "101."]


def test_context_budget_failure_releases_the_oversized_prompt_for_the_next_turn():
    model = MarkedAudioBackend(ContextBudgetError("Expanded prompt plus reserve exceeds context budget"))
    with client_for(model) as client:
        assert_src(send(client, "budget", 1), "1.")
        assert_src(send(client, "budget", 2), "2.")
        assert_src(send(client, "budget", 3), "")
        gap, = client.get(BASE + "budget/result").json()["gaps"]
        assert (gap["turn"], gap["status"]) == (3, "gap")
        assert_src(send(client, "budget", 4), "4.")
        assert model.calls[-1] == ([4], [])
        assert_src(client.post(BASE + "budget/end"), "")


def test_flush_decodes_only_pending_audio_then_reuses_history_and_clock():
    model = MarkedAudioBackend()
    with client_for(model, max_meetings=1) as client:
        path = BASE + "tail"
        assert_src(client.post(path + "/end"), "")
        assert model.calls == []
        partial = np.full(RATE // 4, 9, dtype="<i2").tobytes()
        assert_src(client.post(path + "/chunks", content=partial, headers=PCM), "9.")
        before = client.get(path + "/result").json()
        assert_src(client.post(path + "/end"), "")
        result = client.get(path + "/result").json()
        assert result["status"] == "flushed" and result["heard_seconds"] == .25
        final_audio, = before["turns"]
        assert (final_audio["event"], final_audio["display_text"]) == ("audio", "9.")
        assert_src(client.post(path + "/end"), "")
        assert_src(client.post(path + "/end"), "")
        assert model.calls == [([9], [])]
        assert_src(send(client, "tail", 10), "10.")
        resumed, = client.get(path + "/result").json()["turns"]
        assert (resumed["turn"], resumed["start_seconds"], resumed["end_seconds"]) == (2, .25, 1.25)
        assert model.calls[-1] == ([9, 10], [DIRECT + "9."])
        assert_src(client.post(path + "/end"), "")
        assert_src(send(client, "fresh", 11), "11.")
        assert model.calls[-1] == ([11], [])
