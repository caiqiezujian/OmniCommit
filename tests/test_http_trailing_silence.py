"""Exercise client silence measurements at the HTTP and model-history boundaries."""
import base64
import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnicommit_asr.http_service import create_app
from omnicommit_asr.protocol import DIRECT, WAIT
from omnicommit_asr.runtime.streaming import ReplayBackend, SAMPLE_RATE
from omnicommit_asr.service_session import ASRStreamOptions


MEETING = "/v1/meetings/punctuation"


class Capture(ReplayBackend):
    def __init__(self, replies):
        super().__init__(replies)
        self.prompts = []

    def generate(self, messages, audios):
        self.prompts.append(([(m["role"], m["content"]) for m in messages], [a.copy() for a in audios]))
        return super().generate(messages, audios)


def client_for(model, **settings):
    options = ASRStreamOptions(chunk_seconds=1, protocol="speaker", enable_recovery=False)
    return TestClient(create_app(lambda: model, options, **settings))


def packet(samples=SAMPLE_RATE, value=0., **metadata):
    data = np.full(samples, value, dtype="<f4").tobytes()
    return {"data": base64.b64encode(data).decode("ascii"), **metadata}


def assert_src(response, expected):
    assert response.status_code == 200, response.text
    assert response.json() == {"src": expected}


def test_model_punctuation_is_preserved_in_response_and_history():
    model = Capture([DIRECT + "第一句。", DIRECT + " Second.", DIRECT + "继续。"])
    with client_for(model) as client:
        assert_src(client.post(MEETING + "/chunks", json=packet(tail_silence=0.0)), "第一句。")
        assert_src(client.post(MEETING + "/chunks", json=packet(trailing_silence_ms=200)), " Second.")
        assert_src(client.post(MEETING + "/chunks", json=packet()), "继续。")
    assert model.prompts[-1][0][-4] == ("assistant", DIRECT + "第一句。")
    assert model.prompts[-1][0][-2] == ("assistant", DIRECT + " Second.")


@pytest.mark.parametrize("measurement,expected_ms", [
    ({"tail_silence": 0.03}, 30),
    ({"tail_silence": 0.13}, 130),
    ({"silence_ms": 0.3}, 0.3),
    ({"trailing_silence_ms": 130}, 130),
])
def test_reported_silence_is_metadata(measurement, expected_ms):
    with client_for(Capture([DIRECT + "收到。", WAIT])) as client:
        assert_src(client.post(MEETING + "/chunks", json=packet(2 * SAMPLE_RATE, **measurement)), "收到。")
        assert client.get(MEETING + "/result").json()["silence_ms"] == pytest.approx(expected_ms)


def test_variable_packet_measurement_belongs_to_one_whole_packet():
    model = Capture([DIRECT + "One.", DIRECT + " Two."])
    with client_for(model) as client:
        for samples, ms, text in [(4000, 200, "One."), (28000, 100, " Two.")]:
            assert_src(client.post(MEETING + "/chunks", json=packet(samples, trailing_silence_ms=ms)), text)
            assert client.get(MEETING + "/result").json()["silence_ms"] == ms
        assert_src(client.post(MEETING + "/end"), "")
    assert [len(waves[-1]) for _, waves in model.prompts] == [8000, 28000]


def test_separately_emitted_dot_completes_abbreviation_in_preceding_turn():
    model = Capture([DIRECT + "Please ask Dr", DIRECT + ".", WAIT])
    with client_for(model) as client:
        assert_src(client.post(MEETING + "/chunks", json=packet()), "Please ask Dr")
        assert_src(client.post(MEETING + "/chunks", json=packet(trailing_silence_ms=30)), ".")
        assert_src(client.post(MEETING + "/end"), "")
        assert_src(client.post(MEETING + "/chunks", json=packet()), "")
    assert model.prompts[-1][0][-2] == ("assistant", DIRECT + ".")


def test_invalid_measurements_do_not_consume_or_relabel_buffered_audio():
    model = Capture([DIRECT + "你好。"])
    with client_for(model) as client:
        assert_src(client.post(MEETING + "/chunks", json=packet(8000, trailing_silence_ms=100)), "你好。")
        for field in ("silence_ms", "tail_silence"):
            for invalid in (-1, "0.3", True, None, float("nan"), float("inf")):
                body = json.dumps(packet(8000, **{field: invalid})).encode()
                response = client.post(MEETING + "/chunks", content=body, headers={"Content-Type": "application/json"})
                assert response.status_code == 400, response.text
        for invalid in (
            {"silence_ms": 500, "trailing_silence_ms": 100},
            {"tail_silence": 0.3, "silence_ms": 300},
            {"tail_silence": 0.3, "trailing_silence_ms": 300},
            {"tail_silence": 1e308},  # Seconds that overflow when expressed as milliseconds.
        ):
            response = client.post(MEETING + "/chunks", json=packet(8000, **invalid))
            assert response.status_code == 400, response.text
        assert len(model.prompts) == 1
        assert_src(client.post(MEETING + "/chunks", json=packet(8000)), "")
