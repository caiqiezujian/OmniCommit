"""Original admitted samples feed MOSS without delaying or changing Fourth delivery."""
import sys
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.http_service import create_app
from fourth_asr.runtime.streaming import ReplayBackend
from fourth_asr.service_session import FourthStreamOptions


def service(factory=None, **limits):
    return create_app(lambda: ReplayBackend(["first", "again"] * 16),
                      FourthStreamOptions(protocol="plain", chunk_seconds=1),
                      moss_runner_factory=factory, **limits)


def send(client, meeting, seconds):
    pcm = np.full(round(seconds * 16000), 1234, dtype="<i2")
    return client.post(f"/v1/meetings/{meeting}/chunks", content=pcm.tobytes(),
                       headers={"Content-Type": "audio/pcm"})


class Runner:
    def __init__(self):
        self.unblock = threading.Event()

    def __call__(self, pcm):
        if not self.unblock.wait(timeout=5):
            raise RuntimeError("fake runner timed out")
        return [{"start": 0, "end": len(pcm) / 16000, "speaker": "S01"}]

    def close(self):
        self.unblock.set()


def test_speaker_timeline_counts_pcm_once_and_asr_does_not_wait(tmp_path):
    runner = Runner()
    with TestClient(service(lambda: runner, debug_dir=tmp_path)) as client:
        path = "/v1/meetings/x"
        assert send(client, "x", .25).json() == {"src": ""}
        assert send(client, "x", 1.75).json() == {"src": "firstagain"}
        assert send(client, "x", 9).status_code == 413
        before = client.get(path + "/speakers").json()
        assert before["received_samples"] == 32000 and before["processed_samples"] == 0
        assert client.post(path + "/end", json={"post_msg_end_msg": True}).json() == {"src": ""}
        assert client.get(path + "/speakers").json()["status"] == "finishing"
        runner.unblock.set()
        for _ in range(200):
            result = client.get(path + "/speakers").json()
            if result["status"] == "finished":
                break
            time.sleep(.01)
        assert result["status"] == "finished"
        assert result["processed_samples"] == 32000
        event, = result["events"]
        assert event["segments"] == [{"speaker_id": 1, "start_sample": 0, "end_sample": 32000}]
    journal, = tmp_path.rglob("events.jsonl")
    assert "MOSS说话人时间线" in journal.read_text(encoding="utf-8")


def test_speaker_clock_survives_pause_and_asr_slot_recycling():
    runner = Runner()
    runner.unblock.set()
    with TestClient(service(lambda: runner, max_meetings=1)) as client:
        path = "/v1/meetings/a"
        send(client, "a", 1)
        first = client.get(path + "/speakers").json()
        client.post(path + "/end", json={"post_msg_end_msg": False})
        send(client, "b", 1)
        second = client.get("/v1/meetings/b/speakers").json()
        assert first["session_id"] != second["session_id"]
        client.post("/v1/meetings/b/end", json={"post_msg_end_msg": True})
        assert send(client, "a", .5).status_code == 200
        resumed = client.get(path + "/speakers").json()
        assert (resumed["session_id"], resumed["received_samples"]) == (first["session_id"], 24000)


@pytest.mark.parametrize("broken", [False, True])
def test_unavailable_optional_model_keeps_asr_working(broken):
    def fail_to_start():
        raise OSError("optional worker unavailable")

    with TestClient(service(fail_to_start if broken else None)) as client:
        assert send(client, "m", 1).json() == {"src": "first"}
        assert not client.get("/health").json()["moss_speaker_timeline_enabled"]
        assert client.get("/v1/meetings/m/speakers").status_code == 404
