"""Exercise the configured Web speaker sidecar through the actual WebSocket."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.runtime.streaming import ReplayBackend
from fourth_asr.service_session import FourthStreamOptions
from fourth_asr.service_web import create_app


class EncodedSpeakers:
    def __init__(self):
        self.ends = {}

    def prepare(self):
        return {}

    def feed(self, session_id, start_sample, pcm):
        assert start_sample == self.ends.get(session_id, 0)
        end = start_sample + len(pcm)
        self.ends[session_id] = end
        speaker = round(float(pcm[0]) * 32768)
        return dict(start_sample=start_sample, end_sample=end, segments=[
            dict(start_sample=start_sample, end_sample=end, speaker_id=speaker)])

    def finish(self, session_id):
        end = self.ends.pop(session_id)
        return dict(start_sample=end, end_sample=end, segments=[])

    def close(self):
        pass


def test_wrong_speaker_environment_reports_error_and_web_still_transcribes(tmp_path):
    from fourth_asr.nemotron_runner import NemotronRunner

    app = create_app(lambda: ReplayBackend([DIRECT + "Hello."]), FourthStreamOptions(),
                     nemotron_runner_factory=lambda: NemotronRunner(tmp_path, python=str(tmp_path / "missing-python")))
    with TestClient(app) as client:
        deadline = time.monotonic() + 5
        while True:
            health = client.get("/health").json()
            if health["speaker_model"]["state"] != "loading" or time.monotonic() >= deadline:
                break
            time.sleep(.01)
        assert health["ready"] and not health["speaker_timeline_enabled"]
        assert health["speaker_model"]["state"] == "failed" and health["speaker_model"]["error"]
        with client.websocket_connect("/stream") as ws:
            ws.send_json(dict(type="start", sample_rate=16000))
            assert not ws.receive_json()["speaker_timeline_enabled"]
            ws.send_bytes(bytes(32000))
            assert ws.receive_json()["src"] == "Hello."


def test_every_web_chunk_including_wait_reaches_speaker_model_once(tmp_path):
    worker = EncodedSpeakers()
    replies = [DIRECT + "Hello.", DIRECT + SPK_CHANGE + "你好。", WAIT,
               DIRECT + SPK_CHANGE + "你好。", DIRECT + SPK_CHANGE + "すごい。", WAIT,
               DIRECT + SPK_CHANGE + "すごい。", DIRECT + SPK_CHANGE + "Back.", WAIT,
               DIRECT + SPK_CHANGE + "Back.", WAIT]
    app = create_app(lambda: ReplayBackend(replies), FourthStreamOptions(), debug_dir=tmp_path,
                     nemotron_runner_factory=lambda: worker)
    ids = [1, 2, 2, 2, 3, 3, 3, 1, 1, 1]
    results = []
    with TestClient(app) as client:
        with client.websocket_connect("/stream") as ws:
            ws.send_json(dict(type="start", sample_rate=16000))
            ready = ws.receive_json()
            assert ready["speaker_provider"] == "nemotron" and ready["speaker_timeline_enabled"]
            health = client.get("/health").json()
            assert health["speaker_timeline_enabled"] and not health["moss_speaker_timeline_enabled"]
            for speaker in ids:
                ws.send_bytes(np.full(16000, speaker, dtype="<i2").tobytes())
                while True:
                    row = ws.receive_json()
                    if row["type"] == "result":
                        results.append(row)
                        break
                    assert row["type"] == "speaker_timeline" and row["speaker_provider"] == "nemotron"
            ws.send_json({"type": "end"})
            while ws.receive_json().get("event") != "end_of_audio":
                pass
        until = time.monotonic() + 5
        while True:
            timeline = client.get("/api/speakers/" + ready["speaker_session_id"]).json()
            if timeline["status"] == "finished" or time.monotonic() >= until:
                break
            time.sleep(.01)
    assert timeline["status"] == "finished" and timeline["processed_samples"] == len(ids) * 16000
    spans = [s for event in timeline["events"] for s in event["segments"]]
    for i, speaker in enumerate(ids):
        midpoint = (i + .5) * 16000
        assert [s["speaker_id"] for s in spans if s["start_sample"] <= midpoint < s["end_sample"]] == [speaker]
    assert [r["src"] for r in results if r["src"]] == ["Hello.", "你好。", "すごい。", "Back."]
    log, = tmp_path.rglob("events.jsonl")
    assert any(json.loads(line)["事件"] == "NVIDIA说话人时间线" for line in log.read_text(encoding="utf-8").splitlines())
