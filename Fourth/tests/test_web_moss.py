"""Exercise actual browser frames, asynchronous speaker events and final tail polling."""
import sys
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.moss_runner import MossRunner
from fourth_asr.runtime.streaming import ReplayBackend
from fourth_asr.service_session import FourthStreamOptions
from fourth_asr.service_web import create_app


class SlowSpeaker:
    def __init__(self):
        self.release = threading.Event()
        self.started = threading.Event()

    def __call__(self, samples):
        self.started.set()
        if not self.release.wait(4):
            raise TimeoutError("test MOSS worker was not released")
        return [{"start": 0., "end": len(samples) / 16000, "speaker": "S01"}]

    def close(self):
        self.release.set()


def test_missing_checkpoint_is_reported_and_web_journals_only_actual_delivery(tmp_path):
    options = FourthStreamOptions(protocol="explicit", enable_recovery=True, recovery_mode="merged_audio")
    replies = [WAIT] * 5 + [DIRECT + "确认预算。", WAIT]
    app = create_app(lambda: ReplayBackend(replies), options, debug_dir=tmp_path / "logs",
                     moss_runner_factory=lambda: MossRunner(tmp_path / "missing"))
    with TestClient(app) as client:
        until = time.monotonic() + 15
        while time.monotonic() < until:
            health = client.get("/health").json()
            if health["moss_model"]["state"] == "failed":
                break
            time.sleep(.02)
        assert health["ready"] and "directory does not exist" in health["moss_model"]["error"]
        with client.websocket_connect("/stream") as ws:
            ws.send_json(dict(type="start", sample_rate=16000))
            meeting = ws.receive_json()["meeting_id"]
            for expected in [""] * 4 + ["确认预算。"]:
                ws.send_bytes(bytes(32000))
                assert ws.receive_json()["src"] == expected
            ws.send_json({"type": "end"})
            result = ws.receive_json()
            if result["type"] == "speaker_timeline":
                result = ws.receive_json()
            assert result["event"] == "end_of_audio"
    path, = (tmp_path / "logs" / meeting).rglob("events.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["src"] for r in rows if r["事件"] == "网页返回" and r["src"]] == ["确认预算。"]
    assert not list(tmp_path.rglob("*.wav"))


def test_live_moss_events_do_not_block_turns_or_repeat_after_confirmation():
    speaker = SlowSpeaker()
    backend = ReplayBackend([DIRECT + "早上好。"] + [WAIT] * 9)
    app = create_app(lambda: backend, FourthStreamOptions(), moss_runner_factory=lambda: speaker)
    pcm = np.full(16000, 100, dtype="<i2").tobytes()
    with TestClient(app) as client:
        with client.websocket_connect("/stream") as ws:
            ws.send_json(dict(type="start", sample_rate=16000))
            ready = ws.receive_json()
            key = ready["speaker_session_id"]
            assert ready["speaker_timeline_enabled"] and key
            for n in range(8):
                ws.send_bytes(pcm)
                row = ws.receive_json()
                assert row["type"] == "result" and row["src"] == ("早上好。" if n == 0 else "")
                assert "".join(p["text"] for p in row["delivered_segments"]) == row["src"]
            assert speaker.started.wait(2)
            path = "/api/speakers/" + key
            assert client.get(path).json()["processed_samples"] == 0
            speaker.release.set()
            update = ws.receive_json()
            assert update["type"] == "speaker_timeline" and update["session_id"] == key
            assert update["events"][0]["segments"] == [
                {"start_sample": 0, "end_sample": 32000, "speaker_id": 1}]
            assert update["events"][0]["speaker_segment_id"] == 1
            ws.send_bytes(pcm)
            assert ws.receive_json()["type"] == "result"
            ws.send_json({"type": "end"})
            final = ws.receive_json()
            if final["type"] == "speaker_timeline":
                final = ws.receive_json()
            assert final["event"] == "end_of_audio"
        for _ in range(200):
            snapshot = client.get(path).json()
            if snapshot["status"] == "finished":
                break
            time.sleep(.01)
        assert snapshot["received_samples"] == 9 * 16000
        assert snapshot["processed_samples"] == 2 * 16000
        assert len(snapshot["events"]) == 1
        assert client.get("/api/speakers/another-session").status_code == 404


@pytest.mark.parametrize("third_voice,expected", [(100, 1), (300, 3)])
def test_second_switch_matches_audio_and_journals_exact_web_delivery(tmp_path, third_voice, expected):
    class AcousticLabels:
        calls = 0

        def __call__(self, pcm):
            # Use fresh labels in each inference, even for returning voices.
            self.calls += 1
            cuts = [0, *(np.flatnonzero(np.diff(pcm)) + 1), len(pcm)]
            # The reported onset may land inside the generated separator just
            # before a real reference or query. Actual PCM never overlaps.
            return [{"speaker": f"{self.calls}-{int(pcm[a] * 32768)}", "start": max(0, a / 16000 - .01),
                     "end": b / 16000} for a, b in zip(cuts, cuts[1:]) if pcm[a]]

        def close(self):
            pass

    replies = [DIRECT + "Hello.", WAIT, DIRECT + SPK_CHANGE + "是啊，", DIRECT + "我刚试了。",
               DIRECT + SPK_CHANGE + "是啊，我刚试了。", DIRECT + SPK_CHANGE + "はい。", WAIT,
               DIRECT + SPK_CHANGE + "はい、そうです。", WAIT]
    voices = [100, 100, 200, 200, 200, third_voice, third_voice, third_voice]
    app = create_app(lambda: ReplayBackend(replies), FourthStreamOptions(),
                     moss_runner_factory=AcousticLabels, debug_dir=tmp_path, event_log_mode="detailed")
    results = []
    with TestClient(app) as client, client.websocket_connect("/stream") as ws:
        ws.send_json(dict(type="start", sample_rate=16000))
        ready = ws.receive_json()
        path = "/api/speakers/" + ready["speaker_session_id"]
        for turn, voice in enumerate(voices, 1):
            ws.send_bytes(np.full(16000, voice, dtype="<i2").tobytes())
            row = ws.receive_json()
            while row["type"] == "speaker_timeline":
                row = ws.receive_json()
            results.append(row)
            if turn in (2, 4, 7):
                count = (2, 4, 7).index(turn) + 1
                until = time.monotonic() + 3
                while time.monotonic() < until and len(client.get(path).json()["events"]) < count:
                    time.sleep(.01)
        events = client.get(path).json()["events"]
        assert [e["speaker_number"] for e in events] == [1, 2, expected]
        assert all("diagnostics" not in e for e in events)
        assert [r["src"] for r in results] == ["Hello.", "", "", "", "是啊，我刚试了。", "", "", "はい、そうです。"]
        third, = results[-1]["delivered_segments"]
        assert (third["speaker_number"], third["source_turn"]) == (expected, 6)
    file, = (tmp_path / ready["meeting_id"]).rglob("web-debug.jsonl")
    log = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
    probe = next(r for r in log if r["事件"] == "说话人编号" and r["换人起始轮"] == 6)
    assert [s["会议编号"] for s in probe["依据"]["参考音频"]] == [1, 2]
    assert probe["依据"]["人工静音边界校正"]
    assert probe["用来判断的会议音频_s"] == [5, 7] and probe["说话人"] == expected
    assert next(r["本轮发给网页的正文"] for r in log if r.get("轮") == 8) == "はい、そうです。"
    assert not list(tmp_path.rglob("*.wav"))


@pytest.mark.parametrize("with_journal", [False, True])
def test_web_marks_only_the_merged_reply_and_delivers_one_speaker_change(with_journal, tmp_path):
    merged = DIRECT + SPK_CHANGE + "是啊，我刚试了人像模式，"
    backend = ReplayBackend([DIRECT + "Wow.", DIRECT + SPK_CHANGE + "是啊，", DIRECT + "我刚试了",
                             merged, DIRECT + "氛围感很好。"])
    app = create_app(lambda: backend, FourthStreamOptions(), debug_dir=tmp_path if with_journal else None)
    with TestClient(app) as client, client.websocket_connect("/stream") as ws:
        ws.send_json(dict(type="start", sample_rate=16000))
        ws.receive_json()
        rows = []
        for _ in range(5):
            ws.send_bytes(bytes(32000))
            rows.append(ws.receive_json())
    assert [row["src"] for row in rows] == ["Wow.", "", "", "是啊，我刚试了人像模式，", "氛围感很好。"]
    assert [row["speaker_merge"] for row in rows if "speaker_merge" in row] == [
        {"start_turn": 2, "end_turn": 4, "start_seconds": 1., "end_seconds": 4.}]
    assert [part["speaker_change"] for row in rows for part in row["delivered_segments"]] == [False, True, False]
    assert rows[3]["text"] == merged


def test_web_uses_http_guards_and_retains_previous_history_on_repeated_tail():
    backend = ReplayBackend([DIRECT + "大家好。", DIRECT + "好的，" * 10, DIRECT + "Thank you.",
                             DIRECT + "Thank you.", WAIT])
    app = create_app(lambda: backend, FourthStreamOptions(protocol="explicit"))
    with TestClient(app) as client, client.websocket_connect("/stream") as ws:
        ws.send_json(dict(type="start", sample_rate=16000))
        assert not ws.receive_json()["speaker_timeline_enabled"]
        rows = []
        for _ in range(4):
            ws.send_bytes(bytes(32000))
            rows.append(ws.receive_json())
        assert [r["src"] for r in rows] == ["大家好。", "", "", "Thank you."]
        assert rows[1]["output_guard"]["reason"] == "generation_loop"
        assert rows[2]["output_guard"]["reason"] == "exact_thank_you"


def test_recoverable_turn_error_leaves_websocket_open_at_the_next_second(monkeypatch):
    from fourth_asr.web_meeting import WebMeeting

    original = WebMeeting.process_turn
    def fail_middle(meeting, pcm, trace, **options):
        if meeting.session.turn_count == 1:
            raise RuntimeError("test window failed")
        return original(meeting, pcm, trace, **options)
    monkeypatch.setattr(WebMeeting, "process_turn", fail_middle)
    backend = ReplayBackend([DIRECT + "开始。", DIRECT + "继续。", WAIT])
    with TestClient(create_app(lambda: backend, FourthStreamOptions())) as client:
        with client.websocket_connect("/stream") as ws:
            ws.send_json(dict(type="start", sample_rate=16000))
            ws.receive_json()
            for n, text in enumerate(("开始。", "", "继续。"), 1):
                ws.send_bytes(bytes(32000))
                row = ws.receive_json()
                assert (row["turn"], row["src"], row["end_seconds"]) == (n, text, n)
                if n == 2:
                    assert row["truncation"]["reason"] == "turn_processing_error"
            ws.send_json({"type": "end"})
            assert ws.receive_json()["event"] == "end_of_audio"
