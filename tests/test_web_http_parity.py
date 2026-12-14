"""Replay identical packets through WebSocket and HTTP, including the next model prompt."""
import base64
from io import BytesIO
import shutil
import wave

from fastapi.testclient import TestClient
import numpy as np
import pytest

from omnicommit_asr import http_service, service_web
from omnicommit_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from omnicommit_asr.runtime.streaming import SAMPLE_RATE
from omnicommit_asr.service_session import ASRStreamOptions


MEETING = "/v1/meetings/parity"


class Recorder:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []
        self.close_count = 0

    def close(self):
        self.close_count += 1

    def generate(self, messages, audios):
        return self.generate_with_prefix(messages, audios, "")

    def generate_with_prefix(self, messages, audios, prefix):
        history = [(msg["role"], msg["content"]) for msg in messages]
        self.calls.append((prefix, history, [audio.tobytes() for audio in audios]))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return {"text": reply}


def web_client(model, **settings):
    options = ASRStreamOptions(protocol="speaker", enable_recovery=True)
    return TestClient(service_web.create_app(lambda: model, options, decode_policy="http", **settings))


def pcm(seconds, value):
    return np.full(round(seconds * SAMPLE_RATE), value, dtype="<i2").tobytes()


def check_delivery(row, expected):
    assert row["type"] == "result", row
    assert row["src"] == expected
    assert "".join((SPK_CHANGE if part["speaker_change"] else "") + part["text"]
                   for part in row["delivered_parts"]) == expected


@pytest.mark.parametrize("durations,replies,expected,tail", [
    pytest.param([1] * 7,
                 [DIRECT + "前文。", DIRECT + "请说。", WAIT, DIRECT + SPK_CHANGE + "你好。", WAIT,
                  DIRECT + SPK_CHANGE + "안녕하세요.", WAIT],
                 ["前文。", "请说。", "", "", "", SPK_CHANGE + "안녕하세요.", ""], "",
                 id="last-direct-waits-before-and-after-switch"),
    pytest.param([1, 8, 8, 8, .25],
                 [DIRECT + "请开始。", DIRECT + SPK_CHANGE + "你好。", WAIT,
                  DIRECT + SPK_CHANGE + "안녕하세요.", DIRECT + " 감사합니다."],
                 ["请开始。", "", "", SPK_CHANGE + "안녕하세요.", " 감사합니다."], "",
                 id="leading-change-wait-joint-decode"),
    pytest.param([3, 2, 1],
                 [DIRECT + "几点到？" + SPK_CHANGE + "明天", DIRECT + "九点到。", DIRECT + "明天十点到。", WAIT],
                 ["几点到？", SPK_CHANGE + "明天十点到。", ""], "", id="mid-change-rewrite-history"),
    pytest.param([2, 1, 1],
                 [DIRECT + "甲" + SPK_CHANGE + "乙" + SPK_CHANGE + "丙", DIRECT + SPK_CHANGE + "丁", WAIT],
                 ["甲" + SPK_CHANGE + "乙", SPK_CHANGE + "丙", ""], SPK_CHANGE + "丁", id="multiple-switches-end"),
    pytest.param([3, 2, 6, 1], [WAIT, WAIT, WAIT, DIRECT + "Bonjour.", DIRECT + " Suite."],
                 ["", "", "Bonjour.", " Suite."], "", id="five-seconds-then-slide"),
    pytest.param([1, 1, 1, 1], [DIRECT + "对，" * 10, DIRECT + "Thank you.", DIRECT + "Thank you.", WAIT],
                 ["", "", "Thank you.", ""], "", id="guarded-outputs"),
    pytest.param([1, 1, 1, 1], [DIRECT + "我知道"] * 3 + [DIRECT + "明天见。", WAIT],
                 ["我知道", "我知道", "明天见。", ""], "", id="cross-packet-retry"),
    pytest.param([3, 8, 2], [DIRECT + SPK_CHANGE + "上句，", MemoryError("failed audio worker"), DIRECT + "下句。"],
                 ["", None, SPK_CHANGE + "上句，下句。"], "", id="failed-probe-then-continue"),
])
def test_packet_parity(durations, replies, expected, tail):
    http_model, web_model = Recorder(replies), Recorder(replies)
    settings = dict(speaker_delay_enabled=True, repetition_turns=3, repeat_early_stop_count=10, max_packet_seconds=8)
    http = http_service.create_app(lambda: http_model, ASRStreamOptions(protocol="speaker", enable_recovery=True),
                                   **settings)
    with TestClient(http) as client, web_client(web_model, **settings) as web, web.websocket_connect("/stream") as ws:
        ws.send_json({"type": "start", "sample_rate": SAMPLE_RATE, "source_kind": "microphone"})
        ready = ws.receive_json()
        assert (ready["type"], ready["decode_policy"], ready["chunk_seconds"]) == ("ready", "http", 1)
        for index, seconds in enumerate(durations):
            packet = pcm(seconds, 100 + index)
            before = len(web_model.calls)
            result = client.post(MEETING + "/chunks", content=packet, headers={"Content-Type": "audio/pcm"})
            ws.send_bytes(packet)
            row = ws.receive_json()
            assert row["http_status"] == result.status_code
            if expected[index] is None:
                assert result.status_code == 500 and row["error"] == result.json()["error"]
                assert row["truncation"]["status"] == "gap"
                check_delivery(row, "")
            else:
                assert result.status_code == 200, result.text
                assert result.json()["src"] == expected[index]
                check_delivery(row, expected[index])
            assert web_model.calls == http_model.calls
            assert len(row["model_calls"]) == len(web_model.calls) - before
            assert all(call["方式"] for call in row["model_calls"])
        assert client.post(MEETING + "/end", json={"post_msg_end_msg": True}).json()["src"] == tail
        ws.send_json({"type": "end"})
        end = ws.receive_json()
        assert end["event"] == "end_of_audio"
        check_delivery(end, tail)
        assert web_model.calls == http_model.calls
        assert len(web_model.calls) == len(replies)  # No extra model EOS after the last packet.
    assert web_model.close_count == 1


def test_live_sessions_do_not_share_pending_speaker_or_close_backend_on_bad_packet():
    model = Recorder([DIRECT + SPK_CHANGE + "稍等。", DIRECT + "另一路。"])
    with web_client(model, max_sessions=2, packet_seconds=3) as web, web.websocket_connect("/stream") as first:
        first.send_json({"type": "start", "sample_rate": SAMPLE_RATE})
        assert first.receive_json()["chunk_seconds"] == 3
        first.send_bytes(pcm(3, 100))
        check_delivery(first.receive_json(), "")
        with web.websocket_connect("/stream") as second:
            second.send_json({"type": "start", "sample_rate": SAMPLE_RATE, "chunk_ms": 8000, "source_kind": "system"})
            assert second.receive_json()["chunk_seconds"] == 8
            second.send_bytes(pcm(8, 200))
            check_delivery(second.receive_json(), "另一路。")
            assert len(model.calls[-1][2]) == 1
            second.send_bytes(pcm(8, 300) + b"\0\0")
            assert second.receive_json()["type"] == "error"
        assert len(model.calls) == 2 and model.close_count == 0
        first.send_json({"type": "end"})
        check_delivery(first.receive_json(), SPK_CHANGE + "稍等。")
    assert model.close_count == 1


def test_manual_flush_matches_nonfinal_http_end_and_preserves_the_replied_history():
    replies = [DIRECT + "几点？" + SPK_CHANGE + "明天", DIRECT + "九点。"]
    http_model, web_model = Recorder(replies), Recorder(replies)
    app = http_service.create_app(lambda: http_model, ASRStreamOptions(enable_recovery=True))
    with TestClient(app) as http, web_client(web_model) as web, web.websocket_connect("/stream") as ws:
        ws.send_json({"type": "start", "sample_rate": SAMPLE_RATE})
        assert ws.receive_json()["type"] == "ready"
        for index, expected in enumerate(("几点？", "九点。")):
            packet = pcm(1, 10 + index)
            res = http.post(MEETING + "/chunks", content=packet, headers={"Content-Type": "audio/pcm"})
            ws.send_bytes(packet)
            row = ws.receive_json()
            assert res.json()["src"] == expected
            check_delivery(row, expected)
            assert row["turn"] == index + 1
            if index == 0:
                response = http.post(MEETING + "/end", json={"post_msg_end_msg": False})
                ws.send_json({"type": "flush"})
                flushed = ws.receive_json()
                assert response.json()["src"] == SPK_CHANGE + "明天"
                check_delivery(flushed, response.json()["src"])
                assert flushed["event"] == "flush" and flushed["turn"] == 1
                assert flushed["model_calls"] == []
        assert web_model.calls == http_model.calls
        assert len(web_model.calls) == 2
        ws.send_json({"type": "end"})
        check_delivery(ws.receive_json(), "")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_file_release_in_whole_packets_including_short_tail():
    packets = [pcm(3, 100), pcm(.25, 200)]
    wav = BytesIO()
    with wave.open(wav, "wb") as audio:
        audio.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
        audio.writeframes(b"".join(packets))
    model = Recorder([DIRECT + "请回答。", DIRECT + SPK_CHANGE + "好的。"])
    with web_client(model, speaker_delay_enabled=False) as client:
        upload = client.post("/api/media", content=wav.getvalue())
        assert upload.status_code == 200, upload.text
        with client.websocket_connect("/stream") as ws:
            ws.send_json({"type": "start", "sample_rate": SAMPLE_RATE, "source_kind": "file", "chunk_ms": 3000,
                          "media_id": upload.json()["media_id"], "include_turn_audio": True})
            assert ws.receive_json()["chunk_seconds"] == 3
            for index, release in enumerate((3, 3.25)):
                ws.send_json({"type": "file_next", "release_seconds": release})
                row = ws.receive_json()
                check_delivery(row, ("请回答。", SPK_CHANGE + "好的。")[index])
                assert base64.b64decode(row["audio_pcm16_b64"], validate=True) == packets[index]
                assert row["file_complete"] == (index == 1)
            ws.send_json({"type": "end"})
            check_delivery(ws.receive_json(), "")
            assert len(model.calls) == 2


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_file_packet_plan_reproduces_variable_wait_windows_then_returns_to_default():
    # Start inside a file. Two packets trigger 3+2, then the sliding review uses 2+6.
    packets = [pcm(3, 11), pcm(2, 22), pcm(6, 33), pcm(1, 44), pcm(.25, 55)]
    wav = BytesIO()
    with wave.open(wav, "wb") as audio:
        audio.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
        audio.writeframes(pcm(.5, 99) + b"".join(packets))
    model = Recorder([WAIT, WAIT, WAIT, DIRECT + "你好", DIRECT + "世界", WAIT])
    with web_client(model) as client:
        upload = client.post("/api/media", content=wav.getvalue()).json()
        with client.websocket_connect("/stream") as ws:
            plan = [3000, 2000, 6000]
            ws.send_json(dict(type="start", sample_rate=SAMPLE_RATE, source_kind="file",
                              file_start_seconds=.5, packet_plan_ms=plan, media_id=upload["media_id"],
                              chunk_ms=1000, include_turn_audio=True))
            assert ws.receive_json()["packet_plan_ms"] == plan
            ws.send_json(dict(type="file_next", release_seconds=3))
            assert ws.receive_json()["type"] == "file_wait"
            for i, release in enumerate((3.5, 5.5, 11.5, 12.5, 12.75)):
                ws.send_json(dict(type="file_next", release_seconds=release))
                row = ws.receive_json()
                check_delivery(row, ["", "", "你好", "世界", ""][i])
                assert row["source_end_seconds"] == release
                assert base64.b64decode(row["audio_pcm16_b64"], validate=True) == packets[i]
                if i == 2:
                    assert row["model_calls"][0]["本次待识别音频_s"] == [3., 11.]
            ws.send_json({"type": "end"})
            check_delivery(ws.receive_json(), "")


@pytest.mark.parametrize("options", [
    {"chunk_ms": 0}, {"chunk_ms": True}, {"chunk_ms": 8001},
    {"packet_plan_ms": [1000]},  # A microphone client cannot specify file packets.
    *({"source_kind": "file", "packet_plan_ms": plan}
      for plan in ([999], [8001], [True], [1500.5], [1000] * 513, "3,2,6")),
])
def test_invalid_packet_settings_rejected_before_upload_claim(options):
    with web_client(Recorder([])) as web, web.websocket_connect("/stream") as ws:
        ws.send_json(dict(type="start", sample_rate=SAMPLE_RATE, **options))
        row = ws.receive_json()
        assert row["type"] == "error"
        assert "包" in row["error"] or "chunk_ms" in row["error"]
