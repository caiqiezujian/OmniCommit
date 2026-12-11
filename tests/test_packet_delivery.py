"""Packet ingress, application-level speaker alignment, and model-history regressions."""
import json

import numpy as np
import pytest

from fastapi.testclient import TestClient

from omnicommit_asr.http_service import create_app
from omnicommit_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from omnicommit_asr.runtime.streaming import SAMPLE_RATE
from omnicommit_asr.service_session import ASRStreamOptions


BASE = "/v1/meetings/example"


class PacketBackend:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def generate(self, messages, audios):
        lengths = [len(audio) for audio in audios]
        history = [message["content"] for message in messages if message["role"] == "assistant"]
        self.calls.append((lengths, history))
        return {"text": next(self.replies)}


def make_app(model, **kwargs):
    return create_app(lambda: model, ASRStreamOptions(protocol="speaker"), **kwargs)


def send(client, seconds):
    samples = np.zeros(round(SAMPLE_RATE * seconds), dtype="<i2")
    return client.post(BASE + "/chunks", content=samples.tobytes(), headers={"content-type": "audio/pcm"})


def receive(client, seconds):
    response = send(client, seconds)
    assert response.status_code == 200, response.text
    return response.json()["src"]


@pytest.mark.parametrize("sliding", [False, True], ids=["initial", "sliding"])
@pytest.mark.parametrize(("committed", "candidate"), [
    ("好的。", "的确如此。"),
    ("Check the blue folder.", "Blue folder, second shelf."),
])
def test_wait_review_delivers_partial_overlap_verbatim_and_keeps_it_in_history(sliding, committed, candidate):
    recovered = DIRECT + candidate
    replies = [DIRECT + committed, WAIT, WAIT]
    if sliding:
        replies.append(WAIT)  # Initial review also waits.
    model = PacketBackend([*replies, recovered, WAIT])
    options = ASRStreamOptions(protocol="speaker", enable_recovery=True)
    with TestClient(create_app(lambda: model, options)) as client:
        assert receive(client, 1) == committed
        assert receive(client, 2) == ""
        response = receive(client, 3)
        if sliding:
            assert response == ""
            response = receive(client, 1)
        assert response == candidate
        assert receive(client, 2) == ""
    # The initial review uses 2+3 seconds. The slide advances to the 3+1 window.
    reviewed_samples = (4 if sliding else 5) * SAMPLE_RATE
    assert model.calls[-2] == ([reviewed_samples], [])
    assert model.calls[-1] == ([reviewed_samples, 2 * SAMPLE_RATE], [recovered])


def test_multiple_switches_deliver_all_ready_words_and_only_hold_last(tmp_path):
    mark = SPK_CHANGE
    first = DIRECT + "第一句。" + mark + "第二句。" + mark + "第三句，"
    second = DIRECT + "还没说完。" + mark + "第四句。" + mark + "第五句。"
    model = PacketBackend([first, second, WAIT, DIRECT + "普通正文。"])
    with TestClient(make_app(model, debug_dir=tmp_path)) as client:
        assert receive(client, 3) == "第一句。" + mark + "第二句。"
        assert receive(client, 8) == mark + "第三句，还没说完。" + mark + "第四句。"
        assert receive(client, 2) == mark + "第五句。"
        assert receive(client, .75) == "普通正文。"
        assert client.get(BASE + "/result").json()["heard_seconds"] == pytest.approx(13.75)
    # Look at the actual next generation prompt. Each complete waveform and model
    # reply (including the marker and WAIT) occurs in it once and in order.
    assert [lengths[-1] for lengths, _ in model.calls] == [3 * SAMPLE_RATE, 8 * SAMPLE_RATE, 2 * SAMPLE_RATE, 12000]
    assert model.calls[-1][1] == [first, second, WAIT]
    rows = [json.loads(line) for line in next(tmp_path.rglob("events.jsonl")).read_text("utf-8").splitlines()]
    assert [row["待发说话段数"] for row in rows if row["事件"] == "换人回包"] == [1, 1, 0]
    assert len([row for row in rows if row["事件"] == "逐轮"]) == 4


def test_pending_segment_released_with_following_unmarked_text():
    model = PacketBackend([DIRECT + SPK_CHANGE + "Hello, ", DIRECT + "Anna here.", WAIT])
    with TestClient(make_app(model)) as client:
        assert receive(client, 2) == ""
        assert receive(client, 3) == SPK_CHANGE + "Hello, Anna here."
        assert receive(client, 3) == ""


@pytest.mark.parametrize("real_end", [False, True])
def test_pending_only_delivered_once_on_end(real_end):
    model = PacketBackend([DIRECT + SPK_CHANGE + "再见。", DIRECT + "继续开会。"])
    with TestClient(make_app(model)) as client:
        assert receive(client, 3) == ""
        for expected in (SPK_CHANGE + "再见。", ""):
            response = client.post(BASE + "/end", json={"post_msg_end_msg": real_end})
            assert response.status_code == 200
            assert response.json()["src"] == expected
        if real_end:
            assert send(client, 1).status_code == 409
        else:
            assert receive(client, 1) == "继续开会。"
    assert len(model.calls) == (1 if real_end else 2)


def test_nine_complete_spans_leave_only_one_pending_and_oversize_is_rejected():
    phrases = [f"说话人{i}。" for i in range(9)]
    model = PacketBackend([DIRECT + SPK_CHANGE.join(phrases), WAIT])
    with TestClient(make_app(model)) as client:
        assert send(client, 8 + 1 / SAMPLE_RATE).status_code == 413
        assert not model.calls
        assert receive(client, 8) == SPK_CHANGE.join(phrases[:-1])
        assert receive(client, 2) == SPK_CHANGE + phrases[-1]
    assert len(model.calls) == 2


def test_speaker_delay_off_returns_original_all_at_once():
    body = "对。" + SPK_CHANGE + "好的。"
    model = PacketBackend([DIRECT + body, WAIT])
    with TestClient(make_app(model, speaker_delay_enabled=False)) as client:
        assert receive(client, 3) == body
        assert receive(client, 3) == ""


def test_failed_packet_preserves_previous_pending_text_and_turn_number():
    class FailingOnce(PacketBackend):
        def generate(self, messages, audios):
            if len(self.calls) == 1:
                self.calls.append(None)
                raise MemoryError("failed audio worker")
            return super().generate(messages, audios)

    model = FailingOnce([DIRECT + SPK_CHANGE + "上句，", DIRECT + "下句。"])
    with TestClient(make_app(model)) as client:
        assert receive(client, 3) == ""
        failed = send(client, 8)
        assert failed.status_code == 500
        assert failed.json()["resume_turn"] == 3
        assert receive(client, 2) == SPK_CHANGE + "上句，下句。"
        state = client.get(BASE + "/result").json()
        assert state["turns"][0]["turn"] == 3
        assert state["heard_seconds"] == 13


def test_subsecond_packets_archive_whole_review_window_and_preserve_review_markers(tmp_path):
    # Quarter-second WAITs also trigger the optional eleventh-WAIT capture.
    # The 20th packet reaches 5s and must backfill even the early short packets.
    mark = SPK_CHANGE
    merged = DIRECT + "第一人。" + mark + "第二人。"
    model = PacketBackend([WAIT] * 20 + [merged, WAIT])
    app = create_app(lambda: model, ASRStreamOptions(protocol="speaker", enable_recovery=True),
                     debug_dir=tmp_path, save_wait_audio=True)
    with TestClient(app) as client:
        assert [receive(client, .25) for _ in range(19)] == [""] * 19
        assert receive(client, .25) == "第一人。"
        assert receive(client, 2) == mark + "第二人。"
    assert model.calls[-1][1] == [merged]
    assert model.calls[-1][0] == [5 * SAMPLE_RATE, 2 * SAMPLE_RATE]
    paths = list(tmp_path.rglob("*.wav"))
    assert len(paths) == 21
    rows = [json.loads(line) for line in next(tmp_path.rglob("events.jsonl")).read_text("utf-8").splitlines()]
    review, = [row for row in rows if row.get("原因") == "连续WAIT复核" and row["事件"] == "开始保存音频"]
    assert [p["轮"] for p in review["回补音频"]] == list(range(1, 21))
    assert all(path["音频文件"] for path in review["回补音频"])
