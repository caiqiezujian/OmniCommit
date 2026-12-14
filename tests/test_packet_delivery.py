"""Packet ingress, application-level speaker alignment, and model-history regressions."""
import json

import numpy as np
import pytest

from fastapi.testclient import TestClient

from omnicommit_asr.http_service import create_app
from omnicommit_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from omnicommit_asr.runtime.streaming import GenerationTruncated, SAMPLE_RATE
from omnicommit_asr.service_session import ASRStreamOptions


BASE = "/v1/meetings/example"


class PacketBackend:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []
        self.waves = []

    def generate(self, messages, audios):
        lengths = [len(audio) for audio in audios]
        history = [message["content"] for message in messages if message["role"] == "assistant"]
        self.calls.append((lengths, history))
        self.waves.append(tuple(audios))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return {"text": reply}


def make_app(model, **kwargs):
    return create_app(lambda: model, ASRStreamOptions(protocol="speaker"), **kwargs)


def send(client, seconds, value=0):
    samples = np.full(round(SAMPLE_RATE * seconds), value, dtype="<i2")
    return client.post(BASE + "/chunks", content=samples.tobytes(), headers={"content-type": "audio/pcm"})


def receive(client, seconds, value=0):
    response = send(client, seconds, value)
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


@pytest.mark.parametrize("first,second", [(8, 8), (.25, .375)], ids=["max_packets", "unpadded_short_packets"])
def test_leading_change_redecodes_original_pcm_once_and_replaces_translated_draft(first, second):
    intro = DIRECT + "请介绍一下自己。"
    draft = DIRECT + SPK_CHANGE + "你好。"
    korean = SPK_CHANGE + "안녕하세요. 저는 김민수입니다."
    model = PacketBackend([intro, draft, DIRECT + korean, WAIT])
    with TestClient(make_app(model)) as client:
        assert receive(client, 1, 100) == "请介绍一下自己。"
        assert receive(client, first, 200) == ""
        assert send(client, 8 + 1 / SAMPLE_RATE).status_code == 413
        assert receive(client, second, 300) == korean
        assert receive(client, 1, 400) == ""
        state = client.get(BASE + "/result").json()
        assert state["heard_seconds"] == pytest.approx(2 + first + second)
        assert state["turns"][0]["turn"] == 4
    first_length = round(SAMPLE_RATE * first)
    second_length = round(SAMPLE_RATE * second)
    joint = first_length + second_length
    assert model.calls == [
        ([SAMPLE_RATE], []),
        ([SAMPLE_RATE, max(first_length, SAMPLE_RATE // 2)], [intro]),
        ([SAMPLE_RATE, joint], [intro]),
        ([SAMPLE_RATE, joint, SAMPLE_RATE], [intro, DIRECT + korean])]
    expected = np.repeat([200, 300], [first_length, second_length]) / 32768
    np.testing.assert_array_equal(model.waves[2][-1], expected)
    assert model.waves[2][-1] is model.waves[3][1]
    assert all(call[0] is model.waves[0][0] for call in model.waves)


@pytest.mark.parametrize("marker", [SPK_CHANGE, ""], ids=["marked", "missing_marker"])
def test_mid_change_keeps_original_audio_with_only_sent_opening_and_completes_once(marker):
    intro = DIRECT + "晚点见。"
    opening = DIRECT + "你几点到？"
    answer = "我明天九点到。"
    model = PacketBackend([intro, opening + SPK_CHANGE + "我明天", DIRECT + marker + answer, WAIT])
    with TestClient(make_app(model)) as client:
        assert receive(client, 1, 100) == "晚点见。"
        assert receive(client, 3, 200) == "你几点到？"
        assert receive(client, 2, 300) == SPK_CHANGE + answer
        assert receive(client, 1, 400) == ""
    assert len(model.calls) == 4
    assert model.calls[2] == ([SAMPLE_RATE, 3 * SAMPLE_RATE, 2 * SAMPLE_RATE], [intro, opening])
    assert model.calls[3][1] == [intro, opening, DIRECT + SPK_CHANGE + answer]
    assert model.waves[1][1] is model.waves[2][1] is model.waves[3][1]


def test_new_change_during_leading_merge_switches_to_incremental_decode_without_third_merge():
    first = DIRECT + SPK_CHANGE + "上午"
    second = DIRECT + SPK_CHANGE + "上午九点。"
    third = DIRECT + SPK_CHANGE + "那我提前来。"
    model = PacketBackend([first, second + SPK_CHANGE + "那我", third, WAIT])
    with TestClient(make_app(model)) as client:
        assert receive(client, 3) == ""
        assert receive(client, 2) == SPK_CHANGE + "上午九点。"
        assert receive(client, 4) == SPK_CHANGE + "那我提前来。"
        assert receive(client, 1) == ""
    assert model.calls == [
        ([3 * SAMPLE_RATE], []), ([5 * SAMPLE_RATE], []),
        ([5 * SAMPLE_RATE, 4 * SAMPLE_RATE], [second]),
        ([5 * SAMPLE_RATE, 4 * SAMPLE_RATE, SAMPLE_RATE], [second, third])]


@pytest.mark.parametrize("opening", ["", "请介绍一下自己。"])
def test_draft_due_on_wait_does_not_also_start_a_five_second_review(opening):
    first = DIRECT + opening + SPK_CHANGE + "你好。"
    model = PacketBackend([first, WAIT, WAIT, WAIT, WAIT, DIRECT + "重新听到了。"])
    options = ASRStreamOptions(protocol="speaker", enable_recovery=True)
    with TestClient(create_app(lambda: model, options)) as client:
        assert receive(client, 1) == opening
        assert receive(client, 5) == SPK_CHANGE + "你好。"
        assert len(model.calls) == 2
        assert receive(client, 2) == ""
        assert model.calls[2][1] == [first, WAIT]
        assert receive(client, 2) == ""
        assert receive(client, 1) == "重新听到了。"
    assert len(model.calls) == 6
    assert model.calls[-1] == ([5 * SAMPLE_RATE], [])


@pytest.mark.parametrize("failure", [GenerationTruncated("vLLM", 64, 80, 64, 4352), RuntimeError("busy")])
def test_failed_leading_merge_decodes_new_packet_only_with_original_draft(failure):
    first = DIRECT + SPK_CHANGE + "我明天"
    second = DIRECT + "九点到。"
    model = PacketBackend([first, failure, second, WAIT])
    with TestClient(make_app(model)) as client:
        assert receive(client, 2) == ""
        assert receive(client, 3) == SPK_CHANGE + "我明天九点到。"
        assert receive(client, 1) == ""
    assert model.calls == [
        ([2 * SAMPLE_RATE], []), ([5 * SAMPLE_RATE], []),
        ([2 * SAMPLE_RATE, 3 * SAMPLE_RATE], [first]),
        ([2 * SAMPLE_RATE, 3 * SAMPLE_RATE, SAMPLE_RATE], [first, second])]


@pytest.mark.parametrize("leading", ["", SPK_CHANGE], ids=["mid_packet", "leading_and_mid_packet"])
def test_multiple_switches_deliver_all_ready_words_and_only_hold_last(tmp_path, leading):
    mark = SPK_CHANGE
    first_sent = leading + "第一句。" + mark + "第二句。"
    first = DIRECT + first_sent + mark + "第三句，"
    second_sent = mark + "第三句，还没说完。" + mark + "第四句。"
    second = DIRECT + second_sent + mark + "第五句。"
    model = PacketBackend([first, second, WAIT, DIRECT + "普通正文。"])
    with TestClient(make_app(model, debug_dir=tmp_path)) as client:
        assert receive(client, 3) == first_sent
        assert receive(client, 8) == second_sent
        assert receive(client, 2) == mark + "第五句。"
        assert receive(client, .75) == "普通正文。"
        assert client.get(BASE + "/result").json()["heard_seconds"] == pytest.approx(13.75)
    # The first two replies are trimmed before the next incremental decode.
    # WAIT releases the last draft and restores its full reply in history.
    assert model.calls == [
        ([3 * SAMPLE_RATE], []),
        ([3 * SAMPLE_RATE, 8 * SAMPLE_RATE], [DIRECT + first_sent]),
        ([3 * SAMPLE_RATE, 8 * SAMPLE_RATE, 2 * SAMPLE_RATE], [DIRECT + first_sent, DIRECT + second_sent]),
        ([3 * SAMPLE_RATE, 8 * SAMPLE_RATE, 2 * SAMPLE_RATE, 12000], [DIRECT + first_sent, second, WAIT])]
    rows = [json.loads(line) for line in next(tmp_path.rglob("events.jsonl")).read_text("utf-8").splitlines()]
    assert [row["待发说话段数"] for row in rows if row["事件"] == "换人回包"] == [1, 1, 0]
    assert len([row for row in rows if row["事件"] == "逐轮"]) == 4


def test_pending_segment_released_with_following_unmarked_text():
    model = PacketBackend([DIRECT + SPK_CHANGE + "Hello, ", DIRECT + "Hello, Anna here.", WAIT])
    with TestClient(make_app(model)) as client:
        assert receive(client, 2) == ""
        assert receive(client, 3) == SPK_CHANGE + "Hello, Anna here."
        assert receive(client, 3) == ""
    assert model.calls[-1] == ([5 * SAMPLE_RATE, 3 * SAMPLE_RATE], [DIRECT + SPK_CHANGE + "Hello, Anna here."])


def test_joint_decode_reuses_a_full_audio_slot_instead_of_evicting_the_prefix():
    intro = DIRECT + "请说。"
    complete = DIRECT + SPK_CHANGE + "明天见。"
    model = PacketBackend([intro, DIRECT + SPK_CHANGE + "明天", complete, WAIT])
    model.max_audio_turns = 2
    with TestClient(make_app(model)) as client:
        assert [receive(client, 1) for _ in range(4)] == ["请说。", "", SPK_CHANGE + "明天见。", ""]
    assert model.calls[2:] == [([SAMPLE_RATE, 2 * SAMPLE_RATE], [intro]),
                               ([2 * SAMPLE_RATE, SAMPLE_RATE], [complete])]


@pytest.mark.parametrize("first_len", [1, 3])
def test_window_rotation_keeps_the_pending_pair_only_if_it_fits(first_len):
    intro = DIRECT + "之前的内容。"
    opening = DIRECT + "几点？"
    held = SPK_CHANGE + "九点。"
    next_body = SPK_CHANGE + "九点开会。" if first_len == 1 else "请准时。"
    model = PacketBackend([intro, opening + held, DIRECT + next_body])
    options = ASRStreamOptions(window_seconds=4, discard_seconds=4)
    with TestClient(create_app(lambda: model, options)) as client:
        assert receive(client, 4 - first_len) == "之前的内容。"
        assert receive(client, first_len) == "几点？"
        assert receive(client, 2) == (next_body if first_len == 1 else held + next_body)
    assert model.calls[-1] == (([SAMPLE_RATE, 2 * SAMPLE_RATE], [opening]) if first_len == 1
                               else ([2 * SAMPLE_RATE], []))


def test_incremental_truncation_restores_original_reply_for_one_fallback(tmp_path):
    opening = DIRECT + "几点？"
    first = opening + SPK_CHANGE + "明天"
    second = DIRECT + "九点。"
    failure = GenerationTruncated("vLLM", 64, 80, 64, 4352)
    model = PacketBackend([first, failure, second, WAIT])
    with TestClient(make_app(model, debug_dir=tmp_path)) as client:
        assert receive(client, 2) == "几点？"
        assert receive(client, 3) == SPK_CHANGE + "明天九点。"
        assert receive(client, 1) == ""
    assert [history for _, history in model.calls] == [[], [opening], [first], [first, second]]
    rows = [json.loads(line) for line in next(tmp_path.rglob("events.jsonl")).read_text("utf8").splitlines()]
    calls, = [r["实际模型调用"] for r in rows if r["事件"] == "逐轮" and r["轮"] == 2]
    assert [call["方式"] for call in calls] == ["换人增量解码", "换人回退单包解码"]
    assert [call["最近前置音频和回复"][0]["回复"] for call in calls] == [opening, first]


def test_repeated_guard_counts_a_replaced_leading_speaker_exactly_once():
    first = DIRECT + "我知道。"
    change = DIRECT + SPK_CHANGE + "我知道。"
    model = PacketBackend([first, change, change, WAIT])
    with TestClient(make_app(model)) as client:
        assert [receive(client, 1) for _ in range(4)] == ["我知道。", "", SPK_CHANGE + "我知道。", ""]
    assert model.calls[-1][1] == [first, change]


def test_pending_speaker_survives_cross_turn_repetition_without_an_extra_retry():
    known = DIRECT + "我知道。"
    held = SPK_CHANGE + "下一个问题。"
    model = PacketBackend([known, known + held, known, WAIT])
    with TestClient(make_app(model)) as client:
        assert [receive(client, 1) for _ in range(4)] == ["我知道。", "我知道。", held, ""]
    assert len(model.calls) == 4
    assert model.calls[-1][1] == [known, known + held, WAIT]


@pytest.mark.parametrize("opening", ["", "结束了吗？"])
@pytest.mark.parametrize("real_end", [False, True])
def test_pending_only_delivered_once_on_end(real_end, opening):
    first = DIRECT + opening + SPK_CHANGE + "再见。"
    model = PacketBackend([first, DIRECT + "继续开会。"])
    with TestClient(make_app(model)) as client:
        assert receive(client, 3) == opening
        for expected in (SPK_CHANGE + "再见。", ""):
            response = client.post(BASE + "/end", json={"post_msg_end_msg": real_end})
            assert response.status_code == 200
            assert response.json()["src"] == expected
        if real_end:
            assert send(client, 1).status_code == 409
        else:
            assert receive(client, 1) == "继续开会。"
            assert model.calls[-1] == ([3 * SAMPLE_RATE, SAMPLE_RATE], [first])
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
    assert model.calls[-1] == ([3 * SAMPLE_RATE] * 2, [DIRECT + body])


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


def test_leading_switch_from_wait_review_uses_full_review_audio_as_merge_source():
    merged = DIRECT + SPK_CHANGE + "안녕하세요."
    model = PacketBackend([WAIT, WAIT, DIRECT + SPK_CHANGE + "你好。", merged, WAIT])
    options = ASRStreamOptions(protocol="speaker", enable_recovery=True)
    with TestClient(create_app(lambda: model, options)) as client:
        assert receive(client, 2, 100) == ""
        assert receive(client, 3, 200) == ""
        assert receive(client, 1, 300) == SPK_CHANGE + "안녕하세요."
        assert receive(client, 1, 400) == ""
    assert model.calls[2:] == [([5 * SAMPLE_RATE], []), ([6 * SAMPLE_RATE], []),
                               ([6 * SAMPLE_RATE, SAMPLE_RATE], [merged])]
    expected = np.repeat([100, 200, 300], [2 * SAMPLE_RATE, 3 * SAMPLE_RATE, SAMPLE_RATE]) / 32768
    np.testing.assert_array_equal(model.waves[3][-1], expected)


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
    assert model.calls[-1] == ([5 * SAMPLE_RATE, 2 * SAMPLE_RATE], [DIRECT + "第一人。"])
    paths = list(tmp_path.rglob("*.wav"))
    assert len(paths) == 21
    rows = [json.loads(line) for line in next(tmp_path.rglob("events.jsonl")).read_text("utf-8").splitlines()]
    review, = [row for row in rows if row.get("原因") == "连续WAIT复核" and row["事件"] == "开始保存音频"]
    assert [p["轮"] for p in review["回补音频"]] == list(range(1, 21))
    assert all(path["音频文件"] for path in review["回补音频"])
