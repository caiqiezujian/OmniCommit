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
    model = PacketBackend([intro, draft, DIRECT + "我是金民秀。", DIRECT + korean, WAIT])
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
        ([SAMPLE_RATE, max(first_length, SAMPLE_RATE // 2), max(second_length, SAMPLE_RATE // 2)], [intro, draft]),
        ([SAMPLE_RATE, joint], [intro]),
        ([SAMPLE_RATE, joint, SAMPLE_RATE], [intro, DIRECT + korean])]
    expected = np.repeat([200, 300], [first_length, second_length]) / 32768
    np.testing.assert_array_equal(model.waves[3][-1], expected)
    assert model.waves[3][-1] is model.waves[4][1]
    assert all(call[0] is model.waves[0][0] for call in model.waves)


@pytest.mark.parametrize("marker", [SPK_CHANGE, ""], ids=["marked", "missing_marker"])
def test_mid_change_keeps_original_audio_with_only_sent_opening_and_completes_once(marker):
    intro = DIRECT + "晚点见。"
    opening = DIRECT + "你几点到？"
    answer = "我明天九点到。"
    draft = opening + SPK_CHANGE + "我明天"
    model = PacketBackend([intro, draft, DIRECT + "十点到。", DIRECT + marker + answer, WAIT])
    with TestClient(make_app(model)) as client:
        assert receive(client, 1, 100) == "晚点见。"
        assert receive(client, 3, 200) == "你几点到？"
        assert receive(client, 2, 300) == SPK_CHANGE + answer
        assert receive(client, 1, 400) == ""
    lengths = [SAMPLE_RATE, 3 * SAMPLE_RATE, 2 * SAMPLE_RATE]
    assert model.calls[2:] == [
        (lengths, [intro, draft]),
        (lengths[1:], [opening]),
        (lengths[1:] + [SAMPLE_RATE], [opening, DIRECT + SPK_CHANGE + answer])]
    assert model.waves[2][1] is model.waves[1][1]
    assert all(call[0] is model.waves[1][1] for call in model.waves[3:])


@pytest.mark.parametrize("probe", [WAIT, DIRECT + "我是金民秀。"], ids=["after_wait", "immediate"])
def test_incremental_replay_skips_exact_sent_opening_even_when_draft_language_changes(probe):
    opening = DIRECT + "请介绍一下自己。"
    draft = opening + SPK_CHANGE + "你好。"
    final = SPK_CHANGE + "안녕하세요. 저는 김민수입니다."
    model = PacketBackend([draft, probe, opening + final, WAIT])
    with TestClient(make_app(model)) as client:
        assert receive(client, 1) == "请介绍一下自己。"
        if probe == WAIT:
            assert receive(client, 1) == ""
        assert receive(client, 1) == final
        assert receive(client, 1) == ""
    assert [history for _, history in model.calls] == [[], [draft], [opening], [opening, DIRECT + final]]


def test_new_change_during_leading_merge_switches_to_incremental_decode_without_third_merge():
    first = DIRECT + SPK_CHANGE + "上午"
    second = DIRECT + SPK_CHANGE + "上午九点。"
    third = DIRECT + SPK_CHANGE + "那我提前来。"
    combined = second + SPK_CHANGE + "那我"
    model = PacketBackend([first, DIRECT + "九点。", combined, DIRECT + "提前来。", third, WAIT])
    with TestClient(make_app(model)) as client:
        assert receive(client, 3) == ""
        assert receive(client, 2) == SPK_CHANGE + "上午九点。"
        assert receive(client, 4) == SPK_CHANGE + "那我提前来。"
        assert receive(client, 1) == ""
    assert model.calls == [
        ([3 * SAMPLE_RATE], []), ([3 * SAMPLE_RATE, 2 * SAMPLE_RATE], [first]),
        ([5 * SAMPLE_RATE], []),
        ([5 * SAMPLE_RATE, 4 * SAMPLE_RATE], [combined]),
        ([5 * SAMPLE_RATE, 4 * SAMPLE_RATE], [second]),
        ([5 * SAMPLE_RATE, 4 * SAMPLE_RATE, SAMPLE_RATE], [second, third])]


@pytest.mark.parametrize("opening", ["", "你同意吗？"])
def test_probe_with_another_change_releases_previous_draft_without_redecode(opening):
    speakers = [SPK_CHANGE + text for text in ("好的。", "下周见。", "到时候联系。")]
    first = DIRECT + opening + speakers[0]
    second = DIRECT + speakers[1]
    third = DIRECT + speakers[2]
    model = PacketBackend([first, second, third])
    with TestClient(make_app(model)) as client:
        assert receive(client, 2) == opening
        assert receive(client, 3) == speakers[0]
        assert receive(client, 1) == speakers[1]
        assert client.post(BASE + "/end", json={"post_msg_end_msg": False}).json()["src"] == speakers[2]
    assert [history for _, history in model.calls] == [[], [first], [first, second]]


@pytest.mark.parametrize("opening", ["", "请介绍一下自己。", "你好。" + SPK_CHANGE + "你呢？"],
                         ids=["leading", "middle", "multiple"])
@pytest.mark.parametrize("lengths", [(8, 8, 8), (.25, .375, 1.125)], ids=["max", "short"])
def test_after_one_wait_next_packet_decodes_joint_audio_only_and_commits_latest(opening, lengths):
    intro = DIRECT + "请开始。"
    draft = DIRECT + opening + SPK_CHANGE + "你好。"
    final = SPK_CHANGE + "안녕하세요. 저는 김민수입니다."
    model = PacketBackend([intro, draft, WAIT, DIRECT + final, WAIT])
    with TestClient(make_app(model)) as client:
        assert receive(client, 1, 100) == "请开始。"
        assert receive(client, lengths[0], 200) == opening
        assert receive(client, lengths[1], 300) == ""
        assert receive(client, lengths[2], 400) == final
        assert receive(client, 1, 500) == ""
        assert client.get(BASE + "/result").json()["heard_seconds"] == pytest.approx(2 + sum(lengths))

    # The probe sees the full draft. On the next request use the previous
    # speaker's prefix and an exact, unpadded concatenation of the pending PCM.
    samples = [round(t * SAMPLE_RATE) for t in lengths]
    first, second, _ = [max(n, SAMPLE_RATE // 2) for n in samples]
    prefix = [DIRECT + opening] if opening else [intro]
    merged = ([first, sum(samples[1:])] if opening else [SAMPLE_RATE, sum(samples)])
    assert model.calls == [
        ([SAMPLE_RATE], []),
        ([SAMPLE_RATE, first], [intro]),
        ([SAMPLE_RATE, first, second], [intro, draft]),
        (merged, prefix),
        (merged + [SAMPLE_RATE], prefix + [DIRECT + final])]
    expected = np.repeat([200, 300, 400], samples) / 32768
    np.testing.assert_array_equal(model.waves[3][-1], expected[samples[0]:] if opening else expected)
    assert model.waves[3][-1] is model.waves[4][-2]
    assert all(call[0] is model.waves[0][0] for call in model.waves[:3])
    retained = model.waves[1][1] if opening else model.waves[0][0]
    assert all(call[0] is retained for call in model.waves[3:])


def test_switches_in_three_packet_result_keep_only_last_speaker_for_next_turn():
    first = DIRECT + SPK_CHANGE + "好的。"
    sent = SPK_CHANGE + "行。" + SPK_CHANGE + "那明天见。"
    joint = DIRECT + sent + SPK_CHANGE + "记得"
    final = SPK_CHANGE + "记得带上资料。"
    model = PacketBackend([first, WAIT, joint, DIRECT + "带上文件。", DIRECT + final, WAIT])
    with TestClient(make_app(model)) as client:
        assert [receive(client, 1) for _ in range(5)] == ["", "", sent, final, ""]
    assert model.calls[2:] == [
        ([3 * SAMPLE_RATE], []),
        ([3 * SAMPLE_RATE, SAMPLE_RATE], [joint]),
        ([3 * SAMPLE_RATE, SAMPLE_RATE], [DIRECT + sent]),
        ([3 * SAMPLE_RATE, SAMPLE_RATE, SAMPLE_RATE], [DIRECT + sent, DIRECT + final])]


@pytest.mark.parametrize("opening", ["", "几点？"])
def test_failed_joint_after_wait_decodes_current_packet_with_original_history(opening):
    first = DIRECT + opening + SPK_CHANGE + "明天"
    last = DIRECT + "九点。"
    model = PacketBackend([first, WAIT, RuntimeError("busy"), last, WAIT])
    with TestClient(make_app(model)) as client:
        assert [receive(client, 1) for _ in range(4)] == [opening, "", SPK_CHANGE + "明天九点。", ""]
    assert model.calls[2] == (([SAMPLE_RATE, 2 * SAMPLE_RATE], [DIRECT + opening]) if opening
                              else ([3 * SAMPLE_RATE], []))
    assert model.calls[3:] == [([SAMPLE_RATE] * 3, [first, WAIT]),
                               ([SAMPLE_RATE] * 4, [first, WAIT, last])]


@pytest.mark.parametrize("opening", ["", "请介绍一下自己。"])
def test_wait_after_speaker_holds_once_and_does_not_start_a_five_second_review(opening):
    first = DIRECT + opening + SPK_CHANGE + "你好。"
    model = PacketBackend([first, WAIT, WAIT, WAIT, WAIT, WAIT, DIRECT + "重新听到了。"])
    options = ASRStreamOptions(protocol="speaker", enable_recovery=True)
    with TestClient(create_app(lambda: model, options)) as client:
        assert receive(client, 1) == opening
        assert receive(client, 5) == ""
        assert model.calls[1:] == [([SAMPLE_RATE, 5 * SAMPLE_RATE], [first])]
        assert receive(client, 1) == SPK_CHANGE + "你好。"
        assert len(model.calls) == 3
        assert receive(client, 2) == ""
        assert model.calls[3][1] == [first, WAIT, WAIT]
        assert receive(client, 2) == ""
        assert receive(client, 1) == "重新听到了。"
    assert len(model.calls) == 7
    assert model.calls[-1] == ([5 * SAMPLE_RATE], [])


@pytest.mark.parametrize("guarded", [DIRECT + "对，" * 12, DIRECT + "Thank you.", DIRECT + "   "])
def test_synthetic_wait_cannot_extend_speaker_delay(guarded):
    first = DIRECT + SPK_CHANGE + "你好。"
    model = PacketBackend([first, guarded, DIRECT + "继续。"])
    with TestClient(make_app(model)) as client:
        assert [receive(client, 1) for _ in range(3)] == ["", SPK_CHANGE + "你好。", "继续。"]
    assert [history for _, history in model.calls] == [[], [first], [first, WAIT]]


@pytest.mark.parametrize("failure", [WAIT, GenerationTruncated("vLLM", 64, 80, 64, 4352),
                                     RuntimeError("busy"), DIRECT + "对，" * 12])
def test_invalid_leading_merge_keeps_valid_probe_instead_of_a_third_decode(failure):
    first = DIRECT + SPK_CHANGE + "我明天"
    second = DIRECT + "九点到。"
    model = PacketBackend([first, second, failure, WAIT])
    with TestClient(make_app(model)) as client:
        assert receive(client, 2) == ""
        assert receive(client, 3) == SPK_CHANGE + "我明天九点到。"
        assert receive(client, 1) == ""
    assert model.calls == [
        ([2 * SAMPLE_RATE], []), ([2 * SAMPLE_RATE, 3 * SAMPLE_RATE], [first]),
        ([5 * SAMPLE_RATE], []),
        ([2 * SAMPLE_RATE, 3 * SAMPLE_RATE, SAMPLE_RATE], [first, second])]


@pytest.mark.parametrize("leading", ["", SPK_CHANGE], ids=["mid_packet", "leading_and_mid_packet"])
def test_multiple_switches_deliver_all_ready_words_and_only_hold_last(tmp_path, leading):
    mark = SPK_CHANGE
    first_sent = leading + "第一句。" + mark + "第二句。"
    first = DIRECT + first_sent + mark + "第三句，"
    second_sent = mark + "第三句，还没说完。" + mark + "第四句。"
    second_opening = DIRECT + "还没说完。" + mark + "第四句。"
    second = second_opening + mark + "第五句。"
    final = DIRECT + mark + "第五句说完了。"
    model = PacketBackend([first, second, DIRECT + "结束。", final, DIRECT + "普通正文。"])
    with TestClient(make_app(model, debug_dir=tmp_path)) as client:
        assert receive(client, 3) == first_sent
        assert receive(client, 8) == second_sent
        assert receive(client, 2) == mark + "第五句说完了。"
        assert receive(client, .75) == "普通正文。"
        assert client.get(BASE + "/result").json()["heard_seconds"] == pytest.approx(13.75)
    # A new switch in the probe closes the previous speaker. The final
    # re-decode keeps just the most recently sent opening and its audio.
    assert model.calls == [
        ([3 * SAMPLE_RATE], []),
        ([3 * SAMPLE_RATE, 8 * SAMPLE_RATE], [first]),
        ([3 * SAMPLE_RATE, 8 * SAMPLE_RATE, 2 * SAMPLE_RATE], [first, second]),
        ([8 * SAMPLE_RATE, 2 * SAMPLE_RATE], [second_opening]),
        ([8 * SAMPLE_RATE, 2 * SAMPLE_RATE, 12000], [second_opening, final])]
    rows = [json.loads(line) for line in next(tmp_path.rglob("events.jsonl")).read_text("utf-8").splitlines()]
    assert [row["待发说话段数"] for row in rows if row["事件"] == "换人回包"] == [1, 1, 0]
    assert len([row for row in rows if row["事件"] == "逐轮"]) == 4


def test_pending_segment_released_with_following_unmarked_text():
    model = PacketBackend([DIRECT + SPK_CHANGE + "Hello, ", DIRECT + "Anna here.", DIRECT + "Hello, Anna here.", WAIT])
    with TestClient(make_app(model)) as client:
        assert receive(client, 2) == ""
        assert receive(client, 3) == SPK_CHANGE + "Hello, Anna here."
        assert receive(client, 3) == ""
    assert model.calls[-1] == ([5 * SAMPLE_RATE, 3 * SAMPLE_RATE], [DIRECT + SPK_CHANGE + "Hello, Anna here."])


def test_joint_decode_reuses_a_full_audio_slot_instead_of_evicting_the_prefix():
    intro = DIRECT + "请说。"
    complete = DIRECT + SPK_CHANGE + "明天见。"
    draft = DIRECT + SPK_CHANGE + "明天"
    model = PacketBackend([intro, draft, DIRECT + "见。", complete, WAIT])
    model.max_audio_turns = 2
    with TestClient(make_app(model)) as client:
        assert [receive(client, 1) for _ in range(4)] == ["请说。", "", SPK_CHANGE + "明天见。", ""]
    assert model.calls[2:] == [([SAMPLE_RATE, SAMPLE_RATE], [draft]),
                               ([SAMPLE_RATE, 2 * SAMPLE_RATE], [intro]),
                               ([2 * SAMPLE_RATE, SAMPLE_RATE], [complete])]


def test_three_packet_merge_restores_prefix_omitted_only_for_the_probe(tmp_path):
    intro = DIRECT + "请开始。"
    draft = DIRECT + SPK_CHANGE + "你好。"
    final = DIRECT + SPK_CHANGE + "안녕하세요."
    model = PacketBackend([intro, draft, WAIT, final, WAIT])
    model.max_audio_turns = 2
    with TestClient(make_app(model, debug_dir=tmp_path)) as client:
        health = client.get("/health").json()
        assert health["speaker_delay_packets"] == 1
        assert health["speaker_delay_max_packets"] == 2
        assert [receive(client, 1) for _ in range(5)] == ["请开始。", "", "", SPK_CHANGE + "안녕하세요.", ""]
    assert model.calls[2:] == [
        ([SAMPLE_RATE, SAMPLE_RATE], [draft]),
        ([SAMPLE_RATE, 3 * SAMPLE_RATE], [intro]),
        ([3 * SAMPLE_RATE, SAMPLE_RATE], [final])]
    rows = [json.loads(line) for line in next(tmp_path.rglob("events.jsonl")).read_text("utf8").splitlines()]
    fourth, = [r for r in rows if r["事件"] == "逐轮" and r["轮"] == 4]
    call, = fourth["实际模型调用"]
    assert call["方式"] == "换人合并解码" and call["本次待识别音频_s"] == [1, 4]
    assert fourth["本步写入模型历史"] == {"音频_s": [1, 4], "回复": final}


@pytest.mark.parametrize("opening", ["", "你几点到？"])
def test_truncated_after_wait_reports_actual_audio_and_retries_only_new_packet(tmp_path, opening):
    first = DIRECT + opening + SPK_CHANGE + "明天"
    failure = GenerationTruncated("vLLM", 64, 80, 64, 4352)
    model = PacketBackend([first, WAIT, failure, DIRECT + "九点。"])
    with TestClient(make_app(model, debug_dir=tmp_path)) as client:
        assert [receive(client, 1) for _ in range(3)] == [opening, "", SPK_CHANGE + "明天九点。"]
    rows = [json.loads(line) for line in next(tmp_path.rglob("events.jsonl")).read_text("utf8").splitlines()]
    capped, = [r for r in rows if r["事件"] == "解码触顶"]
    joint, fallback = next(r["实际模型调用"] for r in rows if r["事件"] == "逐轮" and r["轮"] == 3)
    assert capped["换人合并音频_s"] == joint["本次待识别音频_s"] == ([1, 3] if opening else [0, 3])
    assert fallback["方式"] == "换人回退单包解码" and fallback["本次待识别音频_s"] == [2, 3]
    assert model.calls[-1] == ([SAMPLE_RATE] * 3, [first, WAIT])


def test_speaker_wait_overflow_respects_backend_audio_slots():
    draft = SPK_CHANGE + "你好。"
    model = PacketBackend([DIRECT + "请说。", WAIT, DIRECT + draft, WAIT, DIRECT + "我是金民秀。"])
    model.max_audio_turns = 2
    model.max_audio_seconds = 24
    with TestClient(make_app(model)) as client:
        assert [receive(client, n) for n in [1, 4, 8, 8, 8]] == [
            "请说。", "", "", "", draft + "我是金民秀。"]
    assert len(model.calls) == 5
    assert all(len(lengths) <= 2 for lengths, _ in model.calls)
    assert model.calls[-1] == ([8 * SAMPLE_RATE] * 2, [WAIT])


def test_short_speaker_history_log_matches_audio_at_rotation(tmp_path):
    anchor = DIRECT + "请说。"
    final = SPK_CHANGE + "안녕하세요."
    model = PacketBackend([DIRECT + "前文。", anchor, WAIT, WAIT, DIRECT + SPK_CHANGE + "你好。", WAIT, DIRECT + final])
    options = ASRStreamOptions(protocol="speaker", window_seconds=6, discard_seconds=6, enable_recovery=True)
    with TestClient(create_app(lambda: model, options, debug_dir=tmp_path)) as client:
        assert [receive(client, 1) for _ in range(7)] == ["前文。", "请说。", "", "", "", "", final]
    assert model.calls[-1] == ([SAMPLE_RATE, 5 * SAMPLE_RATE], [anchor])
    rows = [json.loads(line) for line in next(tmp_path.rglob("events.jsonl")).read_text("utf8").splitlines()]
    turn, = [row for row in rows if row.get("轮") == 7 and row["事件"] == "逐轮"]
    call, = turn["实际模型调用"]
    assert (call["方式"], call["本次待识别音频_s"]) == ("换人合并解码", [2, 7])
    assert turn["本步写入模型历史"] == {"音频_s": [2, 7], "回复": DIRECT + final}
    pending, = [row for row in rows if row.get("包") == 6 and row["事件"] == "换人回包"]
    assert "未出字的音频" in pending["下一包处理"]
    decision, = [row for row in rows if row.get("包") == 7 and row["事件"] == "换人回包"]
    assert (decision["重解保留DIRECT轮"], decision["合并的换人前WAIT轮"]) == (2, [3, 4])
    assert [r["原因"] for r in rows if r["事件"] == "窗口裁剪"] == ["换人重解后采用短历史"]


@pytest.mark.parametrize("first_len", [1, 3])
def test_window_rotation_keeps_the_pending_pair_only_if_it_fits(first_len):
    intro = DIRECT + "之前的内容。"
    opening = DIRECT + "几点？"
    held = SPK_CHANGE + "九点。"
    next_body = SPK_CHANGE + "九点开会。" if first_len == 1 else "请准时。"
    probe = [DIRECT + "开会。"] if first_len == 1 else []
    model = PacketBackend([intro, opening + held, *probe, DIRECT + next_body])
    options = ASRStreamOptions(window_seconds=4, discard_seconds=4)
    with TestClient(create_app(lambda: model, options)) as client:
        assert receive(client, 4 - first_len) == "之前的内容。"
        assert receive(client, first_len) == "几点？"
        assert receive(client, 2) == (next_body if first_len == 1 else held + next_body)
    assert model.calls[-1] == (([SAMPLE_RATE, 2 * SAMPLE_RATE], [opening]) if first_len == 1
                               else ([2 * SAMPLE_RATE], []))


@pytest.mark.parametrize("opening", ["", "几点？"])
def test_rotation_after_wait_preserves_entire_pending_pair_when_it_fits(opening):
    intro = DIRECT + "准备出发。"
    first = DIRECT + opening + SPK_CHANGE + "明天"
    final = DIRECT + SPK_CHANGE + "明天九点。"
    model = PacketBackend([intro, first, WAIT, final, WAIT])
    options = ASRStreamOptions(window_seconds=4, discard_seconds=4)
    with TestClient(create_app(lambda: model, options)) as client:
        assert [receive(client, t) for t in (2, 1, 1, 1, 1)] == [
            "准备出发。", opening, "", SPK_CHANGE + "明天九点。", ""]
    lengths, history = ([SAMPLE_RATE, 2 * SAMPLE_RATE], [DIRECT + opening]) if opening else ([3 * SAMPLE_RATE], [])
    assert model.calls[3:] == [(lengths, history), (lengths + [SAMPLE_RATE], history + [final])]


def test_incremental_truncation_restores_original_reply_and_uses_probe_once(tmp_path):
    opening = DIRECT + "几点？"
    first = opening + SPK_CHANGE + "明天"
    second = DIRECT + "九点。"
    failure = GenerationTruncated("vLLM", 64, 80, 64, 4352)
    model = PacketBackend([first, second, failure, WAIT])
    with TestClient(make_app(model, debug_dir=tmp_path)) as client:
        assert receive(client, 2) == "几点？"
        assert receive(client, 3) == SPK_CHANGE + "明天九点。"
        assert receive(client, 1) == ""
    assert [history for _, history in model.calls] == [[], [first], [opening], [first, second]]
    rows = [json.loads(line) for line in next(tmp_path.rglob("events.jsonl")).read_text("utf8").splitlines()]
    calls, = [r["实际模型调用"] for r in rows if r["事件"] == "逐轮" and r["轮"] == 2]
    assert [call["方式"] for call in calls] == ["换人预判", "换人增量解码"]
    assert [call["最近前置音频和回复"][0]["回复"] for call in calls] == [first, opening]


@pytest.mark.parametrize("opening", ["", "几点？"])
def test_failed_probe_still_attempts_one_boundary_redecode(opening):
    first = DIRECT + opening + SPK_CHANGE + "明天"
    final = DIRECT + SPK_CHANGE + "明天九点。"
    model = PacketBackend([first, GenerationTruncated("vLLM", 64, 80, 64, 4352), final, WAIT])
    with TestClient(make_app(model)) as client:
        assert receive(client, 2) == opening
        assert receive(client, 3) == SPK_CHANGE + "明天九点。"
        assert receive(client, 1) == ""
    prefix = [DIRECT + opening] if opening else []
    assert [history for _, history in model.calls] == [[], [first], prefix, prefix + [final]]


def test_repeated_guard_counts_a_replaced_leading_speaker_exactly_once():
    first = DIRECT + "我知道。"
    change = DIRECT + SPK_CHANGE + "我知道。"
    model = PacketBackend([first, change, DIRECT + "知道。", change, WAIT])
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


@pytest.mark.parametrize("wait", [False, True], ids=["after_switch", "after_wait"])
@pytest.mark.parametrize("opening", ["", "结束了吗？"])
@pytest.mark.parametrize("real_end", [False, True])
def test_pending_only_delivered_once_on_end(real_end, opening, wait):
    first = DIRECT + opening + SPK_CHANGE + "再见。"
    history = [first, WAIT] if wait else [first]
    model = PacketBackend([*history, DIRECT + "继续开会。"])
    with TestClient(make_app(model)) as client:
        assert receive(client, 3) == opening
        if wait:
            assert receive(client, 2) == ""
        for expected in (SPK_CHANGE + "再见。", ""):
            response = client.post(BASE + "/end", json={"post_msg_end_msg": real_end})
            assert response.status_code == 200
            assert response.json()["src"] == expected
        if real_end:
            assert send(client, 1).status_code == 409
        else:
            assert receive(client, 1) == "继续开会。"
            lengths = [3 * SAMPLE_RATE, 2 * SAMPLE_RATE] if wait else [3 * SAMPLE_RATE]
            assert model.calls[-1] == (lengths + [SAMPLE_RATE], history)
    assert len(model.calls) == len(history) + int(not real_end)


def test_nine_complete_spans_leave_only_one_pending_and_oversize_is_rejected():
    phrases = [f"说话人{i}。" for i in range(9)]
    model = PacketBackend([DIRECT + SPK_CHANGE.join(phrases), WAIT, WAIT])
    with TestClient(make_app(model)) as client:
        assert send(client, 8 + 1 / SAMPLE_RATE).status_code == 413
        assert not model.calls
        assert receive(client, 8) == SPK_CHANGE.join(phrases[:-1])
        assert receive(client, 2) == ""
        assert receive(client, 1) == SPK_CHANGE + phrases[-1]
    assert len(model.calls) == 3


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
    draft = DIRECT + SPK_CHANGE + "你好。"
    model = PacketBackend([WAIT, WAIT, draft, DIRECT + "欢迎。", merged, WAIT])
    options = ASRStreamOptions(protocol="speaker", enable_recovery=True)
    with TestClient(create_app(lambda: model, options)) as client:
        assert receive(client, 2, 100) == ""
        assert receive(client, 3, 200) == ""
        assert receive(client, 1, 300) == SPK_CHANGE + "안녕하세요."
        assert receive(client, 1, 400) == ""
    assert model.calls[2:] == [([5 * SAMPLE_RATE], []), ([5 * SAMPLE_RATE, SAMPLE_RATE], [draft]),
                               ([6 * SAMPLE_RATE], []),
                               ([6 * SAMPLE_RATE, SAMPLE_RATE], [merged])]
    expected = np.repeat([100, 200, 300], [2 * SAMPLE_RATE, 3 * SAMPLE_RATE, SAMPLE_RATE]) / 32768
    np.testing.assert_array_equal(model.waves[4][-1], expected)


def test_subsecond_packets_archive_whole_review_window_and_preserve_review_markers(tmp_path):
    # Quarter-second WAITs also trigger the optional eleventh-WAIT capture.
    # The 20th packet reaches 5s and must backfill even the early short packets.
    mark = SPK_CHANGE
    merged = DIRECT + "第一人。" + mark + "第二人。"
    model = PacketBackend([WAIT] * 20 + [merged, WAIT, WAIT])
    app = create_app(lambda: model, ASRStreamOptions(protocol="speaker", enable_recovery=True),
                     debug_dir=tmp_path, save_wait_audio=True)
    with TestClient(app) as client:
        assert [receive(client, .25) for _ in range(19)] == [""] * 19
        assert receive(client, .25) == "第一人。"
        assert receive(client, 2) == ""
        assert receive(client, 1) == mark + "第二人。"
    assert model.calls[-2] == ([5 * SAMPLE_RATE, 2 * SAMPLE_RATE], [merged])
    assert model.calls[-1] == ([5 * SAMPLE_RATE, 3 * SAMPLE_RATE], [DIRECT + "第一人。"])
    paths = list(tmp_path.rglob("*.wav"))
    assert len(paths) == 22
    rows = [json.loads(line) for line in next(tmp_path.rglob("events.jsonl")).read_text("utf-8").splitlines()]
    review, = [row for row in rows if row.get("原因") == "连续WAIT复核" and row["事件"] == "开始保存音频"]
    assert [p["轮"] for p in review["回补音频"]] == list(range(1, 21))
    assert all(path["音频文件"] for path in review["回补音频"])
