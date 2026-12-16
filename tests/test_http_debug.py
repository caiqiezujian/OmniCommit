"""Cross-check a captured meeting against what the HTTP client and model actually saw."""
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import threading

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnicommit_asr.http_service import create_app
from omnicommit_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from omnicommit_asr.runtime.audio_identity import audio_uuid
from omnicommit_asr.runtime.streaming import GenerationTruncated, ReplayBackend
from omnicommit_asr.service_session import ASRStreamOptions


STEP = 8000
URL = "/v1/meetings/replay-001"


def make_app(root, replies):
    options = ASRStreamOptions(protocol="explicit", chunk_seconds=.5, enable_recovery=False)
    return create_app(lambda: ReplayBackend(replies), options, debug_dir=root, event_log_mode="detailed")


@pytest.mark.parametrize("candidate, status", [
    (DIRECT + "eight", "accepted"), (DIRECT + SPK_CHANGE + "eight", "accepted"), (DIRECT, "rejected"),
])
def test_wait_review_journal_and_next_http_prompt(tmp_path, candidate, status):
    replies = [DIRECT + word for word in ("one", "two", "three")] + [WAIT] * 5 + [candidate, DIRECT + "nine"]
    options = ASRStreamOptions(protocol="speaker", chunk_seconds=1., enable_recovery=True)
    marked = SPK_CHANGE in candidate
    if marked:
        replies.append(candidate + "nine")  # Probe packet 9, then re-decode it with the review audio.
    app = create_app(lambda: ReplayBackend(replies), options, debug_dir=tmp_path, event_log_mode="detailed")
    with TestClient(app) as client:
        for i in range(1, 10):
            response = post_samples(client, np.full(16000, i / 16, dtype=np.float32))
            assert response.status_code == 200
            if i == 8:
                assert response.json() == {"src": "eight" if candidate == DIRECT + "eight" else ""}
        assert response.json() == {"src": SPK_CHANGE + "eightnine" if marked else "nine"}
        assert client.post(URL + "/end").json() == {"src": ""}
    rows = [r for r in read_events(next(tmp_path.rglob("events.jsonl"))) if r["事件"] == "逐轮"]
    assert [r["动作"] for r in rows[3:7]] == ["WAIT"] * 4
    assert [r["轮"] for r in rows if "连续WAIT复核" in r] == [8]
    review = rows[7]["连续WAIT复核"]
    assert (review["连续WAIT触发秒数"], review["复核音频轮次"], review["复核音频_s"]) == (5, [4, 8], [3., 8.])
    assert (review["首次候选"], review["复核候选"], review["状态"]) == (WAIT, candidate, status)
    assert review["最终动作"] == rows[7]["动作"] == ("DIRECT" if status == "accepted" else "WAIT")
    if SPK_CHANGE in candidate:
        assert rows[7]["说话人切换"] == {"连续WAIT复核": SPK_CHANGE + "eight", "本步采纳": SPK_CHANGE + "eight"}
    calls = [r for r in read_archive(tmp_path) if r["event"] == "model_call"]
    assert [r["turn"] for r in calls] == [*range(1, 9), 8, 9] + ([9] if marked else [])
    assert [r["kind"] for r in calls] == ["primary"] * 8 + ["wait_review"] + (
        ["speaker_probe", "speaker_merge"] if marked else ["primary"])
    assert calls[8]["prefix"] == "" and calls[8]["audio_samples"] == [5 * 16000]
    assert [m["content"] for m in calls[8]["messages"] if m["role"] == "assistant"] == []
    previous = [m["content"] for m in calls[9]["messages"] if m["role"] == "assistant"]
    if marked:
        assert calls[9]["audio_samples"] == [5 * 16000, 16000] and previous == [candidate]
        assert calls[10]["audio_samples"] == [6 * 16000]
        assert not any(m["role"] == "assistant" for m in calls[10]["messages"])
    else:
        assert len(calls[9]["audio_samples"]) == (2 if status == "accepted" else 9)
        assert previous == ([candidate] if status == "accepted" else replies[:3] + [WAIT] * 5)


def test_empty_flushes_do_not_interrupt_pending_wait_recovery(tmp_path):
    replies = [DIRECT + "ready"] + [WAIT] * 5 + [DIRECT + "continued"]
    options = ASRStreamOptions(protocol="speaker", chunk_seconds=1., enable_recovery=True, recovery_wait_turns=5)
    api = create_app(lambda: ReplayBackend(replies), options, debug_dir=tmp_path, event_log_mode="detailed")
    with TestClient(api) as client:
        pcm = np.zeros(16000, np.float32)
        assert post_samples(client, pcm).json() == {"src": "ready"}
        for _ in range(4):
            assert post_samples(client, pcm).json() == {"src": ""}
        for _ in range(2):
            assert client.post(URL + "/end").json() == {"src": ""}
        assert post_samples(client, pcm).json() == {"src": "continued"}
        assert client.post(URL + "/end").json() == {"src": ""}
    calls = [row for row in read_archive(tmp_path) if row["event"] == "model_call"]
    assert [r["turn"] for r in calls] == [*range(1, 7), 6]
    assert calls[-1]["kind"] == "wait_review" and calls[-1]["prefix"] == ""
    assert calls[-1]["audio_samples"] == [5 * 16000]


@pytest.mark.parametrize(("retry", "committed"), [("新内容", "新内容"), ("我知道。", "")])
def test_repetition_journal_explains_trigger_replay_and_packet_result(tmp_path, retry, committed):
    raw = ["我知道", "我知道，我知道", "我知道。"]
    replies = [DIRECT + raw[0], WAIT, DIRECT + raw[1], WAIT, DIRECT + raw[2], DIRECT + retry, DIRECT + "然后"]
    with TestClient(make_app(tmp_path, replies)) as client:
        responses = [post_samples(client, np.zeros(STEP, dtype="f4")) for _ in range(6)]
        assert [r.json()["src"] for r in responses] == [raw[0], "", raw[1], "", committed, "然后"]
        second = responses[-1]
    rows = read_events(next(tmp_path.rglob("events.jsonl")))
    triggered, = [r for r in rows if "重复处理" in r]
    evidence = triggered["重复处理"]
    assert triggered["轮"] == 5 and evidence["阈值_正文轮数"] == 3
    assert evidence["命中轮及原文"] == [{"轮": turn, "正文": value} for turn, value in zip([1, 3, 5], raw)]
    assert evidence["拦截的原候选"] == raw[-1]
    assert evidence["已执行局部重推"] is True
    assert evidence["重推输入"] == {"历史WAIT音频轮": [4], "当前音频轮": 5, "预填前缀": DIRECT}
    assert evidence["重推正文"] == retry and evidence["本轮提交正文"] == committed
    assert evidence["下一轮历史起始轮"] == 4
    if not committed:
        assert evidence["原因"] == "重推仍只重复原句" and triggered["动作"] == "WAIT"
    cut, = [r for r in rows if r["事件"] == "窗口裁剪"]
    assert cut["原因"] == "重复正文触发局部窗口" and cut["轮后窗口_s"] == [1.5, 2.5]
    assert rows[-1]["src"] == second.json()["src"]
    trace = read_archive(tmp_path)
    replay = for_request(trace, responses[-2], "model_call")[-1]
    following, = for_request(trace, second, "model_call")
    assert replay["prefix"] == DIRECT and len(replay["audio_samples"]) == 2
    assert [m["content"] for m in replay["messages"] if m["role"] == "assistant"] == [WAIT]
    repaired = DIRECT + committed if committed else WAIT
    assert [m["content"] for m in following["messages"] if m["role"] == "assistant"] == [WAIT, repaired]


@pytest.mark.parametrize("retry, committed", [
    (SPK_CHANGE + "新话", SPK_CHANGE + "新话"),
    (SPK_CHANGE + "我知道", ""),
    ("稍等", "稍等"),
])
def test_readable_speaker_markers_preserve_positions_across_repetition_retry(tmp_path, retry, committed):
    first = SPK_CHANGE + "我知道"
    third = "我" + SPK_CHANGE + "知道"
    replies = [DIRECT + body for body in (first, "我知道", third, retry, "再见")]
    options = ASRStreamOptions(protocol="speaker", chunk_seconds=.5)
    app = create_app(lambda: ReplayBackend(replies), options, debug_dir=tmp_path,
                     event_log_mode="readable", speaker_delay_enabled=False)
    with TestClient(app) as client:
        packets = [post_samples(client, np.zeros(STEP, dtype="f4")) for _ in range(4)]
        assert [p.json()["src"] for p in packets] == [SPK_CHANGE + "我知道", "我知道", committed, "再见"]

    rows = [r for r in read_events(next(tmp_path.rglob("events.jsonl"))) if r["事件"] == "逐轮"]
    assert [r["轮"] for r in rows] == [1, 2, 3, 4]
    assert rows[0]["说话人切换"] == {"首次候选": first, "本步采纳": first}
    assert "说话人切换" not in rows[1] and "说话人切换" not in rows[3]
    expected = {"首次候选": third, "本步采纳": committed}
    if SPK_CHANGE in retry:
        expected["跨轮重复重推"] = retry
    assert rows[2]["说话人切换"] == expected
    assert rows[2]["动作"] == ("DIRECT" if committed else "WAIT")
    assert not list(tmp_path.rglob("trace.jsonl"))


def post_samples(client, samples, **metadata):
    encoded = base64.b64encode(samples.astype("<f4").tobytes()).decode("ascii")
    return client.post(URL + "/chunks", json={"data": encoded, **metadata})


def read_archive(root):
    trace, = root.rglob("trace.jsonl")
    assert set(p.name for p in trace.parent.iterdir()) == {"trace.jsonl", "events.jsonl"}
    return [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]


def read_events(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def for_request(events, response, name):
    request_id = response.headers["X-Request-ID"]
    return [row for row in events if row.get("request_id") == request_id and row["event"] == name]


def check_response(events, response):
    saved, = for_request(events, response, "response")
    assert saved["status_code"] == response.status_code
    assert saved["body"] == response.json()


@pytest.mark.parametrize("candidate, reason", [
    ("Thank you.", "整轮正文匹配 Thank you."), ("好，" + "对，" * 10, "本轮生成尾部连续重复"),
])
def test_filtered_candidate_journal_matches_actual_history_and_packet_src(tmp_path, candidate, reason):
    reply = DIRECT + candidate
    with TestClient(make_app(tmp_path, [DIRECT + "先。", reply, DIRECT + "后。"])) as client:
        packets = [post_samples(client, np.zeros(STEP, dtype="f4")) for _ in range(3)]
        assert [p.json()["src"] for p in packets] == ["先。", "", "后。"]
    rows = read_events(next(tmp_path.rglob("events.jsonl")))
    entry, = [r["本轮输出拦截"] for r in rows if "本轮输出拦截" in r]
    assert entry["修改前"] == reply and entry["修改后"] == WAIT
    assert entry["原因"] == reason and entry["本轮提交正文"] == ""
    assert entry["生成中提前停止"] is False
    if candidate.startswith("好"):
        assert entry["重复片段"] == "对" and entry["连续次数"] == entry["触发阈值"] == 10
    else:
        assert "重复片段" not in entry
    events = read_archive(tmp_path)
    assert [r["raw_text"] for r in events if r["event"] == "model_reply"] == [DIRECT + "先。", reply, DIRECT + "后。"]
    last_call, = for_request(events, packets[-1], "model_call")
    assert [m["content"] for m in last_call["messages"] if m["role"] == "assistant"] == [DIRECT + "先。", WAIT]


@pytest.mark.parametrize(("protocol", "empty"), [
    ("speaker", DIRECT), ("explicit", DIRECT + " \t"), ("speaker", DIRECT + SPK_CHANGE),
    ("explicit", "\n" + DIRECT + "  "), ("speaker", DIRECT + WAIT),
])
def test_empty_direct_returns_wait_and_preserves_the_next_http_prefix(tmp_path, protocol, empty):
    audio_ids = []

    class InspectBackend(ReplayBackend):
        def generate(self, messages, audios):
            audio_ids.append([audio_uuid(pcm) for pcm in audios])
            return super().generate(messages, audios)

    replies = [DIRECT + "甲", WAIT, DIRECT + "乙", empty, DIRECT + "继续"]
    options = ASRStreamOptions(protocol=protocol, chunk_seconds=.5, enable_recovery=False)
    app = create_app(lambda: InspectBackend(replies), options, debug_dir=tmp_path, event_log_mode="detailed")
    chunks = [np.full(STEP, (i + 1) / 8, dtype="<f4") for i in range(5)]
    with TestClient(app) as client:
        for chunk, expected in zip(chunks, ["甲", "", "乙", "", "继续"]):
            response = post_samples(client, chunk)
            assert response.status_code == 200, response.text
            assert response.json() == {"src": expected}
        assert client.post(URL + "/end").status_code == 200

    trace = read_archive(tmp_path)
    calls = [row["messages"] for row in trace if row["event"] == "model_call"]
    assert [m["content"] for m in calls[3] if m["role"] == "assistant"] == replies[:3]
    assert calls[4] == calls[3] + [{"role": "assistant", "content": WAIT}, {"role": "user", "content": "<audio>"}]
    expected_ids = [audio_uuid(pcm) for pcm in chunks]
    assert audio_ids[:5] == [expected_ids[:i] for i in range(1, 6)]
    assert [r["raw_text"] for r in trace if r["event"] == "model_reply"] == replies
    turn, = [r for r in read_events(next(tmp_path.rglob("events.jsonl")))
             if r["事件"] == "逐轮" and r["轮"] == 4]
    assert (turn["动作"], turn["模型正文"], turn["连续WAIT轮数"]) == ("WAIT", "", 1)
    assert turn["模型回复修正"]


def test_empty_speaker_suffix_keeps_committed_speech_in_next_turn(tmp_path):
    valid = DIRECT + "甲说。" + SPK_CHANGE + "乙说。"
    raw = valid + SPK_CHANGE + " "
    replies = [WAIT] * 3 + [raw, DIRECT + "继续。", valid + "继续。", WAIT]
    options = ASRStreamOptions(protocol="speaker", chunk_seconds=.5, enable_recovery=False)
    app = create_app(lambda: ReplayBackend(replies), options, debug_dir=tmp_path, event_log_mode="detailed")
    with TestClient(app) as client:
        for _ in range(3):
            assert post_samples(client, np.zeros(STEP, dtype="f4")).json() == {"src": ""}
        packet = post_samples(client, np.zeros(STEP, dtype="f4"))
        assert packet.json() == {"src": "甲说。"}
        followup = post_samples(client, np.zeros(STEP, dtype="f4"))
        assert followup.json() == {"src": SPK_CHANGE + "乙说。继续。"}
        assert post_samples(client, np.zeros(STEP, dtype="f4")).json() == {"src": ""}
        assert client.post(URL + "/end").json() == {"src": ""}
    trace = read_archive(tmp_path)
    probe, call = for_request(trace, followup, "model_call")
    assert [m["content"] for m in probe["messages"] if m["role"] == "assistant"] == [WAIT] * 3 + [valid]
    assert [m["content"] for m in call["messages"] if m["role"] == "assistant"] == [WAIT] * 3 + [DIRECT + "甲说。"]
    assert call["audio_samples"] == [STEP] * 5
    last = [r for r in trace if r["event"] == "model_call"][-1]
    assert [m["content"] for m in last["messages"] if m["role"] == "assistant"] == [
        WAIT, WAIT, WAIT, DIRECT + "甲说。", DIRECT + SPK_CHANGE + "乙说。继续。"]
    rows = read_events(next(tmp_path.rglob("events.jsonl")))
    assert [r["跳过已发送前文"] for r in rows if "跳过已发送前文" in r] == ["甲说。"]


def test_readable_prefix_distinguishes_omitted_wait_from_wait_and_bounds_history():
    from omnicommit_asr.http_debug import history_log_fields
    from omnicommit_asr.runtime.streaming import AudioTurn

    pcm = np.zeros(1, dtype="f4")
    history = [AudioTurn(i - 1, i, pcm, WAIT, omit_wait_in_prompt=i == 3, number=i) for i in range(1, 8)]
    prefix = history_log_fields(history)
    assert prefix["前置音频条数"] == 7 and prefix["更早未展开条数"] == 2
    assert prefix["前置音频起点_s"] == 0
    assert [x["回复"] for x in prefix["最近前置音频和回复"]] == [None] + [WAIT] * 4


def test_mid_chunk_marker_journal_separates_primary_history_from_http_text(tmp_path):
    marked, shared = DIRECT + SPK_CHANGE + "我", DIRECT + "清楚" + SPK_CHANGE + "明白"
    replies = [marked, DIRECT + "说", marked + "说", shared, WAIT, WAIT]
    options = ASRStreamOptions(protocol="speaker", chunk_seconds=1, enable_recovery=False)
    app = create_app(lambda: ReplayBackend(replies), options, debug_dir=tmp_path)
    with TestClient(app) as client:
        for expected in ["", SPK_CHANGE + "我说", "清楚", "", SPK_CHANGE + "明白"]:
            assert post_samples(client, np.zeros(16000, dtype="f4")).json()["src"] == expected
    rows = read_events(next(tmp_path.rglob("events.jsonl")))
    third = [r for r in rows if r.get("包") == 3]
    assert all(r["事件"] != "说话人合并复核" for r in third)
    decision, = [r for r in third if r["事件"] == "换人回包"]
    assert decision["本包结束后暂存"] == SPK_CHANGE + "明白"
    assert decision["本次返回正文"] == third[-1]["src"] == "清楚"
    fourth, = [r for r in rows if r.get("包") == 4 and r["事件"] == "逐轮"]
    call, = fourth["实际模型调用"]
    assert call["方式"] == "换人预判" and call["本次待识别音频_s"] == [3, 4]
    assert call["最近前置音频和回复"] == [
        {"轮": 2, "音频_s": [0, 2], "回复": marked + "说"},
        {"轮": 3, "音频_s": [2, 3], "回复": shared}]
    assert fourth["本步写入模型历史"] == {"音频_s": [3, 4], "回复": WAIT}
    delayed, = [r for r in rows if r.get("包") == 4 and r["事件"] == "换人回包"]
    assert delayed["本包结束后暂存"] == SPK_CHANGE + "明白"
    assert "释放的暂存正文" not in delayed
    fifth, = [r for r in rows if r.get("包") == 5 and r["事件"] == "逐轮"]
    call, = fifth["实际模型调用"]
    assert call["方式"] == "换人增量解码" and call["本次待识别音频_s"] == [3, 5]
    assert call["最近前置音频和回复"][-1] == {"轮": 3, "音频_s": [2, 3], "回复": DIRECT + "清楚"}
    released, = [r for r in rows if r.get("包") == 5 and r["事件"] == "换人回包"]
    assert released["恢复的历史回复"] == shared


def test_readable_window_events_report_committed_intervals_and_retry_cut(tmp_path):
    class LengthLimited(ReplayBackend):
        def generate(self, messages, audios):
            reply = super().generate(messages, audios)
            if reply["text"] is None:
                raise GenerationTruncated("vLLM", 8, 40, 8, 4096)
            return reply

    # The fourth turn reaches the limit and then retries with an even shorter window.
    # The accepted marked reply stays in history, so the fifth turn can
    # shorten its prefix on a capped decode with speaker merging disabled.
    replies = [DIRECT + "A", DIRECT + "B", WAIT, None, DIRECT + SPK_CHANGE + "C", None] + [WAIT] * 6
    options = ASRStreamOptions(protocol="speaker", chunk_seconds=1, window_seconds=3, discard_seconds=1)
    api = create_app(lambda: LengthLimited(replies), options, debug_dir=tmp_path, speaker_delay_enabled=False)
    with TestClient(api) as client:
        for _ in range(9):
            assert post_samples(client, np.zeros(16000, dtype="f4")).status_code == 200
        assert client.post(URL + "/end").status_code == 200
    rows = read_events(next(tmp_path.rglob("events.jsonl")))
    retry, = [r for r in rows if r["事件"] == "逐轮" and r["轮"] == 4]
    assert retry["说话人切换"] == {"缩短历史重推": SPK_CHANGE + "C", "本步采纳": SPK_CHANGE + "C"}
    changes = []
    for i, row in enumerate(rows):
        if row["事件"] == "窗口裁剪":
            changes.append(row)
            assert rows[i + 1]["轮"] == row["轮"] and rows[i + 1]["事件"] == "逐轮"

    assert [(r["轮"], r["原因"], r["移出旧历史_s"], r["保留旧历史_s"],
             r["本轮音频_s"], r["轮后窗口_s"]) for r in changes] == [
        (4, "解码重试后缩短历史", [0, 2], [2, 3], [3, 4], [2, 4]),
        (5, "解码重试后缩短历史", [2, 3], [3, 4], [4, 5], [3, 5]),
        (7, "窗口达到上限", [3, 4], [4, 6], [6, 7], [4, 7]),
        (8, "窗口达到上限", [4, 5], [5, 7], [7, 8], [5, 8]),
        (9, "窗口达到上限", [5, 6], [6, 8], [8, 9], [6, 9]),
    ]
    assert changes[0]["首次推理窗口起点_s"] == 1 and changes[1]["首次推理窗口起点_s"] == 2


def test_text_archive_preserves_packet_boundaries_turns_and_http_results(tmp_path):
    # Each HTTP body contributes exactly one model input.
    first = np.resize(np.array([1e-9, -.12345678], dtype="f4"), 128)
    second = np.resize(np.array([.99999, -.00000034, .25], dtype="f4"), 2 * STEP)
    replies = [WAIT, DIRECT + "谢谢。", DIRECT + "继续"]
    third = np.zeros(STEP, dtype="f4")
    with TestClient(make_app(tmp_path, replies)) as client:
        buffered = post_samples(client, first)
        spoken = post_samples(client, second)
        ended = client.post(URL + "/end")
        resumed = post_samples(client, third)

    requests = (buffered, spoken, ended, resumed)
    assert all(r.status_code == 200 for r in requests)
    assert [r.json()["src"] for r in requests] == ["", "谢谢。", "", "继续"]
    events = read_archive(tmp_path)
    start = 0
    for response, samples in [(buffered, first), (spoken, second), (resumed, third)]:
        packet, = for_request(events, response, "packet_audio")
        assert (packet["start_sample"], packet["end_sample"]) == (start, start + len(samples))
        assert "audio_file" not in packet
        body, = for_request(events, response, "request_body")
        assert "body_file" not in body
        assert base64.b64encode(samples.astype("<f4").tobytes()).decode("ascii") not in json.dumps(events)
        start += len(samples)
    assert not for_request(events, ended, "packet_audio")
    assert len(for_request(events, buffered, "model_call")) == 1
    for response in requests:
        check_response(events, response)
    turns = [row["turn_result"] for row in events if row["event"] == "turn_finished"]
    assert [turn["text"] for turn in turns] == replies
    assert [turn["event"] for turn in turns] == ["audio"] * 3
    assert turns[-1]["end_seconds"] == pytest.approx(start / 16000)
    starts = [row for row in events if row["event"] == "turn_started"]
    assert [(row["start_sample"], row["end_sample"]) for row in starts] == [
        (0, len(first)), (len(first), start - STEP), (start - STEP, start)]
    calls = [row for row in events if row["event"] == "model_call"]
    assert len(calls) == 3
    assert [call["audio_samples"] for call in calls] == [
        [STEP], [STEP, len(second)], [STEP, len(second), len(third)]]
    assert calls[-1]["messages"][-1] == {"role": "user", "content": "<audio>"}
    assert [m["content"] for m in calls[-1]["messages"] if m["role"] == "assistant"] == replies[:-1]
    raw = [row for row in events if row["event"] == "model_reply"]
    assert [row["raw_text"] for row in raw] == replies
    assert [row["call_id"] for row in raw] == [row["call_id"] for row in calls]
    assert len({row["call_id"] for row in calls}) == 3
    # Reuse the caller's original inputs with the archived model replies.
    with TestClient(make_app(None, [row["raw_text"] for row in raw])) as replay:
        recovered = [post_samples(replay, data).json() for data in (first, second)]
        recovered.append(replay.post(URL + "/end").json())
        recovered.append(post_samples(replay, third).json())
    assert recovered == [r.json() for r in requests]


def test_malformed_model_reply_keeps_partial_commit_and_journals_gap(tmp_path):
    replies = [DIRECT + "已经提交", "missing action token", WAIT]
    with TestClient(make_app(tmp_path, replies)) as client:
        assert post_samples(client, np.zeros(STEP, dtype="f4")).json() == {"src": "已经提交"}
        packet = post_samples(client, np.zeros(STEP, dtype="f4"))
        assert client.post(URL + "/end").status_code == 200
    assert packet.status_code == 200 and packet.json() == {"src": ""}
    assert packet.headers["X-ASR-Gap-Count"] == "1"
    events = read_archive(tmp_path)
    missing, = for_request(events, packet, "turn_finished")
    assert missing["turn"] == 2 and missing["turn_result"]["truncation"]["status"] == "gap"
    assert [row["raw_text"] for row in for_request(events, packet, "model_reply")] == replies[1:2]
    check_response(events, packet)
    readable = read_events(next(tmp_path.rglob("events.jsonl")))
    turn, = [r for r in readable if r["事件"] == "逐轮" and r["轮"] == 2]
    assert turn["动作"] == "解码缺口" and "ValueError" in turn["缺口原因"]
    returned, = [r for r in readable if r["事件"] == "返回" and r.get("包") == 2]
    assert returned["解码缺口轮"] == [2] and returned["src"] == ""


def test_invalid_json_logs_size_without_body_or_hash(tmp_path):
    raw = b' {\r\n "data": "private-malformed-payload"   '
    with TestClient(make_app(tmp_path, [])) as client:
        invalid = client.post(URL + "/chunks", content=raw, headers={"Content-Type": "application/json"})
    assert invalid.status_code == 400
    events = read_archive(tmp_path)
    body, = for_request(events, invalid, "request_body")
    assert body["body_bytes"] == len(raw)
    assert "body_sha256" not in body
    assert "body_file" not in body
    assert "private-malformed-payload" not in json.dumps(events)
    assert not for_request(events, invalid, "packet_audio")
    assert not for_request(events, invalid, "model_call")
    check_response(events, invalid)
    rejection, = read_events(next(tmp_path.rglob("events.jsonl")))
    assert (rejection["事件"], rejection["HTTP"], rejection["原因"]) == ("拒绝", 400, "音频包无效")


def test_busy_payload_is_rejected_before_ingestion(tmp_path):
    entered, release = threading.Event(), threading.Event()

    class GatedBackend(ReplayBackend):
        def generate(self, messages, audios):
            entered.set()
            assert release.wait(5)
            return super().generate(messages, audios)

    options = ASRStreamOptions(protocol="explicit", chunk_seconds=.5, enable_recovery=False)
    app = create_app(lambda: GatedBackend([WAIT]), options, debug_dir=tmp_path, event_log_mode="detailed")
    block = np.full(STEP, .05, dtype="f4")
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(post_samples, client, block)
        try:
            assert entered.wait(3)
            busy = post_samples(client, block)
            assert busy.status_code == 409
        finally:
            release.set()
        accepted = pending.result(timeout=3)
    events = read_archive(tmp_path)
    conflict, = for_request(events, busy, "request_rejected")
    assert conflict["reason"] == "in_flight"
    assert conflict["blocking_request_id"] == accepted.headers["X-Request-ID"]
    assert not for_request(events, busy, "request_body")
    assert not for_request(events, busy, "packet_audio")
    assert not for_request(events, busy, "model_call")
    check_response(events, busy)


@pytest.mark.parametrize("detailed", [False, True])
def test_live_packet_journal_tracks_turns_conflict_and_exact_returned_src(tmp_path, detailed, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    class GatedBackend(ReplayBackend):
        def generate(self, messages, audios):
            if not entered.is_set():
                entered.set()
                assert release.wait(5)
            return super().generate(messages, audios)

    settings = {"event_log_mode": "detailed"} if detailed else {}
    if not detailed:
        # Full model prompts remain exclusive to detailed mode.
        from omnicommit_asr import http_service
        monkeypatch.setattr(http_service.DebugBackend, "_record",
                            lambda *a, **kw: pytest.fail("a verbose model trace was requested"))
    options = ASRStreamOptions(protocol="explicit", chunk_seconds=1, enable_recovery=False)
    api = create_app(lambda: GatedBackend([DIRECT + "我觉得可以。"]), options,
                     debug_dir=tmp_path, **settings)
    pcm = np.zeros(3 * 16000, dtype="f4")
    with TestClient(api) as client, ThreadPoolExecutor(max_workers=1) as pool:
        assert client.get("/health").json()["event_log_mode"] == ("detailed" if detailed else "readable")
        pending = pool.submit(post_samples, client, pcm, tail_silence=.03)
        try:
            assert entered.wait(3)
            path, = (tmp_path / "replay-001").glob("*/events.jsonl")
            rows = read_events(path)
            assert [r["事件"] for r in rows] == ["收包"]
            assert rows[0]["录音区间_s"] == [0, 3]
            assert {"上报静音_ms", "读取请求体_ms", "音频解析_ms"}.isdisjoint(rows[0])
            busy = post_samples(client, pcm)
            assert busy.status_code == 409
            rejected = read_events(path)[-1]
            assert (rejected["事件"], rejected["HTTP"], rejected["包"]) == ("拒绝", 409, 2)
            assert (rejected["占用包"], rejected["占用轮"]) == (1, 1)
            assert rejected["占用包已耗时_ms"] >= 0
            assert "占用请求号" not in rejected and "占用轮已耗时_ms" not in rejected
        finally:
            release.set()
        reply = pending.result(timeout=3)
        assert reply.json() == {"src": "我觉得可以。"}
        assert client.post(URL + "/end").json() == {"src": ""}
        assert client.post(URL + "/end").status_code == 200

    rows = read_events(path)
    assert list(tmp_path.rglob("events.jsonl")) == [path]
    assert {p.name for p in path.parent.iterdir()} == ({"events.jsonl", "trace.jsonl"} if detailed else {"events.jsonl"})
    assert all(datetime.fromisoformat(r["时间"]).utcoffset() == timedelta(hours=8) for r in rows)
    assert path.parent.name.endswith("_" + reply.headers["X-Request-ID"][:12])
    turns = [r for r in rows if r["事件"] == "逐轮"]
    assert [(r["包"], r["轮"], r["动作"]) for r in turns] == [(1, 1, "DIRECT")]
    assert turns[0]["模型正文"] == "我觉得可以。"
    assert turns[0]["新增音频_s"] == [0, 3]
    response, = [r for r in rows if r["事件"] == "返回" and r.get("包") == 1]
    assert response["src"] == reply.json()["src"] and response["请求号"] == reply.headers["X-Request-ID"]
    assert response["整包耗时_ms"] >= 0 and "等待处理线程_ms" not in response
    if detailed:
        detailed_rows = read_events(path.with_name("trace.jsonl"))
        packet, = [r for r in detailed_rows if r["event"] == "packet_audio"]
        assert packet["silence_ms"] == 30 and packet["upload_ms"] >= 0 and packet["decode_ms"] >= 0
        finished, = [r for r in detailed_rows if r["event"] == "request_finished" and r["operation"] == "chunks"]
        assert 0 <= finished["worker_wait_ms"] <= finished["duration_ms"]
    assert [r["事件"] for r in rows[-4:]] == ["收尾请求", "返回", "收尾请求", "返回"]
    assert rows[-2]["原始类型"] == "未传" and rows[-2]["判定"] == "暂停"
    assert rows[-1]["说明"] == "已暂停，无待发正文"
    assert rows[-1]["HTTP"] == 200 and rows[-1]["src"] == ""


def test_readable_journal_separates_reused_id_and_flushes_buffer(tmp_path):
    options = ASRStreamOptions(protocol="explicit", chunk_seconds=1, enable_recovery=False)
    api = create_app(ReplayBackend, options, debug_dir=tmp_path, max_meetings=1)
    pcm = bytes(16000)  # half a second of PCM16
    with TestClient(api) as client:
        for name in ("again", "other1", "other2", "again"):
            url = f"/v1/meetings/{name}"
            assert client.post(url + "/chunks", content=pcm, headers={"Content-Type": "audio/pcm"}).json() == {"src": ""}
            assert client.post(url + "/end").json() == {"src": ""}
    runs = list((tmp_path / "again").glob("*/events.jsonl"))
    assert len(runs) == 2
    for file in runs:
        rows = read_events(file)
        packet, turn, returned, end, reply = rows[:5]
        assert not any(row["事件"] == "收尾轮" for row in rows)
        assert packet["包"] == 1 and "上报静音_ms" not in packet and packet["录音区间_s"] == [0, .5]
        assert returned["src"] == "" and turn["动作"] == "WAIT"
        assert end["事件"] == "收尾请求" and turn["新增音频_s"] == [0, .5]
        assert reply["操作"] == "收尾" and reply["src"] == ""
