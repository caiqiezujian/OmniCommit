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
from fourth_asr.http_service import create_app
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.runtime.audio_identity import audio_uuid
from fourth_asr.runtime.streaming import GenerationTruncated, ReplayBackend
from fourth_asr.service_session import FourthStreamOptions


STEP = 8000
URL = "/v1/meetings/replay-001"


def make_app(root, replies):
    options = FourthStreamOptions(protocol="explicit", chunk_seconds=.5, enable_recovery=False)
    return create_app(lambda: ReplayBackend(replies), options, debug_dir=root, event_log_mode="detailed")


@pytest.mark.parametrize("candidate, status", [
    (DIRECT + "eight", "accepted"), (DIRECT + SPK_CHANGE + "eight", "accepted"), (DIRECT, "rejected"),
])
def test_wait_review_journal_and_next_http_prompt(tmp_path, candidate, status):
    replies = [DIRECT + word for word in ("one", "two", "three")] + [WAIT] * 5 + [candidate, DIRECT + "nine"]
    options = FourthStreamOptions(protocol="speaker", chunk_seconds=1., enable_recovery=True)
    marked = SPK_CHANGE in candidate
    if marked:
        replies.append(DIRECT + SPK_CHANGE + "merged words")
    app = create_app(lambda: ReplayBackend(replies), options, debug_dir=tmp_path, event_log_mode="detailed")
    with TestClient(app) as client:
        for i in range(1, 10):
            response = post_samples(client, np.full(16000, i / 16, dtype=np.float32))
            assert response.status_code == 200
            if i == 8:
                assert response.json() == {"src": "eight" if candidate == DIRECT + "eight" else ""}
        assert response.json() == {"src": "" if marked else "nine"}
        assert client.post(URL + "/end").json() == {"src": SPK_CHANGE + "merged words" if marked else ""}
    rows = [r for r in read_events(next(tmp_path.rglob("events.jsonl"))) if r["事件"] == "逐轮"]
    assert [r["动作"] for r in rows[3:7]] == ["WAIT"] * 4
    assert [r["轮"] for r in rows if "连续WAIT复核" in r] == [8]
    review = rows[7]["连续WAIT复核"]
    assert (review["触发阈值_WAIT轮"], review["复核音频轮次"], review["复核音频_s"]) == (5, [4, 8], [3., 8.])
    assert (review["首次候选"], review["复核候选"], review["状态"]) == (WAIT, candidate, status)
    assert review["最终动作"] == rows[7]["动作"] == ("DIRECT" if status == "accepted" else "WAIT")
    if SPK_CHANGE in candidate:
        assert rows[7]["说话人切换"] == {"连续WAIT复核": SPK_CHANGE + "eight", "本步采纳": SPK_CHANGE + "eight"}
    calls = [r for r in read_archive(tmp_path) if r["event"] == "model_call"]
    assert [r["turn"] for r in calls] == [*range(1, 9), 8, 9]
    assert [r["kind"] for r in calls] == ["primary"] * 8 + ["wait_review", "primary"]
    assert calls[8]["prefix"] == "" and len(calls[8]["audio_samples"]) == 5
    assert [m["content"] for m in calls[8]["messages"] if m["role"] == "assistant"] == [WAIT] * 4
    assert len(calls[9]["audio_samples"]) == 9
    previous = [m["content"] for m in calls[9]["messages"] if m["role"] == "assistant"]
    assert previous == replies[:3] + [WAIT] * 4 + [candidate if status == "accepted" else WAIT]


def test_empty_flushes_do_not_interrupt_pending_wait_recovery(tmp_path):
    replies = [DIRECT + "ready"] + [WAIT] * 5 + [DIRECT + "continued"]
    options = FourthStreamOptions(protocol="speaker", chunk_seconds=1., enable_recovery=True, recovery_wait_turns=5)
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
    assert len(calls[-1]["audio_samples"]) == 5


@pytest.mark.parametrize(("retry", "committed"), [("新内容", "新内容"), ("我知道。", "")])
def test_repetition_journal_explains_trigger_replay_and_packet_result(tmp_path, retry, committed):
    raw = ["我知道", "我知道，我知道", "我知道。"]
    replies = [DIRECT + raw[0], WAIT, DIRECT + raw[1], WAIT, DIRECT + raw[2], DIRECT + retry, DIRECT + "然后"]
    with TestClient(make_app(tmp_path, replies)) as client:
        first = post_samples(client, np.zeros(4 * STEP, dtype="f4"))
        assert first.json() == {"src": raw[0] + raw[1]}
        second = post_samples(client, np.zeros(2 * STEP, dtype="f4"))
        assert second.json() == {"src": committed + "然后"}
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
    calls = for_request(trace, second, "model_call")
    replay, following = calls[-2:]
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
    options = FourthStreamOptions(protocol="speaker", chunk_seconds=.5)
    app = create_app(lambda: ReplayBackend(replies), options, debug_dir=tmp_path,
                     event_log_mode="readable", speaker_delay_enabled=False)
    with TestClient(app) as client:
        packet = post_samples(client, np.zeros(4 * STEP, dtype="f4"))
        assert packet.status_code == 200
        assert packet.json() == {"src": SPK_CHANGE + "我知道我知道" + committed + "再见"}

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
        packet = post_samples(client, np.zeros(3 * STEP, dtype="f4"))
        assert packet.json() == {"src": "先。后。"}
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
    assert [r["raw_text"] for r in for_request(events, packet, "model_reply")] == [DIRECT + "先。", reply, DIRECT + "后。"]
    last_call = for_request(events, packet, "model_call")[-1]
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
    options = FourthStreamOptions(protocol=protocol, chunk_seconds=.5, enable_recovery=False)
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
    replies = [WAIT] * 3 + [raw, DIRECT + "继续。", WAIT, valid + "继续。"]
    options = FourthStreamOptions(protocol="speaker", chunk_seconds=.5, enable_recovery=False)
    app = create_app(lambda: ReplayBackend(replies), options, debug_dir=tmp_path, event_log_mode="detailed")
    with TestClient(app) as client:
        packet = post_samples(client, np.zeros(4 * STEP, dtype="f4"))
        assert packet.status_code == 200 and packet.json() == {"src": "甲说。"}
        followup = post_samples(client, np.zeros(STEP, dtype="f4"))
        assert followup.status_code == 200 and followup.json() == {"src": ""}
        assert post_samples(client, np.zeros(STEP, dtype="f4")).json() == {"src": SPK_CHANGE + "乙说。继续。"}
        assert client.post(URL + "/end").json() == {"src": ""}
    trace = read_archive(tmp_path)
    call, = for_request(trace, followup, "model_call")
    assert [m["content"] for m in call["messages"] if m["role"] == "assistant"] == [WAIT] * 3 + [valid]


def test_empty_direct_in_multi_turn_packet_keeps_commits_and_allows_end(tmp_path):
    replies = [DIRECT + "先", DIRECT, DIRECT + "后", DIRECT]
    with TestClient(make_app(tmp_path, replies)) as client:
        packet = post_samples(client, np.zeros(3 * STEP, dtype="f4"))
        assert packet.status_code == 200
        assert packet.json() == {"src": "先后"}
        ended = client.post(URL + "/end")
        assert ended.status_code == 200
        assert ended.json() == {"src": ""}
    turns = [row["turn_result"] for row in read_archive(tmp_path) if row["event"] == "turn_finished"]
    assert [turn["text"] for turn in turns] == [replies[0], WAIT, replies[2]]


def test_readable_log_shows_exact_one_chunk_probe_merged_audio_and_next_prefix(tmp_path):
    replies = [DIRECT + "前文", DIRECT + SPK_CHANGE + "我这边", WAIT,
               DIRECT + "继续", DIRECT + "重新确认", WAIT]
    options = FourthStreamOptions(protocol="speaker", chunk_seconds=1, enable_recovery=False)
    app = create_app(lambda: ReplayBackend(replies), options, debug_dir=tmp_path)
    with TestClient(app) as client:
        for expected in ["前文", "", "", "重新确认", ""]:
            assert post_samples(client, np.zeros(16000, dtype="f4")).json()["src"] == expected
    rows = read_events(next(tmp_path.rglob("events.jsonl")))
    turns = [r for r in rows if r["事件"] == "逐轮"]
    assert [[c["模型原始输出"] for c in r["实际模型调用"]] for r in turns] == [[v] for v in replies[:4] + replies[5:]]
    probe, = turns[3]["实际模型调用"]
    assert probe["本次待识别音频_s"] == [3, 4]
    assert probe["最近前置音频和回复"] == [
        {"轮": i, "音频_s": [i - 1, i], "回复": replies[i - 1]} for i in (1, 2, 3)]
    assert turns[3]["本步写入模型历史"] == {"音频_s": [3, 4], "回复": DIRECT + "继续"}
    merge, = [r for r in rows if r["事件"] == "说话人合并复核"]
    assert merge["复核音频_s"] == [1, 4] and merge["后续历史采用的回复"] == DIRECT + "重新确认"
    assert merge["最近前置音频和回复"] == probe["最近前置音频和回复"][:1]
    following, = turns[4]["实际模型调用"]
    assert following["最近前置音频和回复"] == [
        {"轮": 1, "音频_s": [0, 1], "回复": DIRECT + "前文"},
        {"轮": 4, "音频_s": [1, 4], "回复": DIRECT + "重新确认"}]


def test_readable_prefix_distinguishes_omitted_wait_from_wait_and_bounds_history():
    from fourth_asr.http_debug import history_log_fields
    from fourth_asr.runtime.streaming import AudioTurn

    pcm = np.zeros(1, dtype="f4")
    history = [AudioTurn(i - 1, i, pcm, WAIT, omit_wait_in_prompt=i == 3, number=i) for i in range(1, 8)]
    prefix = history_log_fields(history)
    assert prefix["前置音频条数"] == 7 and prefix["更早未展开条数"] == 2
    assert prefix["前置音频起点_s"] == 0
    assert [x["回复"] for x in prefix["最近前置音频和回复"]] == [None] + [WAIT] * 4


def test_mid_chunk_marker_journal_separates_primary_history_from_http_text(tmp_path):
    marked, shared = DIRECT + SPK_CHANGE + "我", DIRECT + "清楚" + SPK_CHANGE + "明白"
    replies = [marked, DIRECT + "说", shared, WAIT]
    options = FourthStreamOptions(protocol="speaker", chunk_seconds=1, enable_recovery=False)
    app = create_app(lambda: ReplayBackend(replies), options, debug_dir=tmp_path)
    with TestClient(app) as client:
        for expected in ["", "", SPK_CHANGE + "我说清楚", ""]:
            assert post_samples(client, np.zeros(16000, dtype="f4")).json()["src"] == expected
    rows = read_events(next(tmp_path.rglob("events.jsonl")))
    third = [r for r in rows if r.get("包") == 3]
    assert all(r["事件"] != "说话人合并复核" for r in third)
    decision, = [r for r in third if r["事件"] == "换人提前交付"]
    assert decision["本轮划给前一人的正文"] == "清楚" and decision["新人首段"] == "明白"
    assert decision["上一段就绪正文"] == third[-1]["src"] == SPK_CHANGE + "我说清楚"
    fourth, = [r for r in rows if r.get("包") == 4 and r["事件"] == "逐轮"]
    call, = fourth["实际模型调用"]
    assert call["最近前置音频和回复"][-1] == {"轮": 3, "音频_s": [2, 3], "回复": shared}


def test_readable_window_events_report_committed_intervals_and_retry_cut(tmp_path):
    class LengthLimited(ReplayBackend):
        def generate(self, messages, audios):
            reply = super().generate(messages, audios)
            if reply["text"] is None:
                raise GenerationTruncated("vLLM", 8, 40, 8, 4096)
            return reply

    # The fourth turn reaches the limit and then retries with an even shorter window.
    # The accepted marked reply stays in history, so the fifth turn can
    # shorten its prefix on a capped decode even while HTTP is holding text.
    replies = [DIRECT + "A", DIRECT + "B", WAIT, None, DIRECT + SPK_CHANGE + "C", None] + [WAIT] * 6
    options = FourthStreamOptions(protocol="speaker", chunk_seconds=1, window_seconds=3, discard_seconds=1)
    api = create_app(lambda: LengthLimited(replies), options, debug_dir=tmp_path)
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
        (7, "窗口达到上限", [2, 6], None, [6, 7], [6, 7]),
    ]
    assert changes[0]["首次推理窗口起点_s"] == 1 and changes[1]["首次推理窗口起点_s"] == 2


def test_text_archive_preserves_packet_boundaries_turns_and_http_results(tmp_path):
    # One model turn spans both packets.
    first = np.resize(np.array([1e-9, -.12345678], dtype="f4"), 128)
    second = np.resize(np.array([.99999, -.00000034, .25], dtype="f4"), 2 * STEP)
    replies = [WAIT, DIRECT + "谢谢。", DIRECT + " Bye.", DIRECT + "继续"]
    third = np.zeros(STEP, dtype="f4")
    with TestClient(make_app(tmp_path, replies)) as client:
        buffered = post_samples(client, first)
        spoken = post_samples(client, second)
        ended = client.post(URL + "/end")
        resumed = post_samples(client, third)

    requests = (buffered, spoken, ended, resumed)
    assert all(r.status_code == 200 for r in requests)
    assert [r.json()["src"] for r in requests] == ["", "谢谢。", " Bye.", "继续"]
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
    assert not for_request(events, buffered, "model_call")
    for response in requests:
        check_response(events, response)
    turns = [row["turn_result"] for row in events if row["event"] == "turn_finished"]
    assert [turn["text"] for turn in turns] == replies
    assert [turn["event"] for turn in turns] == ["audio"] * 4
    assert turns[-1]["end_seconds"] == pytest.approx(start / 16000)
    starts = [row for row in events if row["event"] == "turn_started"]
    assert [(row["start_sample"], row["end_sample"]) for row in starts] == [
        (0, STEP), (STEP, 2 * STEP), (2 * STEP, start - STEP), (start - STEP, start)]
    calls = [row for row in events if row["event"] == "model_call"]
    assert len(calls) == 4
    assert [call["audio_samples"] for call in calls] == [
        [STEP], [STEP, STEP], [STEP, STEP, STEP], [STEP, STEP, STEP, STEP]]
    assert calls[-1]["messages"][-1] == {"role": "user", "content": "<audio>"}
    assert [m["content"] for m in calls[-1]["messages"] if m["role"] == "assistant"] == replies[:-1]
    raw = [row for row in events if row["event"] == "model_reply"]
    assert [row["raw_text"] for row in raw] == replies
    assert [row["call_id"] for row in raw] == [row["call_id"] for row in calls]
    assert len({row["call_id"] for row in calls}) == 4
    # Reuse the caller's original inputs with the archived model replies.
    with TestClient(make_app(None, [row["raw_text"] for row in raw])) as replay:
        recovered = [post_samples(replay, data).json() for data in (first, second)]
        recovered.append(replay.post(URL + "/end").json())
        recovered.append(post_samples(replay, third).json())
    assert recovered == [r.json() for r in requests]


def test_malformed_model_reply_keeps_partial_commit_and_journals_gap(tmp_path):
    replies = [DIRECT + "已经提交", "missing action token", WAIT]
    with TestClient(make_app(tmp_path, replies)) as client:
        packet = post_samples(client, np.zeros(2 * STEP, dtype="f4"))
        assert client.post(URL + "/end").status_code == 200
    assert packet.status_code == 200 and packet.json() == {"src": "已经提交"}
    assert packet.headers["X-ASR-Gap-Count"] == "1"
    events = read_archive(tmp_path)
    _, missing = for_request(events, packet, "turn_finished")
    assert missing["turn"] == 2 and missing["turn_result"]["truncation"]["status"] == "gap"
    assert [row["raw_text"] for row in for_request(events, packet, "model_reply")] == replies[:2]
    check_response(events, packet)
    readable = read_events(next(tmp_path.rglob("events.jsonl")))
    turn, = [r for r in readable if r["事件"] == "逐轮" and r["轮"] == 2]
    assert turn["动作"] == "解码缺口" and "ValueError" in turn["缺口原因"]
    returned, = [r for r in readable if r["事件"] == "返回" and r.get("包") == 1]
    assert returned["解码缺口轮"] == [2] and returned["src"] == "已经提交"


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

    options = FourthStreamOptions(protocol="explicit", chunk_seconds=.5, enable_recovery=False)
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
            if len(audios) == 3 and not entered.is_set():
                entered.set()
                assert release.wait(5)
            return super().generate(messages, audios)

    settings = {"event_log_mode": "detailed"} if detailed else {}
    if not detailed:
        # Full model prompts remain exclusive to detailed mode.
        from fourth_asr import http_service
        monkeypatch.setattr(http_service.DebugBackend, "_record",
                            lambda *a, **kw: pytest.fail("a verbose model trace was requested"))
    options = FourthStreamOptions(protocol="explicit", chunk_seconds=1, enable_recovery=False)
    api = create_app(lambda: GatedBackend([DIRECT + "我觉得", DIRECT + "可以。", WAIT, WAIT]), options,
                     debug_dir=tmp_path, **settings)
    pcm = np.zeros(3 * 16000, dtype="f4")
    with TestClient(api) as client, ThreadPoolExecutor(max_workers=1) as pool:
        assert client.get("/health").json()["event_log_mode"] == ("detailed" if detailed else "readable")
        pending = pool.submit(post_samples, client, pcm, tail_silence=.03)
        try:
            assert entered.wait(3)
            path, = (tmp_path / "replay-001").glob("*/events.jsonl")
            rows = read_events(path)
            assert [r["事件"] for r in rows] == ["收包", "逐轮", "逐轮"]
            assert rows[0]["录音区间_s"] == [0, 3]
            assert {"上报静音_ms", "读取请求体_ms", "音频解析_ms"}.isdisjoint(rows[0])
            assert {"音量RMS_dBFS", "全零音频"}.isdisjoint(rows[2]) and rows[2]["本轮耗时_ms"] >= 0
            assert rows[2]["模型正文"] == "可以。" and rows[2]["新增音频_s"] == [1, 2]
            busy = post_samples(client, pcm)
            assert busy.status_code == 409
            rejected = read_events(path)[-1]
            assert (rejected["事件"], rejected["HTTP"], rejected["包"]) == ("拒绝", 409, 2)
            assert (rejected["占用包"], rejected["占用轮"]) == (1, 3)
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
    assert [(r["包"], r["轮"], r["动作"]) for r in turns] == [(1, 1, "DIRECT"), (1, 2, "DIRECT"), (1, 3, "WAIT")]
    assert "模型正文" not in turns[-1]
    response, = [r for r in rows if r["事件"] == "返回" and r.get("包") == 1]
    assert response["src"] == reply.json()["src"] and response["请求号"] == reply.headers["X-Request-ID"]
    assert response["整包耗时_ms"] >= 0 and "等待处理线程_ms" not in response
    if detailed:
        detailed_rows = read_events(path.with_name("trace.jsonl"))
        packet, = [r for r in detailed_rows if r["event"] == "packet_audio"]
        assert packet["silence_ms"] == 30 and packet["upload_ms"] >= 0 and packet["decode_ms"] >= 0
        finished, = [r for r in detailed_rows if r["event"] == "request_finished" and r["operation"] == "chunks"]
        assert 0 <= finished["worker_wait_ms"] <= finished["duration_ms"]
    assert [r["事件"] for r in rows[-3:]] == ["收尾请求", "返回", "返回"]
    assert rows[-1]["HTTP"] == 200 and rows[-1]["src"] == ""


def test_readable_journal_separates_reused_id_and_flushes_buffer(tmp_path):
    options = FourthStreamOptions(protocol="explicit", chunk_seconds=1, enable_recovery=False)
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
        packet, buffered, end, flushed, reply = rows[:5]
        assert not any(row["事件"] == "收尾轮" for row in rows)
        assert packet["包"] == 1 and "上报静音_ms" not in packet and packet["录音区间_s"] == [0, .5]
        assert buffered["暂存音频_s"] == .5 and buffered["src"] == ""
        assert end["事件"] == "收尾请求" and flushed["新增音频_s"] == [0, .5]
        assert reply["操作"] == "收尾" and reply["src"] == ""
