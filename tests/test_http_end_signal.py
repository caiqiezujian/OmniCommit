"""Transport contract for the gateway's explicit end-of-meeting signal."""
import asyncio
import json
from pathlib import Path
import sys
import threading

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnicommit_asr.http_logging import open_request_log
from omnicommit_asr.http_service import Meeting, create_app
from omnicommit_asr.runtime.streaming import ReplayBackend
from omnicommit_asr.service_session import ASRStreamOptions


MEETING = "/v1/meetings/gateway-meeting"
PCM = {"Content-Type": "audio/pcm"}
FULL = bytes(32000)
TAIL = bytes(8000)
FINAL = {"post_end_msg": True}


def assert_src(response, text):
    assert response.status_code == 200, response.text
    assert response.json() == {"src": text}


@pytest.mark.parametrize("flush_kwargs", [
    {}, {"json": {}}, {"json": {"post_end_msg": False}}, {"json": {"post_msg_end_msg": True}},
    {"json": {"post_end_msg": "False"}}, {"json": {"post_end_msg": "false"}},
])
def test_only_explicit_true_closes_after_a_soft_flush(flush_kwargs):
    backend = ReplayBackend(["<|DIRECT|>first", "<|DIRECT|> next", "<|WAIT|>"])
    app = create_app(lambda: backend, ASRStreamOptions(chunk_seconds=1, protocol="speaker"))
    with TestClient(app) as client:
        assert_src(client.post(MEETING + "/chunks", headers=PCM, content=TAIL), "first")
        assert_src(client.post(MEETING + "/end", **flush_kwargs), "")
        assert_src(client.post(MEETING + "/chunks", headers=PCM, content=FULL), " next")
        assert client.get(MEETING + "/result").json()["heard_seconds"] == 1.25
        assert_src(client.post(MEETING + "/end", json=FINAL), "")
        assert client.get(MEETING + "/result").json()["status"] == "ended"
        assert client.get("/health").json()["active_meetings"] == 0
        assert client.post(MEETING + "/chunks", headers=PCM, content=FULL).status_code == 409


def test_repeated_final_notification_never_reemits_committed_tail():
    backend = ReplayBackend(["<|DIRECT|>trailing words", "<|WAIT|>"])
    app = create_app(lambda: backend, ASRStreamOptions(chunk_seconds=1, protocol="speaker"))
    with TestClient(app) as client:
        assert_src(client.post(MEETING + "/chunks", headers=PCM, content=TAIL), "trailing words")
        assert_src(client.post(MEETING + "/end", json=FINAL), "")
        assert_src(client.post(MEETING + "/end", json=FINAL), "")
        assert client.get(MEETING + "/result").json()["status"] == "ended"


def test_final_after_flushed_context_reclaimed_blocks_late_audio_on_same_id():
    app = create_app(ReplayBackend, ASRStreamOptions(chunk_seconds=1), max_meetings=1)
    with TestClient(app) as client:
        assert_src(client.post(MEETING + "/chunks", headers=PCM, content=FULL), "")
        assert_src(client.post(MEETING + "/end"), "")
        fresh = "/v1/meetings/another"
        assert_src(client.post(fresh + "/chunks", headers=PCM, content=FULL), "")
        assert client.get(MEETING + "/result").status_code == 404
        assert_src(client.post(MEETING + "/end", json=FINAL), "")
        assert client.get(MEETING + "/result").json()["status"] == "ended"
        assert client.post(MEETING + "/chunks", headers=PCM, content=FULL).status_code == 409
        assert_src(client.post(fresh + "/chunks", headers=PCM, content=FULL), "")


@pytest.mark.parametrize("value", [1, 0, None, "1", "0", "yes", "TRUE", " true ", "", [], {}])
def test_invalid_end_flag_cannot_close_a_live_meeting(value):
    backend = ReplayBackend(["<|DIRECT|>first", "<|DIRECT|> next"])
    app = create_app(lambda: backend, ASRStreamOptions(chunk_seconds=1, protocol="speaker"))
    with TestClient(app) as client:
        assert_src(client.post(MEETING + "/chunks", headers=PCM, content=FULL), "first")
        rejected = client.post(MEETING + "/end", json={"post_end_msg": value})
        assert rejected.status_code == 422 and rejected.json()["reason"] == "invalid_end_signal"
        assert_src(client.post(MEETING + "/chunks", headers=PCM, content=FULL), " next")


def read_log(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_end_reports_actual_inputs_before_unknown_fields_are_dropped(tmp_path):
    app = create_app(ReplayBackend, ASRStreamOptions(chunk_seconds=1), debug_dir=tmp_path)
    log = tmp_path / "requests.jsonl"
    with open_request_log(log), TestClient(app) as client:
        assert_src(client.post(MEETING + "/chunks", headers=PCM, content=FULL), "")
        empty = client.post(MEETING + "/end")
        obj = client.post(MEETING + "/end", json={})
        wrong = client.post(MEETING + "/end", json={"post_msg_end_msg": "True", "nested": FINAL})
        query = client.post(MEETING + "/end?post_end_msg=True&flag=1&flag=2",
                            headers={"post-end-msg": "true"})
        literal_null = client.post(MEETING + "/end", content=b"null", headers={"Content-Type": "application/json"})
        for response in (empty, obj, wrong, query, literal_null):
            assert_src(response, "")
        assert client.get("/health").json()["active_meetings"] == 1
        assert_src(client.post(MEETING + "/end", json=FINAL), "")
        assert client.get("/health").json()["active_meetings"] == 0

    rows = read_log(next(tmp_path.rglob("events.jsonl")))
    signals = [r for r in rows if "实际请求" in r]
    assert len(signals) == 6
    assert all("post_end_msg" not in r and r["判定原因"] for r in signals[:-1])
    inputs = [r["实际请求"] for r in signals]
    assert inputs[0]["请求体格式"] == "空" and inputs[0]["请求体字节数"] == 0
    assert inputs[1]["请求体"] == {}
    assert inputs[2]["请求体"] == {"post_msg_end_msg": "True", "nested": FINAL}
    assert inputs[3]["URL参数"] == {"post_end_msg": "True", "flag": ["1", "2"]}
    assert inputs[3]["结束相关请求头"] == {"post-end-msg": "true"}
    assert inputs[4]["请求体"] is None and inputs[4]["请求体格式"] == "JSON"
    assert inputs[5]["请求体"] == FINAL
    global_rows = [r for r in read_log(log) if "end_request" in r]
    assert [r["end_request"] for r in global_rows] == inputs
    assert [r["request_id"] for r in global_rows] == [r["请求号"] for r in signals]
    assert all("post_end_msg" not in r for r in global_rows[:-1])


def test_end_validation_errors_and_redaction_in_both_logs(tmp_path):
    app = create_app(ReplayBackend, ASRStreamOptions(chunk_seconds=1), debug_dir=tmp_path)
    log = tmp_path / "requests.jsonl"
    with open_request_log(log), TestClient(app) as client:
        assert_src(client.post(MEETING + "/chunks", headers=PCM, content=FULL), "")
        path = MEETING + "/end?api_key=private-query"
        assert client.post(path, data={"post_end_msg": "True", "password": "private-value"}).status_code == 422
        assert client.post(path, json={"post_end_msg": None}).status_code == 422
        bad = '{"post_end_msg":True}'
        assert client.post(path, content=bad, headers={"Content-Type": "application/json"}).status_code == 422
        assert_src(client.post(path, headers={"Authorization": "private-header"},
                               json={"details": {"access_token": "private-json", "flag": False},
                                     "audio": "private-audio"}), "")
        assert_src(client.post(path, json={"padding": "private-large" * 500}), "")
        assert client.get("/health").json()["active_meetings"] == 1
    journal = next(tmp_path.rglob("events.jsonl"))
    records = [r["实际请求"] for r in read_log(journal) if "实际请求" in r]
    assert records == [r["end_request"] for r in read_log(log) if "end_request" in r]
    assert records[0]["请求体格式"] == "表单" and records[0]["请求体"]["post_end_msg"] == "True"
    assert records[1]["请求体"] == {"post_end_msg": None}
    assert records[2]["请求体"] == bad and records[2]["请求体格式"] == "非标准 JSON"
    assert records[3]["请求体"]["details"]["flag"] is False
    assert "已省略" in records[4]["请求体"]
    for file in (journal, log):
        assert "private-" not in file.read_text(encoding="utf-8")


@pytest.mark.parametrize(("pause", "final"), [(False, True), (False, "True"), ("False", "true"), ("false", True)])
def test_end_journal_keeps_original_signal_and_actual_state(tmp_path, pause, final):
    tail = "<|SPK_CHANGE|>再见"
    app = create_app(lambda: ReplayBackend(["<|DIRECT|>" + tail]),
                     ASRStreamOptions(chunk_seconds=1, protocol="speaker"), debug_dir=tmp_path)
    log = tmp_path / "requests.jsonl"
    with open_request_log(log), TestClient(app) as client:
        assert_src(client.post(MEETING + "/chunks", headers=PCM, content=FULL), "")
        first = client.post(MEETING + "/end", json={"post_end_msg": pause})
        assert_src(first, tail)
        assert client.get(MEETING + "/result").json()["status"] == "flushed"
        assert client.get("/health").json()["active_meetings"] == 1
        second = client.post(MEETING + "/end", json={"post_end_msg": final})
        assert_src(second, "")
        assert client.get(MEETING + "/result").json()["status"] == "ended"
        assert client.get("/health").json()["active_meetings"] == 0
        repeat = client.post(MEETING + "/end", json={"post_end_msg": "true"})
        assert_src(repeat, "")

    rows = read_log(next(tmp_path.rglob("events.jsonl")))
    ids = [r.headers["X-Request-ID"] for r in (first, second, repeat)]
    signals = [r for r in rows if r["事件"] in ("收尾请求", "会议结束请求")]
    assert [r["请求号"] for r in signals] == ids
    assert [r["post_end_msg"] for r in signals] == [pause, final, "true"]
    assert [r["原始类型"] for r in signals] == [
        "字符串" if isinstance(v, str) else "布尔值" for v in (pause, final, "true")]
    assert [r["判定"] for r in signals] == ["暂停", "正式结束", "正式结束"]
    closed, = [r for r in rows if r["事件"] == "会议已结束"]
    assert closed["已释放会议名额"] is True and closed["终止请求号"] == ids[1]
    assert [r["会议状态"] for r in rows if r["事件"] == "返回" and "操作" in r] == [
        "已暂停，可继续", "已结束", "已结束"]
    results = [r for r in read_log(log) if r["event"] == "request_finished" and r["operation"] == "end"]
    assert [r["request_id"] for r in results] == ids
    assert [r["post_end_msg"] for r in results] == [pause, final, "true"]
    assert [r["end_requested"] for r in results] == [False, True, True]
    assert [r["status"] for r in results] == ["flushed", "ended", "ended"]
    assert [r["meeting_released"] for r in results] == [False, True, False]
    assert results[1]["final_request_id"] == ids[1]
    assert results[-1]["end_reason"] == "already_ended"


def test_only_post_end_msg_controls_meeting_lifetime():
    app = create_app(ReplayBackend, ASRStreamOptions(chunk_seconds=1))
    with TestClient(app) as client:
        assert_src(client.post(MEETING + "/chunks", headers=PCM, content=FULL), "")
        for flags in ({"post_msg_end_msg": True}, {"post_end_msg": False, "post_msg_end_msg": True}):
            assert_src(client.post(MEETING + "/end", json=flags), "")
            assert client.get(MEETING + "/result").json()["status"] == "flushed"
            assert client.get("/health").json()["active_meetings"] == 1
        assert_src(client.post(MEETING + "/end", json={"post_end_msg": True, "post_msg_end_msg": False}), "")
        assert client.get(MEETING + "/result").json()["status"] == "ended"
        assert client.get("/health").json()["active_meetings"] == 0


def test_final_string_arriving_during_pause_closes_once(tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()
    original = Meeting.process

    def hold_pause(self, audio, ending, trace, silence_ms=None):
        if ending:
            started.set()
            assert release.wait(5)
        return original(self, audio, ending, trace, silence_ms)

    monkeypatch.setattr(Meeting, "process", hold_pause)
    tail = "<|SPK_CHANGE|>明天见"
    app = create_app(lambda: ReplayBackend(["<|DIRECT|>" + tail]),
                     ASRStreamOptions(chunk_seconds=1, protocol="speaker"), debug_dir=tmp_path)

    async def exercise():
        async with app.router.lifespan_context(app), AsyncClient(
                transport=ASGITransport(app=app), base_url="http://local") as client:
            assert_src(await client.post(MEETING + "/chunks", headers=PCM, content=FULL), "")
            first = asyncio.create_task(client.post(MEETING + "/end", json={"post_end_msg": False}))
            try:
                assert await asyncio.to_thread(started.wait, 2)
                second = asyncio.create_task(client.post(MEETING + "/end", json={"post_end_msg": "True"}))
                path = next(tmp_path.rglob("events.jsonl"))

                async def wait_for_final():
                    while not any(r["事件"] == "会议结束请求" for r in read_log(path)):
                        await asyncio.sleep(.01)

                await asyncio.wait_for(wait_for_final(), 2)
            finally:
                release.set()
            a, b = await asyncio.gather(first, second)
            assert_src(a, tail)
            assert_src(b, "")
            assert (await client.get("/health")).json()["active_meetings"] == 0
            assert (await client.get(MEETING + "/result")).json()["status"] == "ended"
            rows = read_log(path)
            assert [r["post_end_msg"] for r in rows if "判定" in r] == [False, "True"]
            joined, = [r for r in rows if r["事件"] == "会议结束请求"]
            assert joined["在途请求号"] == a.headers["X-Request-ID"]
            closed, = [r for r in rows if r["事件"] == "会议已结束"]
            assert closed["请求号"] == closed["终止请求号"] == b.headers["X-Request-ID"]

    asyncio.run(exercise())
