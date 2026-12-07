"""Exercise meeting admission, timeouts and incremental audio over the real ASGI routes."""
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from io import BytesIO
import json
import logging
from pathlib import Path
import sys
import threading
import time
from unittest.mock import Mock
import wave

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.http_service import Meeting, create_app
from fourth_asr.runtime.streaming import GenerationTruncated, ReplayBackend
from fourth_asr.service_session import FourthStreamOptions


BASE = "/v1/meetings/"
STEP = 8000
RAW = {"Content-Type": "audio/pcm"}
WAIT = "<|WAIT|>"


@pytest.fixture
def request_records(caplog, monkeypatch):
    name = "fourth_asr.http_requests"
    monkeypatch.setattr(logging.getLogger(name), "propagate", True)
    caplog.set_level(logging.INFO, logger=name)

    def read(event, *, response=None, key=None):
        rows = [json.loads(record.getMessage()) for record in caplog.records if record.name == name]
        return [row for row in rows if row["event"] == event
                and (response is None or row.get("request_id") == response.headers["X-Request-ID"])
                and (key is None or row.get("meeting_id") == key)]

    return read


def app(backend, chunk_seconds=.5, **settings):
    return create_app(lambda: backend, FourthStreamOptions(protocol="plain", chunk_seconds=chunk_seconds), **settings)


def audio(client, key, count=STEP, value=0):
    return client.post(BASE + key + "/chunks", content=np.full(count, value, dtype="<i2").tobytes(), headers=RAW)


def wav(data, rate=16000):
    f = BytesIO()
    with wave.open(f, "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        out.writeframes(data)
    return f.getvalue()


def assert_src(response, expected):
    assert response.status_code == 200, response.text
    assert response.json() == {"src": expected}


def test_integer_second_json_packets_only_return_new_transcript():
    # The caller sends 1, 2 and 3 seconds without querying server state.
    replies = [WAIT, "Please", " confirm", WAIT, " the time", ".", WAIT]
    with TestClient(app(ReplayBackend(replies), chunk_seconds=1)) as client:
        path = BASE + "meeting-001"
        for seconds, text in [(1, ""), (2, "Please confirm"), (3, " the time.")]:
            data = base64.b64encode(bytes(seconds * 16000 * 4)).decode("ascii")
            assert_src(client.post(path + "/chunks", json={"data": data}), text)
        assert_src(client.post(path + "/end"), "")


def test_speaker_http_src_and_detailed_history():
    raw = "<|DIRECT|><|SPK_CHANGE|>能。<|SPK_CHANGE|>好。"
    backend = ReplayBackend(["<|DIRECT|>能听到吗？", raw, WAIT])
    options = FourthStreamOptions(enable_recovery=False)
    with TestClient(create_app(lambda: backend, options)) as client:
        assert client.get("/health").json()["action_protocol"] == "speaker"
        assert_src(audio(client, "s", count=32000), "能听到吗？")
        row = client.get(BASE + "s/result").json()["turns"][1]
        assert row["text"] == raw
        assert row["transcript_parts"] == [{"text": "能。", "speaker_change": True},
                                           {"text": "好。", "speaker_change": True}]
        assert_src(client.post(BASE + "s/end"), "<|SPK_CHANGE|>能。<|SPK_CHANGE|>好。")


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.usefixtures("unavailable_speaker_review")
def test_deferred_speaker_text_survives_packet_failure_or_is_delivered_once(partial):
    class FailingBackend(ReplayBackend):
        def generate(self, messages, audios):
            if audios[-1][0] < 0:
                raise MemoryError("failed audio turn")
            return super().generate(messages, audios)

    replies = ["<|DIRECT|>A<|SPK_CHANGE|>B"]
    if partial:
        replies.append("<|DIRECT|> C")
    replies.append("<|DIRECT|> D")
    model = FailingBackend(replies)
    with TestClient(create_app(lambda: model, FourthStreamOptions(chunk_seconds=.5))) as client:
        assert_src(audio(client, "s"), "A")
        packet = np.full(STEP, -1, dtype="<i2")
        if partial:
            packet = np.concatenate((np.zeros(STEP, dtype="<i2"), packet))
        failed = client.post(BASE + "s/chunks", headers=RAW, content=packet.tobytes())
        assert failed.status_code == 500
        assert failed.json()["text"] == ("<|SPK_CHANGE|>B C" if partial else "")
        assert_src(audio(client, "s"), " D" if partial else "<|SPK_CHANGE|>B D")


def test_json_float32_is_lossless_across_json_wav_and_pcm_packets():
    class Capture(ReplayBackend):
        def __init__(self):
            super().__init__(["first", " second", WAIT])
            self.blocks = []

        def generate(self, messages, audios):
            if messages[-1]["content"] == "<audio>":
                self.blocks.append(audios[-1].copy())
            return super().generate(messages, audios)

    def encoded(samples):
        return {"data": base64.b64encode(samples.tobytes()).decode("ascii")}

    model = Capture()
    # Include floats that would change or disappear if converted through int16.
    start = np.resize(np.array([-.12345679, 1e-9, -1., 1.], dtype="<f4"), STEP - 2)
    middle = np.array([32767], dtype="<i2")
    last = np.array([-32768], dtype="<i2")
    tail = np.array([-.9876543, 1e-9], dtype="<f4")
    path = BASE + "mixed"
    with TestClient(app(model, max_packet_seconds=.5)) as client:
        first = client.post(path + "/chunks", json=encoded(start))
        assert_src(first, "")
        buffered = client.post(path + "/chunks", content=wav(middle.tobytes()),
                               headers={"Content-Type": "audio/wav"})
        assert_src(buffered, "")
        assert_src(client.post(path + "/chunks", headers=RAW, content=last.tobytes()), "first")
        assert_src(client.post(path + "/chunks", json=encoded(tail)), "")
        assert_src(client.post(path + "/end"), " second")
        ended = client.get(path + "/result").json()
    assert ended["text"] == " second" and ended["heard_seconds"] == pytest.approx(.5 + 2 / 16000)
    full, padded = model.blocks
    expected = np.concatenate([start, middle.astype("f4") / 32768, last.astype("f4") / 32768])
    np.testing.assert_array_equal(full, expected)
    np.testing.assert_array_equal(padded[:len(tail)], tail)
    assert full.dtype == padded.dtype == np.float32 and not np.any(padded[len(tail):])


def test_invalid_float32_requests_leave_buffer_and_capacity_intact():
    headers = {"Content-Type": "application/json; charset=utf-8"}
    path = BASE + "malformed"
    def payload(raw):
        return json.dumps({"data": base64.b64encode(raw).decode("ascii")}).encode("utf-8")

    bad_bodies = [
        b"{", b"[]", b"{}", b'{"data":null}', b'{"data":[]}', b'{"data":""}',
        b'{"data":"AAAAAA==!"}', payload(bytes(5)),
        *(payload(np.array([value], dtype="<f4").tobytes()) for value in [np.nan, np.inf, -np.inf, -4.]),
    ]
    with TestClient(app(ReplayBackend(), max_packet_seconds=.5, max_meetings=1)) as client:
        assert client.post(path + "/chunks", content=bad_bodies[0], headers=headers).status_code == 400
        assert client.get("/health").json()["active_meetings"] == 0
        assert_src(client.post(path + "/chunks", content=payload(bytes(4)), headers=headers), "")
        initial = client.get(path + "/result").json()
        assert initial["buffered_seconds"] == 1 / 16000
        for body in bad_bodies:
            assert client.post(path + "/chunks", content=body, headers=headers).status_code == 400
        oversized = payload(bytes(4 * (STEP + 1)))
        assert client.post(path + "/chunks", content=oversized, headers=headers).status_code == 413
        # The preceding bad packets neither advanced the meeting nor destroyed its previous tail.
        assert client.get(path + "/result").json() == initial
        assert_src(client.post(path + "/chunks", content=payload(bytes(4 * STEP)), headers=headers), "")
        limit = client.get(path + "/result").json()
        assert limit["buffered_seconds"] == 1 / 16000 and limit["heard_seconds"] == .5


def test_reblocking_and_flushing_a_short_tail_before_resuming():
    class Model(ReplayBackend):
        def __init__(self):
            super().__init__(["a", WAIT, " b", " c"])
            self.heard = []

        def generate(self, messages, audios):
            if messages[-1]["content"] == "<audio>":
                self.heard.append(audios[-1].copy())
            return super().generate(messages, audios)

    model = Model()
    with TestClient(app(model)) as client:
        assert_src(audio(client, "abc", 100, 33), "")
        buffered = client.get(BASE+"abc/result").json()
        assert (buffered["status"], buffered["action"], buffered["heard_seconds"]) == ("buffered", None, 0)
        body = np.full(2 * STEP + 100, 44, dtype="<i2").tobytes()
        assert_src(client.post(BASE+"abc/chunks", headers={"Content-Type": "audio/wav"}, content=wav(body)), "a")
        row = client.get(BASE+"abc/result").json()
        assert (row["status"], row["action"], row["text"]) == ("ok", "DIRECT", "a")
        assert [t["action"] for t in row["turns"]] == ["DIRECT", "WAIT"]
        assert row["buffered_seconds"] == 200 / 16000 and row["heard_seconds"] == 1
        assert_src(client.post(BASE+"abc/end"), " b")
        end = client.get(BASE+"abc/result").json()
        assert end["status"] == "flushed" and end["text"] == " b"
        assert end["heard_seconds"] == pytest.approx(1 + 200 / 16000)
        assert [t["event"] for t in end["turns"]] == ["audio"]
        np.testing.assert_array_equal(model.heard[0][:100], np.full(100, 33 / 32768))
        assert np.all(model.heard[0][100:] == 44/32768)
        assert np.all(model.heard[2][:200] == 44/32768) and not np.any(model.heard[2][200:])
        assert_src(client.post(BASE+"abc/end"), "")
        assert len(model.heard) == 3
        assert_src(audio(client, "abc", value=77), " c")
        resumed, = client.get(BASE+"abc/result").json()["turns"]
        assert resumed["turn"] == 4 and resumed["start_seconds"] == pytest.approx(1 + 200 / 16000)
        assert resumed["end_seconds"] == pytest.approx(1.5 + 200 / 16000)
        assert client.get("/health").json()["active_meetings"] == 1


def test_slow_inference_waits_on_same_post_and_keeps_its_capacity():
    class Gate:
        release = threading.Event()
        entered = threading.Event()
        def generate(self, messages, audios):
            self.entered.set()
            assert self.release.wait(3)
            return "reply"
    gate = Gate()
    with TestClient(app(gate, max_in_flight=1)) as client, ThreadPoolExecutor(1) as pool:
        request = pool.submit(audio, client, "late")
        try:
            assert gate.entered.wait(2)
            assert audio(client, "late").status_code == 409
            full = audio(client, "other")
            assert full.status_code == 429
            assert (full.json()["reason"], full.json()["used"], full.json()["limit"]) == ("inference_capacity", 1, 1)
            with pytest.raises(FutureTimeout):
                request.result(timeout=1.0)  # Longer than the former 900 ms return-202 budget.
        finally:
            gate.release.set()
        assert_src(request.result(timeout=2), "reply")
        assert_src(audio(client, "late"), "reply")
        assert_src(audio(client, "other"), "reply")


def test_meeting_workers_concurrent_and_histories_isolated():
    class Model:
        barrier = threading.Barrier(2)
        def generate(self, messages, audios):
            self.barrier.wait(timeout=3)
            assert all(np.array_equal(audios[0], x) for x in audios)
            return str(round(float(audios[-1][0]) * 32768))
    with TestClient(app(Model(), max_meetings=2)) as client, ThreadPoolExecutor(2) as pool:
        for _ in range(2):
            futures = [pool.submit(audio, client, "m" + str(v), STEP, v) for v in (12, 34)]
            assert [f.result().json() for f in futures] == [{"src": "12"}, {"src": "34"}]
        assert audio(client, "over").status_code == 429


def test_cancelled_http_waiter_does_not_discard_audio_or_lock_the_meeting(request_records):
    import httpx

    entered, release = threading.Event(), threading.Event()

    class Model:
        def generate(self, messages, audios):
            entered.set()
            assert release.wait(3)
            return str(len(audios))

    async def exercise():
        api = app(Model(), max_in_flight=1)
        async with api.router.lifespan_context(api), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api), base_url="http://local") as client:
            url = BASE + "cancel/chunks"
            body = bytes(STEP * 2)
            request = asyncio.create_task(client.post(url, content=body, headers=RAW))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
                conflict = await client.post(url, content=body, headers=RAW)
                assert conflict.status_code == 409
                rejected, = request_records("request_rejected", response=conflict)
                assert (rejected["reason"], rejected["blocking_operation"],
                        rejected["blocking_phase"]) == ("in_flight", "chunks", "processing")
                assert rejected["blocking_elapsed_ms"] >= 0
                original_id = rejected["blocking_request_id"]
                assert original_id != conflict.headers["X-Request-ID"]
                error = conflict.json()
                assert error["reason"] == "in_flight" and error["accepted"] is False
                assert error["request_id"] == conflict.headers["X-Request-ID"]
                assert error["blocking_request_id"] == original_id and error["blocking_elapsed_ms"] >= 0
                assert error["blocking_turn"] == 1 and error["blocking_turn_elapsed_ms"] >= 0
            finally:
                release.set()
            # Once the first operation completes, a caller can keep sending directly.
            deadline = time.monotonic() + 2
            while (await client.get("/health")).json()["in_flight"] and time.monotonic() < deadline:
                await asyncio.sleep(.005)
            finished, = request_records("request_finished", key="cancel")
            assert (finished["request_id"], finished["status_code"], finished["src_chars"]) == (original_id, 200, 1)
            assert_src(await client.post(url, content=body, headers=RAW), "2")

    asyncio.run(exercise())


def test_failed_packet_keeps_commits_and_next_packet_uses_same_meeting(request_records, tmp_path):
    class HostFailure(ReplayBackend):
        def generate(self, messages, audios):
            if len(audios) == 2 and audios[-1][0] == 0:
                raise MemoryError("host allocation failed")
            return super().generate(messages, audios)

    with TestClient(app(HostFailure(["one", "two", WAIT]), max_meetings=1, debug_dir=tmp_path)) as client:
        path = BASE + "ongoing"
        failed = audio(client, "ongoing", 3 * STEP)
        assert failed.status_code == 500
        assert failed.json()["reason"] == "packet_processing_error" and failed.json()["accepted"] is True
        assert failed.json()["request_id"] == failed.headers["X-Request-ID"]
        assert (failed.json()["error_type"], failed.json()["error"]) == ("MemoryError", "host allocation failed")
        diagnostic = client.get(path + "/result").json()
        assert failed.json()["text"] == "one"
        assert diagnostic["text"] == "one" and len(diagnostic["turns"]) == 1
        assert diagnostic["status"] == "error" and diagnostic["unprocessed_seconds"] == 1
        assert client.get("/health").json()["active_meetings"] == 1
        trace, = request_records("processing_error", response=failed)
        assert trace["error_type"] and trace["stack"]
        assert_src(audio(client, "ongoing", value=1), "two")
        turn, = client.get(path + "/result").json()["turns"]
        assert (turn["turn"], turn["start_seconds"], turn["end_seconds"]) == (4, 1.5, 2)
        assert_src(client.post(path + "/end"), "")
        assert client.get("/health").json()["active_meetings"] == 1
        log, = tmp_path.rglob("events.jsonl")
        assert any(json.loads(row)["事件"] == "会议继续" for row in log.read_text(encoding="utf-8").splitlines())


def test_request_log_failure_does_not_hold_meeting_reservation(monkeypatch):
    def broken_request_log(event, **fields):
        if event == "request_started":
            raise OSError("log sink unavailable")

    monkeypatch.setattr("fourth_asr.http_service.request_event", broken_request_log)
    with TestClient(app(ReplayBackend(["one", "two", WAIT]))) as client:
        assert_src(audio(client, "ongoing"), "one")
        assert client.get("/health").json()["in_flight"] == 0
        assert_src(audio(client, "ongoing"), "two")
        assert_src(client.post(BASE + "ongoing/end"), "")


def test_unexpected_decode_exception_is_one_gap_inside_one_packet():
    wrapped = RuntimeError()
    wrapped.__cause__ = ArithmeticError("bad score")

    class Model:
        replies = iter(["one", wrapped, " three", " four", WAIT])

        def generate(self, messages, audios):
            reply = next(self.replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

    with TestClient(app(Model())) as client:
        response = audio(client, "ongoing", 3 * STEP)
        assert_src(response, "one three")
        assert response.headers["X-ASR-Gap-Count"] == "1"
        gap, = client.get(BASE + "ongoing/result").json()["gaps"]
        assert gap["error_type"] == "RuntimeError" and "ArithmeticError: bad score" in gap["error"]
        assert (gap["start_seconds"], gap["end_seconds"]) == (.5, 1)
        assert_src(audio(client, "ongoing"), " four")


@pytest.mark.parametrize("resume_with_audio", [True, False])
def test_unexpected_end_worker_exception_keeps_same_meeting(monkeypatch, resume_with_audio):
    original = Meeting.process
    first_end = True

    def fail_once(self, pcm, ending, trace, silence_ms=None):
        nonlocal first_end
        if ending and first_end:
            first_end = False
            raise RuntimeError("unexpected worker exception")
        return original(self, pcm, ending, trace, silence_ms)

    monkeypatch.setattr(Meeting, "process", fail_once)
    with TestClient(app(ReplayBackend(["one", "two", WAIT]))) as client:
        path = BASE + "ongoing"
        # Half a turn is buffered and accepted before the failed finish request.
        assert_src(audio(client, "ongoing", STEP + STEP // 2), "one")
        assert client.post(path + "/end").status_code == 500
        assert client.get("/health").json()["active_meetings"] == 1
        if resume_with_audio:
            assert_src(audio(client, "ongoing"), "two")
            turn, = client.get(path + "/result").json()["turns"]
            assert (turn["turn"], turn["start_seconds"], turn["end_seconds"]) == (3, .75, 1.25)
        assert_src(client.post(path + "/end"), "")
        assert client.get("/health").json()["active_meetings"] == 1


def test_length_gap_in_a_multi_turn_packet_preserves_commits_and_continues():
    class Capped:
        replies = iter(["before", WAIT, None, None, " after", None, None])
        def generate(self, messages, audios):
            text = next(self.replies)
            if text is None:
                raise GenerationTruncated("vLLM", 8, 60, 8, 4096)
            return text

    with TestClient(app(Capped())) as client:
        assert_src(audio(client, "long", count=4 * STEP), "before after")
        row = client.get(BASE+"long/result").json()
        assert row["status"] == "partial" and row["action"] == "DIRECT" and row["text"] == "before after"
        assert [t["action"] for t in row["turns"]] == ["DIRECT", "WAIT", None, "DIRECT"]
        gap, = row["gaps"]
        assert (gap["turn"], gap["event"], gap["start_seconds"], gap["end_seconds"]) == (3, "audio", .5, 1.5)
        assert_src(audio(client, "long", count=100), "")
        assert_src(client.post(BASE+"long/end"), "")
        end = client.get(BASE+"long/result").json()
        assert end["status"] == "flushed" and end["action"] is None and len(end["gaps"]) == 1
        assert end["gaps"][0]["start_seconds"] == 2
        assert end["gaps"][0]["end_seconds"] == pytest.approx(2 + 100/16000)
        assert [t["event"] for t in end["turns"]] == ["audio"]


def test_gap_only_response_and_following_end_do_not_claim_model_wait(tmp_path):
    class Capped:
        def generate(self, messages, audios):
            raise GenerationTruncated("vLLM", 8, 60, 8, 4096)
    with TestClient(app(Capped(), debug_dir=tmp_path)) as client:
        assert_src(audio(client, "only-gap"), "")
        row = client.get(BASE+"only-gap/result").json()
        assert (row["status"], row["action"], row["text"]) == ("partial", None, "")
        assert len(row["gaps"]) == 1
        assert_src(client.post(BASE+"only-gap/end"), "")
        end = client.get(BASE+"only-gap/result").json()
        assert end["status"] == "flushed" and end["action"] is None and end["gaps"] == []
        log, = tmp_path.rglob("events.jsonl")
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        turn, = (r for r in rows if r["事件"] == "逐轮")
        response, = (r for r in rows if r["事件"] == "返回" and r.get("包") == 1)
        assert turn["动作"] == "解码缺口" and response["解码缺口轮"] == [1]
        assert end["turns"] == [] and all(row["事件"] != "收尾轮" for row in rows)


def test_invalid_audio_does_not_allocate_or_modify_a_meeting():
    with TestClient(app(ReplayBackend(), max_packet_seconds=1.0)) as client:
        assert_src(client.post(BASE+"test/end"), "")
        for content, kind, expected in [
            (b"bad", "audio/pcm", 400), (b"", "audio/wav", 400), (b"bad", "audio/mp3", 415),
            (wav(bytes(200), 8000), "audio/wav", 415), (bytes(32002), "audio/pcm", 413),
            (wav(bytes(200))[:-1], "audio/wav", 400), (wav(bytes(32002)), "audio/wav", 413),
        ]:
            r = client.post(BASE+"test/chunks", content=content, headers={"Content-Type":kind})
            assert r.status_code == expected, r.text
        assert client.get("/health").json()["active_meetings"] == 0
        assert_src(audio(client, "test", 100), "")


def test_repeated_capacity_rejections_do_not_create_meeting_archives(request_records, tmp_path):
    api = app(ReplayBackend(), max_meetings=1, debug_dir=tmp_path, event_log_mode="detailed")
    with TestClient(api) as client:
        assert_src(audio(client, "live"), "")
        for _ in range(3):
            rejected = audio(client, "waiting")
            assert rejected.status_code == 429
            entry, = request_records("request_rejected", response=rejected)
            assert entry["reason"] == "meeting_capacity"
        assert not (tmp_path / "waiting").exists()
        assert_src(client.post(BASE + "live/end", json={"post_msg_end_msg": True}), "")
        accepted = audio(client, "waiting")
        assert_src(accepted, "")
    events, = (tmp_path / "waiting").glob("*/events.jsonl")
    rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    packet, = [row for row in rows if row["事件"] == "收包"]
    assert (packet["包"], packet["请求号"]) == (1, accepted.headers["X-Request-ID"])


@pytest.fixture
def meeting_clock(monkeypatch):
    clock = Mock(wraps=time)
    clock.monotonic.return_value = 1000
    monkeypatch.setattr("fourth_asr.http_service.time", clock)
    return clock.monotonic


@pytest.mark.parametrize("pause", [False, True], ids=["no-pause", "soft-end"])
@pytest.mark.parametrize("settings", [{}, {"idle_timeout_seconds": 600}], ids=["default", "legacy-timeout"])
def test_meeting_continues_after_hours_without_audio(meeting_clock, pause, settings):
    class Backend(ReplayBackend):
        def generate(self, messages, audios):
            previous_text = [m["content"] for m in messages if m["role"] == "assistant"]
            return "again" if "first" in previous_text else "first"

    path = BASE + "break"
    with TestClient(app(Backend(), **settings)) as client:
        assert client.get("/health").json()["idle_timeout_seconds"] is None
        assert_src(audio(client, "break"), "first")
        if pause:
            assert_src(client.post(path + "/end", json={"post_msg_end_msg": False}), "")
        meeting_clock.return_value += 4 * 3600
        assert_src(audio(client, "break"), "again")
        result = client.get(path + "/result").json()
        assert result["heard_seconds"] == 1
        resumed, = result["turns"]
        assert (resumed["turn"], resumed["start_seconds"]) == (2, .5)


def test_closed_results_have_bounded_size_and_retention(meeting_clock):
    with TestClient(app(ReplayBackend(), max_meetings=1)) as client:
        for key in ("oldest", "middle", "latest"):
            assert audio(client, key).status_code == 200
            assert client.post(BASE + key + "/end", json={"post_msg_end_msg": True}).status_code == 200
        assert client.get(BASE + "oldest/result").status_code == 404
        assert client.get(BASE + "middle/result").status_code == 200
        ended = audio(client, "latest")
        assert ended.status_code == 409 and ended.json()["reason"] == "ended"
        meeting_clock.return_value += 601
        assert client.get(BASE + "latest/result").status_code == 404


def test_slow_upload_does_not_hold_an_inference_slot_or_consume_audio():
    import httpx

    async def exercise():
        api = app(ReplayBackend(), max_in_flight=1, upload_timeout_seconds=.05)
        async def slow_body():
            yield bytes(100)
            await asyncio.sleep(1)
            yield bytes(100)
        async with api.router.lifespan_context(api), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api), base_url="http://local") as client:
            url = BASE+"slow/chunks"
            response = await client.post(url, content=slow_body(), headers=RAW)
            assert response.status_code == 408
            health = (await client.get("/health")).json()
            assert health["active_meetings"] == health["in_flight"] == 0
            response = await client.post(url, content=bytes(STEP * 2), headers=RAW)
            assert_src(response, "")
    asyncio.run(exercise())


def test_conflict_during_upload_links_both_requests_and_allows_later_flushes(request_records, caplog, tmp_path):
    import httpx

    async def exercise():
        waiting, release = asyncio.Event(), asyncio.Event()
        transcript = "Confidential transcript."
        pcm = np.full(STEP, .12345, dtype="<f4").tobytes()
        encoded = base64.b64encode(pcm).decode("ascii")
        packet = json.dumps({"data": encoded}).encode("ascii")

        async def upload():
            yield packet[:50]
            waiting.set()
            await release.wait()
            yield packet[50:]

        api = app(ReplayBackend([transcript, WAIT]), debug_dir=tmp_path)
        async with api.router.lifespan_context(api), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api), base_url="http://local") as client:
            path = BASE + "upload"
            task = asyncio.create_task(client.post(path + "/chunks", content=upload(),
                                                   headers={"Content-Type": "application/json"}))
            try:
                await asyncio.wait_for(waiting.wait(), timeout=2)
                busy = await client.post(path + "/end")
                assert busy.status_code == 409
            finally:
                release.set()
                accepted = await task
            assert_src(accepted, transcript)
            busy_log, = request_records("request_rejected", response=busy)
            assert (busy_log["reason"], busy_log["operation"], busy_log["blocking_operation"],
                    busy_log["blocking_phase"]) == ("in_flight", "end", "chunks", "upload")
            assert busy_log["blocking_request_id"] == accepted.headers["X-Request-ID"]
            assert busy_log["blocking_elapsed_ms"] >= 0
            finished, = request_records("request_finished", response=accepted)
            assert finished["meeting_id"] == "upload" and finished["status_code"] == 200
            assert finished["duration_ms"] >= finished["upload_ms"] >= 0
            assert finished["src_chars"] == len(transcript)
            end = await client.post(path + "/end")
            assert_src(end, "")
            second_flush = await client.post(path + "/end")
            assert_src(second_flush, "")
            assert not request_records("request_rejected", response=second_flush)
            assert len({r.headers["X-Request-ID"] for r in (accepted, busy, end, second_flush)}) == 4
            timeline, = (tmp_path / "upload").glob("*/events.jsonl")
            rows = [json.loads(line) for line in timeline.read_text(encoding="utf-8").splitlines()]
            rejected, = [r for r in rows if r.get("请求号") == busy.headers["X-Request-ID"]]
            assert (rejected["占用阶段"], rejected["占用包"]) == ("接收上传", 1)
        for record in caplog.records:
            if record.name == "fourth_asr.http_requests":
                line = record.getMessage()
                assert transcript not in line and encoded[:96] not in line
                assert set(json.loads(line)).isdisjoint({"src", "text", "data", "audio"})

    asyncio.run(exercise())
