"""Transport contract for the gateway's explicit end-of-meeting signal."""
import asyncio
from pathlib import Path
import sys
import threading

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.http_service import create_app
from fourth_asr.runtime.streaming import ReplayBackend
from fourth_asr.service_session import FourthStreamOptions


MEETING = "/v1/meetings/gateway-meeting"
PCM = {"Content-Type": "audio/pcm"}
FULL = bytes(32000)
TAIL = bytes(8000)
FINAL = {"post_msg_end_msg": True}


def assert_src(response, text):
    assert response.status_code == 200, response.text
    assert response.json() == {"src": text}


@pytest.mark.parametrize("flush_kwargs", [
    {}, {"json": {}}, {"json": {"post_msg_end_msg": False}}, {"json": {"post_end_msg": True}},
])
def test_only_explicit_true_closes_after_a_soft_flush(flush_kwargs):
    backend = ReplayBackend(["<|DIRECT|>first", "<|DIRECT|> next", "<|WAIT|>"])
    app = create_app(lambda: backend, FourthStreamOptions(chunk_seconds=1, protocol="speaker"))
    with TestClient(app) as client:
        assert_src(client.post(MEETING + "/chunks", headers=PCM, content=TAIL), "")
        assert_src(client.post(MEETING + "/end", **flush_kwargs), "first")
        assert_src(client.post(MEETING + "/chunks", headers=PCM, content=FULL), " next")
        assert client.get(MEETING + "/result").json()["heard_seconds"] == 1.25
        assert_src(client.post(MEETING + "/end", json=FINAL), "")
        assert client.get(MEETING + "/result").json()["status"] == "ended"
        assert client.get("/health").json()["active_meetings"] == 0
        assert client.post(MEETING + "/chunks", headers=PCM, content=FULL).status_code == 409


def test_repeated_final_notification_never_reemits_committed_tail():
    backend = ReplayBackend(["<|DIRECT|>trailing words", "<|WAIT|>"])
    app = create_app(lambda: backend, FourthStreamOptions(chunk_seconds=1, protocol="speaker"))
    with TestClient(app) as client:
        assert_src(client.post(MEETING + "/chunks", headers=PCM, content=TAIL), "")
        assert_src(client.post(MEETING + "/end", json=FINAL), "trailing words")
        assert_src(client.post(MEETING + "/end", json=FINAL), "")
        assert client.get(MEETING + "/result").json()["status"] == "ended"


def test_final_after_flushed_context_reclaimed_blocks_late_audio_on_same_id():
    app = create_app(ReplayBackend, FourthStreamOptions(chunk_seconds=1), max_meetings=1)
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


@pytest.mark.parametrize("value", ["true", 1])
def test_invalid_end_flag_cannot_close_a_live_meeting(value):
    backend = ReplayBackend(["<|DIRECT|>first", "<|DIRECT|> next"])
    app = create_app(lambda: backend, FourthStreamOptions(chunk_seconds=1, protocol="speaker"))
    with TestClient(app) as client:
        assert_src(client.post(MEETING + "/chunks", headers=PCM, content=FULL), "first")
        assert client.post(MEETING + "/end", json={"post_msg_end_msg": value}).status_code == 422
        assert_src(client.post(MEETING + "/chunks", headers=PCM, content=FULL), " next")


def test_final_notification_during_soft_flush_still_closes_and_only_emits_tail_once():
    class SlowTail:
        def __init__(self):
            self.started = threading.Event()
            self.release = threading.Event()
            self.audio_turns = 0

        def generate(self, messages, audios):
            if messages[-1]["content"] == "<audio>":
                self.audio_turns += 1
                self.started.set()
                assert self.release.wait(5)
                return "<|DIRECT|>tail"
            return "<|WAIT|>"

    async def exercise():
        backend = SlowTail()
        app = create_app(lambda: backend, FourthStreamOptions(chunk_seconds=1, protocol="speaker"))
        async with app.router.lifespan_context(app), AsyncClient(
                transport=ASGITransport(app), base_url="http://test") as client:
            assert_src(await client.post(MEETING + "/chunks", headers=PCM, content=TAIL), "")
            flush = asyncio.create_task(client.post(MEETING + "/end"))
            try:
                assert await asyncio.to_thread(backend.started.wait, 3)
                final = asyncio.create_task(client.post(MEETING + "/end", json=FINAL))
                await asyncio.sleep(0)
            finally:
                backend.release.set()
            flushed, closed = await asyncio.wait_for(asyncio.gather(flush, final), 5)
            assert_src(flushed, "tail")
            assert_src(closed, "")
            assert backend.audio_turns == 1
            assert (await client.get(MEETING + "/result")).json()["status"] == "ended"
            assert (await client.post(MEETING + "/chunks", headers=PCM, content=FULL)).status_code == 409

    asyncio.run(exercise())
