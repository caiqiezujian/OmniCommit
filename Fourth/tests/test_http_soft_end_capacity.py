"""Meeting admission and ordering across Fourth HTTP soft flushes."""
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


BASE = "/v1/meetings"
PCM = {"Content-Type": "audio/pcm"}
ONE_SECOND = bytes(32000)


def test_many_short_flushes_respect_engine_audio_slots_and_keep_the_clock():
    class LimitedBackend:
        max_audio_turns = 2

        def generate(self, messages, audios):
            assert len(audios) <= self.max_audio_turns
            return "word"

    options = FourthStreamOptions(chunk_seconds=1, protocol="plain")
    with TestClient(create_app(LimitedBackend, options)) as client:
        path = BASE + "/short"
        for index in range(5):
            assert client.post(path + "/chunks", headers=PCM, content=bytes(8000)).json() == {"src": ""}
            assert client.post(path + "/end").json() == {"src": "word"}
            result = client.get(path + "/result").json()
            assert result["heard_seconds"] == (index + 1) * .25
            assert result["turns"][0]["turn"] == index + 1
            assert result["gaps"] == []


def test_full_service_reclaims_oldest_flushed_context_only_after_valid_upload():
    options = FourthStreamOptions(chunk_seconds=1, protocol="plain")
    app = create_app(ReplayBackend, options, max_meetings=3)
    with TestClient(app) as client:
        for key in ("active", "old", "recent"):
            assert client.post(f"{BASE}/{key}/chunks", headers=PCM, content=ONE_SECOND).status_code == 200
        assert client.post(f"{BASE}/new/chunks", headers=PCM, content=ONE_SECOND).status_code == 429
        for key in ("old", "recent"):
            assert client.post(f"{BASE}/{key}/end").status_code == 200

        assert client.post(f"{BASE}/unknown/end").json() == {"src": ""}
        assert client.get("/health").json()["active_meetings"] == 3
        assert client.post(f"{BASE}/new/chunks", headers=PCM, content=b"x").status_code == 400
        assert client.get(f"{BASE}/old/result").status_code == 200
        assert client.post(f"{BASE}/new/chunks", headers=PCM, content=ONE_SECOND).status_code == 200
        assert client.get(f"{BASE}/old/result").status_code == 404
        assert client.get(f"{BASE}/recent/result").status_code == 200
        assert client.post(f"{BASE}/active/chunks", headers=PCM, content=ONE_SECOND).status_code == 200
        assert client.get(f"{BASE}/active/result").json()["heard_seconds"] == 2

        # Reclaimed IDs can start again. The other idle flushed context makes room.
        assert client.post(f"{BASE}/old/chunks", headers=PCM, content=ONE_SECOND).status_code == 200
        assert client.get(f"{BASE}/old/result").json()["heard_seconds"] == 1
        assert client.get(f"{BASE}/recent/result").status_code == 404


def test_overlapping_flushes_emit_tail_once_and_accept_next_audio_in_order():
    class GatedBackend:
        def __init__(self):
            self.entered = threading.Event()
            self.release = threading.Event()
            self.calls = 0

        def generate(self, messages, audios):
            self.calls += 1
            if self.calls == 1:
                self.entered.set()
                assert self.release.wait(10)
                return "tail"
            assert any(m["role"] == "assistant" and m["content"] == "tail" for m in messages)
            return " next"

    async def exercise():
        backend = GatedBackend()
        app = create_app(lambda: backend, FourthStreamOptions(chunk_seconds=1, protocol="plain"),
                         max_meetings=1, max_in_flight=1)
        async with app.router.lifespan_context(app), AsyncClient(
                transport=ASGITransport(app), base_url="http://testserver") as client:
            path = f"{BASE}/running"
            buffered = await client.post(path + "/chunks", headers=PCM, content=bytes(8000))
            assert buffered.json() == {"src": ""}
            first = asyncio.create_task(client.post(path + "/end"))
            try:
                assert await asyncio.to_thread(backend.entered.wait, 5)
                duplicate = asyncio.create_task(client.post(path + "/end"))
                next_packet = asyncio.create_task(client.post(path + "/chunks", headers=PCM, content=ONE_SECOND))
                await asyncio.sleep(0)  # The requests run until the first await on the busy flush.
                unrelated_end = await client.post(f"{BASE}/unopened/end")
                assert unrelated_end.status_code == 200 and unrelated_end.json() == {"src": ""}
                assert (await client.post(f"{BASE}/new/chunks", headers=PCM, content=ONE_SECOND)).status_code == 429
            finally:
                backend.release.set()
            results = await asyncio.wait_for(asyncio.gather(first, duplicate, next_packet), timeout=5)
            assert [r.status_code for r in results] == [200, 200, 200]
            assert [r.json()["src"] for r in results] == ["tail", "", " next"]
            assert backend.calls == 2
            assert (await client.get(path + "/result")).json()["heard_seconds"] == 1.25

    asyncio.run(exercise())
