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
from omnicommit_asr.http_service import create_app
from omnicommit_asr.runtime.streaming import ReplayBackend
from omnicommit_asr.service_session import ASRStreamOptions


BASE = "/v1/meetings"
PCM = {"Content-Type": "audio/pcm"}
ONE_SECOND = bytes(32000)


def test_many_short_flushes_respect_engine_audio_slots_and_keep_the_clock():
    class LimitedBackend:
        max_audio_turns = 2

        def generate(self, messages, audios):
            assert len(audios) <= self.max_audio_turns
            return "word"

    options = ASRStreamOptions(chunk_seconds=1, protocol="plain")
    with TestClient(create_app(LimitedBackend, options)) as client:
        path = BASE + "/short"
        for index in range(5):
            assert client.post(path + "/chunks", headers=PCM, content=bytes(8000)).json() == {"src": "word"}

            result = client.get(path + "/result").json()
            assert result["heard_seconds"] == (index + 1) * .25
            assert result["turns"][0]["turn"] == index + 1
            assert result["gaps"] == []
            assert client.post(path + "/end").json() == {"src": ""}


def test_full_service_reclaims_oldest_flushed_context_only_after_valid_upload():
    options = ASRStreamOptions(chunk_seconds=1, protocol="plain")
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
