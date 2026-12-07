"""Follow committed and pending speech across HTTP cancellation, capacity and pause."""
import asyncio
from pathlib import Path
import sys
import threading

import numpy as np
import pytest

pytest.importorskip("fastapi")
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.http_service import create_app
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.service_session import FourthStreamOptions


def test_disconnected_packet_with_speaker_and_guard_keeps_each_meetings_text():
    entered = threading.Event()
    release = threading.Event()
    boundary = DIRECT + "先发。" + SPK_CHANGE + "暂存。"
    repeated = "对，" * 10
    resumed_history = []

    class Backend:
        def generate(self, messages, audios):
            clip = tuple(round(float(x) * 32768) for x in audios[-1][::16000])
            if clip == (2,):
                entered.set()
                assert release.wait(timeout=5)
            if clip == (3,):
                resumed_history.extend(m["content"] for m in messages if m["role"] == "assistant")
            return {"text": {
                (1,): boundary, (2,): DIRECT + repeated, (3,): DIRECT + "继续。",
                (1, 2): DIRECT + "先发。" + SPK_CHANGE + repeated,
                (10,): DIRECT + "另一场。", (11,): DIRECT + "下一句。",
            }[clip]}

    async def exercise():
        options = FourthStreamOptions(protocol="speaker", chunk_seconds=1, enable_recovery=True,
                                      recovery_mode="merged_audio", recovery_wait_turns=5)
        api = create_app(Backend, options, max_meetings=2, max_in_flight=1,
                         repeat_early_stop_count=10, speaker_delay_turns=2)
        async with api.router.lifespan_context(api), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api), base_url="http://local/v1/meetings/") as client:
            def packet(meeting, *values):
                pcm = np.repeat(np.array(values, dtype="<i2"), 16000)
                return client.post(meeting + "/chunks", content=pcm.tobytes(), headers={"Content-Type": "audio/pcm"})

            assert (await packet("B", 10)).json() == {"src": "另一场。"}
            waiter = asyncio.create_task(packet("A", 1, 2))
            try:
                assert await asyncio.to_thread(entered.wait, 3)
                waiter.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiter
                assert (await client.get("A/result")).status_code == 202
                busy = await client.post("A/end", json={"post_msg_end_msg": False})
                assert (busy.status_code, busy.json()["reason"]) == (409, "in_flight")
                limited = await packet("B", 11)
                assert (limited.status_code, limited.json()["reason"]) == (429, "inference_capacity")
            finally:
                release.set()

            async def get_finished():
                while (result := await client.get("A/result")).status_code == 202:
                    await asyncio.sleep(.005)
                return result.json()

            recovered = await asyncio.wait_for(get_finished(), timeout=3)
            assert recovered["text"] == "先发。"
            assert recovered["turns"][1]["text"] == WAIT
            assert recovered["turns"][1]["output_guard"]["reason"] == "generation_loop"
            assert (await packet("B", 11)).json() == {"src": "下一句。"}
            assert (await client.post("A/end", json={"post_msg_end_msg": False})).json() == {"src": ""}
            assert (await client.post("A/end")).json() == {"src": ""}
            assert (await packet("A", 3)).json() == {"src": SPK_CHANGE + "继续。"}
            assert resumed_history == [DIRECT + "先发。", WAIT]
            for meeting in ("A", "B"):
                for _ in range(2):
                    end = await client.post(meeting + "/end", json={"post_msg_end_msg": True})
                    assert end.status_code == 200 and end.json() == {"src": ""}

    asyncio.run(exercise())
