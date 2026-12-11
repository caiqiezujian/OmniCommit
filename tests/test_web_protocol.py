"""Verify server startup negotiation and the exact wire transcript on recovery."""
from pathlib import Path
import json
import runpy
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omnicommit_asr.runtime.streaming import GenerationTruncated, ReplayBackend
from omnicommit_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT, get_protocol
from omnicommit_asr.service_backend import read_export_protocol
from omnicommit_asr.service_session import ASRStreamOptions, WebStreamSession
from omnicommit_asr.service_web import create_app


@pytest.mark.parametrize("mode", ["explicit", "plain", "speaker"])
def test_cli_selects_checkpoint_protocol_before_model_load(tmp_path, monkeypatch, mode):
    inventory = tmp_path / "tokens.txt"
    inventory.write_text("\n".join(get_protocol(mode).tokens), encoding="utf8")
    tokens, metadata = read_export_protocol(inventory)
    (tmp_path / "omnicommit_tokens.json").write_text(json.dumps({**metadata, "tokens": tokens}))
    main = runpy.run_path(str(ROOT / "tools/serve_web.py"))["main"]
    captured = []
    monkeypatch.setitem(main.__globals__, "serve_web", lambda p, args, factory, opts, app: captured.append(opts))
    main(["--model", str(tmp_path)])
    assert captured[0].protocol == mode
    assert not captured[0].enable_recovery
    main(["--model", str(tmp_path), "--recovery"])
    assert captured[1].enable_recovery == (mode != "plain")
    other = "explicit" if mode == "plain" else "plain"
    with pytest.raises(SystemExit):
        main(["--model", str(tmp_path), "--protocol", other])


@pytest.mark.parametrize("audio_prompt_reminder", [False, True])
def test_websocket_reviews_fresh_sliding_windows_then_reuses_the_accepted_pair(audio_prompt_reminder):
    from fastapi.testclient import TestClient

    class Recorder(ReplayBackend):
        def generate(self, messages, audios):
            requests.append((messages, list(audios)))
            return super().generate(messages, audios)

    requests = []
    backend = Recorder([WAIT] * 7 + [DIRECT + "Guten Morgen.", DIRECT + " Weiter.", WAIT])
    options = ASRStreamOptions(protocol="explicit", enable_recovery=True)
    app = create_app(lambda: backend, options, audio_prompt_reminder=audio_prompt_reminder)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["action_protocol"] == "explicit" and health["gap_recovery"]
        with client.websocket_connect("/stream") as ws:
            ws.send_json({"type": "start", "sample_rate": 16000})
            assert ws.receive_json()["action_protocol"] == "explicit"
            events = []
            for i in range(1, 9):
                ws.send_bytes(np.full(16000, i, dtype="<i2").tobytes())
                events.append(ws.receive_json())
            assert [e.get("recovery", {}).get("status") for e in events] == [
                None, None, None, None, "wait", "wait", "accepted", None]
            assert [e["recovery"]["phase"] for e in events[4:7]] == ["initial", "sliding", "sliding"]
            assert len(requests) == 9
            for i, (messages, audios) in enumerate(requests[5:8], start=1):
                assert [m["role"] for m in messages] == ["system", "user"]
                assert len(audios) == 1
                np.testing.assert_array_equal(audios[0] * 32768, np.repeat(range(i, i + 5), 16000))
            messages, audios = requests[8]
            assert [m["content"] for m in messages if m["role"] == "assistant"] == [DIRECT + "Guten Morgen."]
            assert len(audios) == 2 and audios[0] is requests[7][1][0]
            assert "".join(e["display_text"] for e in events) == "Guten Morgen. Weiter."
            ws.send_json({"type": "end"})
            final = ws.receive_json()
            assert final["text"] == WAIT and final["display_text"] == "" and "recovery" not in final
            audio_content = "<audio>"
            if audio_prompt_reminder:
                audio_content += "\nTranscribe in the original language. Do not translate."
            assert len(requests) == 10
            for messages, audios in requests[:-1]:
                assert [m["content"] for m in messages if m["role"] == "user"] == [audio_content] * len(audios)
            assert [m["content"] for m in requests[-1][0] if m["role"] == "user"] == [audio_content] * 2 + [EOS]


def test_websocket_speaker_crossings_across_wait_and_within_one_reply():
    from fastapi.testclient import TestClient
    raw = DIRECT + SPK_CHANGE + "Yes." + SPK_CHANGE + "继续。"
    backend = ReplayBackend([DIRECT + "问题？", WAIT, raw, WAIT])
    options = ASRStreamOptions(enable_recovery=False)
    with TestClient(create_app(lambda: backend, options)) as client, client.websocket_connect("/stream") as ws:
        ws.send_json({"type": "start", "sample_rate": 16000})
        ready = ws.receive_json()
        assert (ready["protocol"], ready["action_protocol"], ready["chunk_seconds"]) == ("fourth", "speaker", 1)
        for _ in range(3):
            ws.send_bytes(bytes(32000))
            row = ws.receive_json()
        assert row["text"] == raw and row["display_text"] == "Yes.继续。"
        assert row["transcript_parts"] == [{"text": "Yes.", "speaker_change": True},
                                           {"text": "继续。", "speaker_change": True}]
        ws.send_json({"type": "end"})
        assert ws.receive_json()["transcript_parts"] == []


@pytest.mark.parametrize("retry_outcome", ["recovered", "gap"])
def test_wait_after_primary_truncation_restarts_from_subsequent_audio(retry_outcome):
    class Backend(ReplayBackend):
        def generate(self, messages, audios):
            if len(audios) == 1:
                fresh.append(audios[0])
            reply = next(self.replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

    cap = GenerationTruncated("fixture", 64, 30, 64, 1024)
    fresh = []
    model = Backend([DIRECT + "Start.", WAIT, cap, WAIT if retry_outcome == "recovered" else cap,
                     WAIT, WAIT, DIRECT + "Done."])
    session = WebStreamSession(model, ASRStreamOptions(enable_recovery=True, recovery_wait_turns=2))
    results = [session.step(np.full(16000, i / 10, dtype=np.float32)) for i in range(1, 6)]
    assert results[2]["truncation"]["status"] == retry_outcome
    assert all("recovery" not in r for r in results[:4])
    assert results[4]["recovery"]["start_turn"] == 4
    assert results[4]["display_text"] == "Done."
    np.testing.assert_allclose(fresh[-1], np.repeat([.4, .5], 16000))


def test_verification_inside_sliding_window_requires_enough_fresh_audio():
    backend = ReplayBackend([WAIT] * 7 + [DIRECT + "Ready."])
    session = WebStreamSession(backend, ASRStreamOptions(enable_recovery=True, recovery_wait_turns=3))
    pcm = np.zeros(16000, dtype=np.float32)
    for _ in range(3):
        row = session.step(pcm)
    assert row["recovery"]["status"] == "wait"
    session.verify_commit(2.1, verified=True)
    assert "recovery" not in session.step(pcm)
    assert "recovery" not in session.step(pcm)
    retry = session.step(pcm)
    assert retry["recovery"]["phase"] == "initial"
    assert retry["recovery"]["start_turn"] == 4 and retry["display_text"] == "Ready."


def test_vllm_reserves_slots_for_page_choices(monkeypatch):
    main = runpy.run_path(str(ROOT / "tools/serve_web.py"))["main"]
    monkeypatch.setitem(main.__globals__, "detect_model_protocol", lambda model: "plain")
    monkeypatch.setattr("omnicommit_asr.runtime.vllm_backend.VLLMBackend", lambda model, **kw: kw)
    calls = []
    def serve(parser, args, backend_factory, options, app_factory):
        calls.append((options.window_seconds, options.discard_seconds, args.max_window_seconds,
                      backend_factory()["max_audio_turns"]))
    monkeypatch.setitem(main.__globals__, "serve_web", serve)
    main(["--model", "checkpoint"])
    main(["--model", "checkpoint", "--window-seconds", "75", "--discard-seconds", "45",
          "--max-window-seconds", "150", "--chunk-ms", "1000"])
    assert calls == [(60, 50, 120, 120), (75, 45, 150, 150)]
    with pytest.raises(SystemExit):
        main(["--model", "checkpoint", "--max-window-seconds", "20"])


def test_sessions_negotiate_independent_windows_and_apply_them_during_wait():
    from fastapi.testclient import TestClient
    app = create_app(ReplayBackend, ASRStreamOptions(enable_recovery=False, chunk_seconds=1), max_sessions=2)
    with TestClient(app) as client, client.websocket_connect("/stream") as mic, client.websocket_connect("/stream") as system:
        defaults = client.get("/health")
        assert defaults.headers["cache-control"] == "no-store"
        assert (defaults.json()["window_seconds"], defaults.json()["discard_seconds"]) == (60, 50)
        for ws, kind, window, discard in ((mic, "microphone", 3, 2), (system, "system", 2, 1)):
            ws.send_json(dict(type="start", sample_rate=16000, source_kind=kind,
                              window_seconds=window, discard_seconds=discard))
            ready = ws.receive_json()
            assert (ready["window_seconds"], ready["discard_seconds"]) == (window, discard)
        for starts in [(0, 0), (0, 0), (0, 1), (2, 2)]:
            for ws, start in zip((mic, system), starts):
                ws.send_bytes(bytes(32000))
                row = ws.receive_json()
                assert row["window_start_seconds"] == start and row["action"] == "WAIT"
        system.send_json({"type": "end", "window_seconds": 3})
        assert system.receive_json()["type"] == "error"
        mic.send_json({"type": "end"})
        assert mic.receive_json()["event"] == "end_of_audio"


@pytest.mark.parametrize("window,discard", [(0, 1), (2, 3), (False, 1), (3, "1"), (20, 10), (.2, .1)])
def test_reject_invalid_or_over_capacity_window_before_decoding(window, discard):
    from fastapi.testclient import TestClient
    backend = ReplayBackend([])
    backend.max_audio_turns = 4
    opts = ASRStreamOptions(enable_recovery=False, chunk_seconds=1, window_seconds=4, discard_seconds=3)
    with TestClient(create_app(lambda: backend, opts)) as client, client.websocket_connect("/stream") as ws:
        assert client.get("/health").json()["max_window_seconds"] == 4
        ws.send_json(dict(type="start", sample_rate=16000, window_seconds=window, discard_seconds=discard))
        error = ws.receive_json()
        assert error["type"] == "error" and error["heard_seconds"] == 0
