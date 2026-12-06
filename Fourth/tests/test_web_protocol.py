"""Verify server startup negotiation and the exact wire transcript on recovery."""
from pathlib import Path
from types import SimpleNamespace
import json
import runpy
import sys

import numpy as np
import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))
from fourth_asr.runtime.streaming import ReplayBackend
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT, get_protocol
from fourth_asr.service_backend import read_export_protocol
from fourth_asr.service_session import FourthStreamOptions
from fourth_asr.service_web import create_app


@pytest.mark.parametrize("mode", ["explicit", "plain", "speaker"])
def test_cli_selects_checkpoint_protocol_before_model_load(tmp_path, monkeypatch, mode):
    inventory = tmp_path / "tokens.txt"
    inventory.write_text("\n".join(get_protocol(mode).tokens), encoding="utf8")
    tokens, metadata = read_export_protocol(inventory)
    (tmp_path / "omnicommit_tokens.json").write_text(json.dumps({**metadata, "tokens": tokens}))
    main = runpy.run_path(str(FOURTH / "tools/serve_web.py"))["main"]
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


def test_websocket_reviews_the_fifth_wait_and_releases_its_words_on_that_turn():
    from fastapi.testclient import TestClient

    packet = bytes(12800 * 2)
    backend = ReplayBackend([DIRECT + "你好。"] + [WAIT] * 5 + [DIRECT + " Guten Morgen.", WAIT, WAIT])
    app = create_app(lambda: backend, FourthStreamOptions(protocol="explicit", chunk_seconds=.8, enable_recovery=True))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["action_protocol"] == "explicit" and health["gap_recovery"]
        with client.websocket_connect("/stream") as ws:
            ws.send_json({"type": "start", "sample_rate": 16000})
            assert ws.receive_json()["action_protocol"] == "explicit"
            events = []
            for _ in range(7):
                ws.send_bytes(packet)
                events.append(ws.receive_json())
            assert all("recovery" not in e for e in events[:5])
            recovered = events[5]
            assert "primary_text" not in recovered and recovered["text"] == DIRECT + " Guten Morgen."
            assert recovered["recovery"]["status"] == "accepted"
            assert recovered["recovery"]["start_turn"] == 2 and recovered["recovery"]["end_turn"] == 6
            assert events[-1]["src"] == ""
            assert "".join(e["src"] for e in events) == "你好。 Guten Morgen."
            ws.send_json({"type": "end"})
            final = ws.receive_json()
            assert final["text"] == WAIT and final["display_text"] == "" and "recovery" not in final


def test_websocket_speaker_crossings_across_wait_and_within_one_reply():
    from fastapi.testclient import TestClient
    raw = DIRECT + SPK_CHANGE + "Yes." + SPK_CHANGE + "继续。"
    backend = ReplayBackend([DIRECT + "问题？", WAIT, raw, WAIT])
    options = FourthStreamOptions(enable_recovery=False)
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


def test_vllm_reserves_slots_for_page_choices(monkeypatch):
    main = runpy.run_path(str(FOURTH / "tools/serve_web.py"))["main"]
    monkeypatch.setitem(main.__globals__, "detect_model_protocol", lambda model: "plain")
    monkeypatch.setattr("fourth_asr.runtime.vllm_backend.VLLMBackend", lambda model, **kw: SimpleNamespace(
        max_audio_turns=kw["max_audio_turns"], llm=SimpleNamespace(shutdown=lambda: None)))
    calls = []
    def serve(parser, args, backend_factory, options, app_factory):
        backend = backend_factory()
        try:
            assert backend.scheduling_mode == "async_llm"
            assert backend.repeat_early_stop_count == 10
            calls.append((options.window_seconds, options.discard_seconds, args.max_window_seconds,
                          backend.max_audio_turns))
        finally:
            backend.close()
    monkeypatch.setitem(main.__globals__, "serve_web", serve)
    main(["--model", "checkpoint"])
    main(["--model", "checkpoint", "--window-seconds", "75", "--discard-seconds", "45",
          "--max-window-seconds", "150", "--chunk-ms", "1000"])
    assert calls == [(60, 50, 120, 120), (75, 45, 150, 150)]
    with pytest.raises(SystemExit):
        main(["--model", "checkpoint", "--max-window-seconds", "20"])


def test_sessions_negotiate_independent_windows_and_apply_them_during_wait():
    from fastapi.testclient import TestClient
    app = create_app(ReplayBackend, FourthStreamOptions(enable_recovery=False, chunk_seconds=1), max_sessions=2)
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
    opts = FourthStreamOptions(enable_recovery=False, chunk_seconds=1, window_seconds=4, discard_seconds=3)
    with TestClient(create_app(lambda: backend, opts)) as client, client.websocket_connect("/stream") as ws:
        assert client.get("/health").json()["max_window_seconds"] == 4
        ws.send_json(dict(type="start", sample_rate=16000, window_seconds=window, discard_seconds=discard))
        error = ws.receive_json()
        assert error["type"] == "error" and error["heard_seconds"] == 0
