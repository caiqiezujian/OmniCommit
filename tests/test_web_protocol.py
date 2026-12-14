"""Verify server startup negotiation and the exact wire transcript during long waits."""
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
    other = "explicit" if mode == "plain" else "plain"
    with pytest.raises(SystemExit):
        main(["--model", str(tmp_path), "--protocol", other])


def test_silent_audio_is_always_decoded_once_and_each_wait_stays_in_web_history():
    from fastapi.testclient import TestClient

    class Recorder(ReplayBackend):
        def generate(self, messages, audios):
            requests.append((messages, list(audios)))
            return super().generate(messages, audios)

    requests = []
    replies = [WAIT] * 7 + [DIRECT + SPK_CHANGE + "안녕하세요.", DIRECT + "  ",
                            DIRECT + SPK_CHANGE + " ", DIRECT + "Thank you.",
                            *([DIRECT + "我知道。"] * 3), DIRECT + "对，" * 10]
    backend = Recorder([*replies, WAIT])
    app = create_app(lambda: backend, ASRStreamOptions())
    with TestClient(app) as client, client.websocket_connect("/stream") as ws:
        assert client.get("/health").json()["decode_policy"] == "single_pass"
        ws.send_json({"type": "start", "sample_rate": 16000})
        assert ws.receive_json()["action_protocol"] == "speaker"
        expected = []
        for i, reply in enumerate(replies, 1):
            ws.send_bytes(bytes(32000))
            row = ws.receive_json()
            assert row["turn"] == len(requests) == i
            messages, audio = requests[-1]
            assert len(audio) == i and all(len(w) == 16000 for w in audio)
            assert [m["content"] for m in messages if m["role"] == "user"] == ["<audio>"] * i
            assert [m["content"] for m in messages if m["role"] == "assistant"] == expected
            expected.append(reply)
            assert row["text"] == reply
            assert not {"recovery", "silence_gate", "reply_normalization", "output_guard",
                        "speaker_delivery", "repetition", "src"}.intersection(row)
            if reply in (DIRECT + "  ", DIRECT + SPK_CHANGE + " "):
                assert row["protocol_error"] and row["action"] is None
                assert row["display_text"] == "" and row["transcript_parts"] == []
            else:
                assert row["action"] == ("WAIT" if reply == WAIT else "DIRECT")
                assert row["display_text"] == ("" if reply == WAIT else reply[len(DIRECT):].replace(SPK_CHANGE, ""))
        ws.send_json({"type": "end"})
        assert ws.receive_json()["text"] == WAIT
        assert len(requests) == len(replies) + 1 and requests[-1][0][-1]["content"] == EOS


def test_web_ignores_recovery_without_mutating_shared_settings():
    options = ASRStreamOptions(enable_recovery=True, recovery_wait_turns=1)
    web = WebStreamSession(ReplayBackend([WAIT, WAIT, DIRECT + "好的。"]), options)
    pcm = np.zeros(16000, dtype=np.float32)
    assert [web.step(pcm)["text"] for _ in range(3)] == [WAIT, WAIT, DIRECT + "好的。"]
    assert len(web.history) == 3 and all(len(t.audio) == 16000 for t in web.history)
    assert options.enable_recovery and options.recovery_wait_turns == 1


def test_web_length_limit_does_not_retry_or_consume_the_next_reply():
    calls = []

    class Capped(ReplayBackend):
        def generate(self, messages, audios):
            calls.append(len(audios))
            if len(calls) == 3:
                raise GenerationTruncated("vLLM", 64, 100, 64, 4352, candidate_text=DIRECT + "partial")
            return super().generate(messages, audios)

    web = WebStreamSession(Capped([DIRECT + "A", WAIT, DIRECT + "B"]))
    pcm = np.ones(16000, dtype=np.float32)
    first, second, gap, resumed = [web.step(pcm) for _ in range(4)]
    assert [first["text"], second["text"], gap["text"], resumed["text"]] == [DIRECT + "A", WAIT, "", DIRECT + "B"]
    assert gap["truncation"]["status"] == "gap" and gap["action"] is None
    assert gap["truncation"]["candidate_text"] == DIRECT + "partial"
    assert "retry" not in gap["truncation"] and calls == [1, 2, 3, 1]


def test_websocket_speaker_crossings_across_wait_and_within_one_reply():
    from fastapi.testclient import TestClient
    raw = DIRECT + SPK_CHANGE + "Yes." + SPK_CHANGE + "继续。"
    backend = ReplayBackend([DIRECT + "问题？", WAIT, raw, WAIT])
    options = ASRStreamOptions()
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
    app = create_app(ReplayBackend, ASRStreamOptions(chunk_seconds=1), max_sessions=2)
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
    opts = ASRStreamOptions(chunk_seconds=1, window_seconds=4, discard_seconds=3)
    with TestClient(create_app(lambda: backend, opts)) as client, client.websocket_connect("/stream") as ws:
        assert client.get("/health").json()["max_window_seconds"] == 4
        ws.send_json(dict(type="start", sample_rate=16000, window_seconds=window, discard_seconds=discard))
        error = ws.receive_json()
        assert error["type"] == "error" and error["heard_seconds"] == 0
