"""Exercise Web startup and the HTTP engine contract without GPU dependencies."""
import asyncio
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omnicommit_asr.runtime import vllm_backend
from omnicommit_asr.web_settings import parse_web_settings


@pytest.mark.parametrize("extra, expected_seconds, expected_slots", [
    ([], 24, 60),
    (["--no-speaker-delay", "--max-window-seconds", "90"], 8, 90),
])
def test_http_web_lifespan_owns_one_async_worker(monkeypatch, extra, expected_seconds, expected_slots):
    from fastapi.testclient import TestClient
    import uvicorn

    run = runpy.run_path(str(ROOT / "tools/serve_web.py"))["main"]
    monkeypatch.setitem(run.__globals__, "detect_model_protocol", lambda model: "speaker")
    shutdown = Mock()

    def create_engine(model, **kwargs):
        # Building outside the dedicated AsyncLLM loop would break the real engine.
        assert asyncio.get_running_loop().is_running()
        return SimpleNamespace(llm=SimpleNamespace(errored=False, shutdown=shutdown), **kwargs)

    engine = Mock(side_effect=create_engine)
    monkeypatch.setattr(vllm_backend, "VLLMBackend", engine)

    def check_server(app, **uvicorn_args):
        assert uvicorn_args["ws_max_size"] >= 8 * 32000
        engine.assert_not_called()
        with TestClient(app) as client:
            engine.assert_called_once()
            health = client.get("/health").json()
            assert health["ready"] and health["decode_policy"] == "http"
            assert health["scheduling_mode"] == "async_llm" and not health["enforce_eager"]
            assert health["native_prefix_caching"] and health["native_mm_processor_cache"]
            assert health["max_sessions"] == 3 and health["max_batch_size"] == 4
            assert health["max_new_tokens"] == health["forced_max_new_tokens"] == 48
            assert health["chunk_seconds"] == 3 and health["max_packet_seconds"] == 8
            assert health["max_window_seconds"] == expected_slots
            assert health["gap_recovery"] and health["recovery_wait_seconds"] == 5
            assert health["speaker_delay_enabled"] is ("--no-speaker-delay" not in extra)
            assert health["repetition_turns"] == 3 and health["repeat_early_stop_count"] == 10
            shutdown.assert_not_called()
        shutdown.assert_called_once_with()

    monkeypatch.setattr(uvicorn, "run", check_server)
    run(["--model", "model", "--decode-policy", "http", "--chunk-ms", "3000",
         "--max-sessions", "3", "--max-new-tokens", "48", *extra])
    kwargs = engine.call_args.kwargs
    assert kwargs["max_audio_seconds"] == expected_seconds
    assert kwargs["max_audio_turns"] == expected_slots
    assert kwargs["engine_factory"].func is vllm_backend.create_async_engine
    assert kwargs["engine_factory"].keywords["collect_request_metrics"] is True


@pytest.mark.parametrize("protocol", ["speaker", "explicit", "plain"])
def test_web_http_slots_independent_of_browser_cadence(protocol):
    _, args, options = parse_web_settings([
        "--decode-policy", "http", "--backend", "replay", "--protocol", protocol,
        "--chunk-ms", "1325", "--recovery-wait-seconds", "3", "--repetition-turns", "4",
        "--repeat-early-stop-count", "0", "--enforce-eager", "--no-prefix-caching"])
    assert args.chunk_seconds == options.chunk_seconds == 1
    assert args.packet_seconds == 1.325
    assert args.enforce_eager and not args.enable_prefix_caching
    assert args.repetition_turns == 4 and args.repeat_early_stop_count == 0
    assert options.recovery_wait_seconds == 3 and options.enable_recovery is (protocol != "plain")


@pytest.mark.parametrize("bad", [
    ["--max-packet-seconds", "8.01"], ["--max-packet-seconds", "1.1234"],
    ["--chunk-ms", "999"], ["--chunk-ms", "8001"],
    ["--chunk-ms", "3000", "--max-packet-seconds", "2"],
    ["--chunk-ms", "3000", "--window-seconds", "2", "--discard-seconds", "1"],
    ["--recovery-wait-seconds", "9"], ["--repetition-turns", "1"],
    ["--repeat-early-stop-count", "1"], ["--forced-max-new-tokens", "0"],
    ["--batch-size", "0"], ["--batch-wait-ms", "nan"],
])
def test_http_web_rejects_invalid_settings_before_loading_a_model(bad):
    with pytest.raises(SystemExit):
        parse_web_settings(["--decode-policy", "http", "--backend", "replay", *bad])
