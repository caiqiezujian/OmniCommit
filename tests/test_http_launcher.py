"""Verify the HTTP entrypoint passes the real checkpoint and model limits into the shared runtime."""
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("protocol, extra, expected_budgets, expected_forced, expected_repeats", [
    ("speaker", [], (64, 4352), 64, 10),
    ("speaker", ["--no-speaker-delay"], (64, 4352), 64, 10),
    ("explicit", ["--max-new-tokens", "768", "--max-context-tokens", "4608", "--response-timeout-ms", "900",
                  "--event-log-mode", "detailed", "--repetition-turns", "4", "--idle-timeout-seconds", "600",
                  "--save-wait-audio", "--recovery-wait-seconds", "3",
                  "--no-speaker-delay", "--no-enforce-eager",
                  "--forced-max-new-tokens", "80", "--repeat-early-stop-count", "8"], (768, 4608), 80, 8),
    ("explicit", ["--max-new-tokens", "48", "--repeat-early-stop-count", "0", "--enforce-eager"], (48, 4352), 48, 0),
])
def test_http_launcher_uses_trained_protocol_and_sizes_model_for_batching(
        tmp_path, monkeypatch, protocol, extra, expected_budgets, expected_forced, expected_repeats):
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("fastapi")
    path = Path(__file__).resolve().parents[1] / "tools" / "serve_http.py"
    spec = importlib.util.spec_from_file_location("packet_http_launcher", path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    from omnicommit_asr import http_service, service_backend
    from omnicommit_asr.runtime import vllm_backend
    from omnicommit_asr.protocol import get_protocol

    inventory = tmp_path / "token.txt"
    inventory.write_text("\n".join(get_protocol(protocol).tokens) + "\n", encoding="utf-8")
    tokens, metadata = service_backend.read_export_protocol(inventory)
    ids = {token: i for i, token in enumerate(tokens, start=80)}
    manifest = {**metadata, "tokens": tokens, "token_ids": ids, "tokenizer_length": 80 + len(tokens)}
    (tmp_path / "omnicommit_tokens.json").write_text(json.dumps(manifest), encoding="utf-8")
    engine = Mock(side_effect=lambda *args, **kwargs: SimpleNamespace(
        llm=SimpleNamespace(errored=False, shutdown=Mock()), max_batch_size=6,
        max_new_tokens=kwargs["max_new_tokens"], max_audio_seconds=kwargs["max_audio_seconds"]))
    monkeypatch.setattr(vllm_backend, "VLLMBackend", engine)
    from omnicommit_asr.http_logging import request_event

    run = Mock(side_effect=lambda *a, **kw: request_event("test_event"))
    monkeypatch.setattr(uvicorn, "run", run)
    expected_audio_seconds = 24.0 if protocol == "speaker" and "--no-speaker-delay" not in extra else 8.0

    def inspect(factory, options, **limits):
        assert "idle_timeout_seconds" not in limits
        assert options.protocol == protocol and options.enable_recovery
        assert options.recovery_wait_seconds == (3 if "--recovery-wait-seconds" in extra else 5)
        assert limits["repetition_turns"] == (4 if "--repetition-turns" in extra else 3)
        assert limits["repeat_early_stop_count"] == expected_repeats
        assert options.chunk_seconds == 1 and options.context_policy == "window"
        assert (options.window_seconds, options.discard_seconds) == (60, 50)
        assert limits["max_in_flight"] == 8 and "response_timeout_ms" not in limits
        assert limits["event_log_mode"] == ("detailed" if "--event-log-mode" in extra else "readable")
        assert limits["save_wait_audio"] == ("--save-wait-audio" in extra)
        assert limits["speaker_delay_enabled"] == ("--no-speaker-delay" not in extra)
        assert limits["max_packet_seconds"] == 8.0
        adapter = factory()
        try:
            assert adapter.scheduling_mode == "async_llm" and adapter.max_batch_size == 6
            assert adapter.forced_max_new_tokens == expected_forced
            assert adapter.repeat_early_stop_count == expected_repeats
            assert adapter.max_audio_seconds == expected_audio_seconds
        finally:
            adapter.close()
        return "app"

    monkeypatch.setattr(http_service, "create_app", inspect)
    request_log = tmp_path / "logs" / "http.jsonl"
    launcher.main(["--model", str(tmp_path), "--batch-size", "6", "--recovery",
                   "--request-log", str(request_log), "--debug-dir", str(tmp_path / "events"), *extra])
    assert (engine.call_args.kwargs["max_new_tokens"], engine.call_args.kwargs["max_context_tokens"]) == expected_budgets
    assert Path(engine.call_args.args[0]) == tmp_path
    assert engine.call_args.kwargs["manifest_validator"] is service_backend.validate_manifest
    factory = engine.call_args.kwargs["engine_factory"]
    assert factory.func is vllm_backend.create_async_engine and factory.keywords["collect_request_metrics"] is True
    assert engine.call_args.kwargs["max_audio_turns"] == 60
    assert engine.call_args.kwargs["max_audio_seconds"] == expected_audio_seconds
    assert engine.call_args.kwargs["max_batch_size"] == 6
    assert engine.call_args.kwargs["enforce_eager"] is ("--no-enforce-eager" not in extra)
    run.assert_called_once_with("app", host="127.0.0.1", port=18892, workers=1)
    assert json.loads(request_log.read_text(encoding="utf-8"))["event"] == "test_event"


@pytest.mark.parametrize("enabled, max_packet_seconds, protocol, delay, expected_seconds", [
    (True, 8, "speaker", True, 24),
    (False, 8, "auto", True, 24),
    (True, 8, "speaker", False, 8),
    (False, 8, "plain", True, 8),
    (True, 3, "explicit", True, 8),
    (True, None, "speaker", True, 2.5),
    (False, None, "speaker", True, 0),
])
def test_backend_reserves_separate_web_and_http_audio_capacity(
        enabled, max_packet_seconds, protocol, delay, expected_seconds, monkeypatch):
    from omnicommit_asr import service_backend
    from omnicommit_asr.runtime import stream_cli

    monkeypatch.setattr(stream_cli, "build_backend", lambda args, **options: options)
    args = SimpleNamespace(chunk_seconds=.5, enable_recovery=enabled, recovery_wait_turns=5,
                           protocol=protocol, speaker_delay=delay)
    if max_packet_seconds is not None:
        args.max_packet_seconds = max_packet_seconds
    assert service_backend.build_backend(args).get("max_audio_item_seconds", 0) == expected_seconds


@pytest.fixture
def shell_launcher(tmp_path):
    if os.name == "nt":
        git = shutil.which("git")
        bash = Path(git).resolve().parents[1] / "bin" / "bash.exe" if git else None
    else:
        bash = shutil.which("bash")
    if not bash or not Path(bash).is_file():
        pytest.skip("Requires Bash or Git Bash")

    root = Path(__file__).resolve().parents[1]
    recipe = tmp_path / "repo with spaces"
    tools = recipe / "tools"
    tools.mkdir(parents=True)
    shutil.copy(root / "start_http.sh", recipe)
    (tools / "serve_http.py").write_text(
        "import json, os, sys\n"
        "print(json.dumps([os.getcwd(), os.getenv('CUDA_VISIBLE_DEVICES'), sys.argv[1:]]))\n",
        encoding="utf-8",
    )

    def run(*arguments, expected_code=0):
        script = (recipe / "start_http.sh").relative_to(tmp_path).as_posix()
        proc = subprocess.run(
            [str(bash), script, *arguments], cwd=tmp_path, capture_output=True, text=True,
            timeout=30, env={**os.environ, "PYTHON": Path(sys.executable).as_posix(),
                             "CUDA_VISIBLE_DEVICES": "2", "MSYS2_ARG_CONV_EXCL": "*"},
        )
        assert proc.returncode == expected_code, proc.stderr
        return proc.stderr if expected_code else proc.stdout

    return root, recipe, run


def test_foreground_loads_the_shipped_http_config(shell_launcher):
    root, recipe, run = shell_launcher
    shutil.copy(root / "http_config.sh", recipe)
    cwd, gpu, args = json.loads(run("--foreground"))
    assert Path(cwd) == recipe
    assert gpu == "6"
    assert args[args.index("--model") + 1].endswith("sft-checkpoint-2721")
    assert args[args.index("--port") + 1] == "18892"
    assert "--chunk-ms" not in args and "--speaker-delay-turns" not in args
    assert float(args[args.index("--max-packet-seconds") + 1]) == 8
    assert "--recovery" in args and "--no-recovery" not in args
    assert args.count("--no-enforce-eager") == 1 and "--enforce-eager" not in args
    assert args[args.index("--recovery-wait-seconds") + 1] == "5"
    assert "--speaker-delay" in args and "--no-speaker-delay" not in args
    assert args[args.index("--repetition-turns") + 1] == "3"
    assert args[args.index("--max-new-tokens") + 1] == "64"
    assert args[args.index("--forced-max-new-tokens") + 1] == "64"
    assert args[args.index("--repeat-early-stop-count") + 1] == "10"
    assert args[args.index("--debug-dir") + 1] == "logs/http-debug"
    assert args[args.index("--event-log-mode") + 1] == "readable"
    assert "--save-wait-audio" not in args


def test_enabling_audio_capture_in_the_shipped_http_config(shell_launcher):
    root, recipe, run = shell_launcher
    config = (root / "http_config.sh").read_bytes()
    config = config.replace(b"HTTP_EVENT_LOG_MODE=readable", b"HTTP_EVENT_LOG_MODE=detailed")
    config = config.replace(b"HTTP_SAVE_WAIT_AUDIO=false", b"HTTP_SAVE_WAIT_AUDIO=true")
    config = config.replace(b"HTTP_ENFORCE_EAGER=false", b"HTTP_ENFORCE_EAGER=true")
    config = config.replace(b"RECOVERY_ENABLED=true", b"RECOVERY_ENABLED=false")
    config = config.replace(b"RECOVERY_WAIT_SECONDS=5", b"RECOVERY_WAIT_SECONDS=3")
    config = config.replace(b"HTTP_SPEAKER_DELAY_ENABLED=true", b"HTTP_SPEAKER_DELAY_ENABLED=false")
    config = config.replace(b"REPETITION_TURNS=3", b"REPETITION_TURNS=4")
    config = config.replace(b"\nMAX_NEW_TOKENS=64", b"\nMAX_NEW_TOKENS=100")
    config = config.replace(b"FORCED_MAX_NEW_TOKENS=64", b"FORCED_MAX_NEW_TOKENS=40")
    config = config.replace(b"HTTP_REPEAT_EARLY_STOP_COUNT=10", b"HTTP_REPEAT_EARLY_STOP_COUNT=0")
    (recipe / "http_config.sh").write_bytes(config)
    _, _, args = json.loads(run("--foreground"))
    assert args[args.index("--event-log-mode") + 1] == "detailed"
    assert args.count("--save-wait-audio") == 1
    assert args.count("--enforce-eager") == 1 and "--no-enforce-eager" not in args
    assert "--no-recovery" in args and "--recovery" not in args
    assert args[args.index("--recovery-wait-seconds") + 1] == "3"
    assert "--no-speaker-delay" in args and "--speaker-delay" not in args
    assert args[args.index("--repetition-turns") + 1] == "4"
    assert args[args.index("--max-new-tokens") + 1] == "100"
    assert args[args.index("--forced-max-new-tokens") + 1] == "40"
    assert args[args.index("--repeat-early-stop-count") + 1] == "0"


def test_invalid_eager_setting_prevents_http_startup(shell_launcher):
    root, recipe, run = shell_launcher
    config = (root / "http_config.sh").read_bytes()
    (recipe / "http_config.sh").write_bytes(config.replace(b"HTTP_ENFORCE_EAGER=false", b"HTTP_ENFORCE_EAGER=typo"))
    assert "HTTP_ENFORCE_EAGER must be true or false" in run("--foreground", expected_code=2)


def test_editing_http_config_preserves_arguments_containing_spaces(shell_launcher):
    _, recipe, run = shell_launcher
    (recipe / "http_config.sh").write_bytes(
        b"CUDA_VISIBLE_DEVICES=3\nASR_MODEL='models/checkpoint with spaces'\n"
        b"HTTP_ARGS=(--host 127.0.0.1 --port 18899 --debug-dir 'event logs')\n"
    )
    cwd, gpu, args = json.loads(run("--foreground"))
    assert Path(cwd) == recipe
    assert gpu == "3"
    assert args == ["--model", "models/checkpoint with spaces", "--host", "127.0.0.1",
                    "--port", "18899", "--debug-dir", "event logs"]


def test_explicit_http_arguments_still_work_without_config(shell_launcher, tmp_path):
    _, _, run = shell_launcher
    cwd, gpu, args = json.loads(run("models/original path", "--port", "18899"))
    assert Path(cwd) == tmp_path
    assert gpu == "2"
    assert args == ["--model", "models/original path", "--host", "0.0.0.0", "--port", "18899"]


def test_no_arguments_return_while_http_server_is_running_and_append_both_streams(shell_launcher):
    root, recipe, run = shell_launcher
    shutil.copy(root / "http_config.sh", recipe)
    log = recipe / "logs/http-server.log"
    log.parent.mkdir()
    log.write_text("previous launch\n", encoding="utf-8")
    (recipe / "tools/serve_http.py").write_text(
        "from pathlib import Path\n"
        "import os, sys, time\n"
        "assert sys.stdin.read(1) == ''\n"
        "limit = time.monotonic() + 10\n"
        "while not Path('release').exists():\n"
        "    if time.monotonic() > limit: raise RuntimeError('launcher did not return')\n"
        "    time.sleep(.02)\n"
        "print('gpu=' + os.environ['CUDA_VISIBLE_DEVICES'])\n"
        "print('server stderr', file=sys.stderr)\n",
        encoding="utf-8",
    )
    try:
        notice = run()
    finally:
        (recipe / "release").touch()
    assert re.search(r"\bPID=[1-9][0-9]*\b", notice)
    assert "logs/http-server.log" in notice
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if log.read_text(encoding="utf-8").splitlines() == ["previous launch", "gpu=6", "server stderr"]:
            break
        time.sleep(.02)
    else:
        pytest.fail(log.read_text(encoding="utf-8"))
