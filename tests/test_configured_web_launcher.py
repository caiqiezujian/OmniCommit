"""Exercise the actual Bash launcher with a Python stub in place of the GPU service."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def launch(tmp_path):
    if os.name == "nt":
        git = shutil.which("git")
        bash = Path(git).resolve().parents[1] / "bin" / "bash.exe" if git else None
    else:
        bash = shutil.which("bash")
    if not bash or not Path(bash).is_file():
        pytest.skip("Requires Bash or Git Bash")

    recipe = tmp_path / "service"
    tools = recipe / "tools"
    tools.mkdir(parents=True)
    shutil.copy(ROOT / "start_server.sh", recipe)
    shutil.copy(ROOT / "web_config.sh", recipe)
    (tools / "serve_web.py").write_text(
        "import json, os, sys\nprint(json.dumps([os.getenv('CUDA_VISIBLE_DEVICES'), sys.argv[1:]]))\n",
        encoding="utf-8",
    )

    def run(args=()):
        return subprocess.run(
            [str(bash), "service/start_server.sh", *args], cwd=tmp_path, capture_output=True,
            text=True, timeout=30, env={**os.environ, "PYTHON": Path(sys.executable).as_posix(),
            "CUDA_VISIBLE_DEVICES": "2", "MSYS2_ARG_CONV_EXCL": "*"},
        )

    return recipe, run


def test_no_args_use_single_pass_with_web_network_settings(launch):
    _, run = launch
    proc = run()
    assert proc.returncode == 0, proc.stderr
    gpu, args = json.loads(proc.stdout)
    assert gpu == "6"
    assert args[args.index("--model") + 1].endswith("sft-checkpoint-2721")
    assert args[args.index("--port") + 1] == "18895"
    assert args[args.index("--https-host") + 1] == "10.185.1.71"
    assert args[args.index("--chunk-ms") + 1] == "1000"
    assert args[args.index("--cert-dir") + 1] == "/data06/yb/Code/OmniCommit/certs"
    assert not any(word in arg for arg in args for word in ("silero", "audio-prompt-reminder"))
    from omnicommit_asr.web_settings import parse_web_settings
    _, settings, options = parse_web_settings(args, protocol_detector=lambda _: "speaker")
    assert settings.decode_policy == "single_pass" and settings.max_sessions == 1
    assert not options.enable_recovery and options.protocol == "speaker"
    assert not any(hasattr(settings, key) for key in (
        "speaker_delay", "repetition_turns", "repeat_early_stop_count",
        "forced_max_new_tokens", "max_batch_size", "max_packet_seconds"))
    assert settings.max_new_tokens == 64
    assert settings.enable_prefix_caching and not settings.enforce_eager
    assert (options.window_seconds, options.discard_seconds) == (60, 50)
    assert settings.web_log_dir == Path("logs/web-debug") and not settings.save_audio
    assert (settings.max_chunk_ms, settings.token_logprobs) == (8000, 3)
    assert options.chunk_seconds == settings.packet_seconds == 1


@pytest.mark.parametrize("policy", ["http", "single_pass"])
def test_web_config_can_toggle_policy_and_its_features(launch, policy):
    recipe, run = launch
    config = recipe / "web_config.sh"
    updated = (config.read_text(encoding="utf-8")
               .replace("WEB_DECODE_POLICY=single_pass", f"WEB_DECODE_POLICY={policy}")
               .replace("WEB_SPEAKER_DELAY_ENABLED=true", "WEB_SPEAKER_DELAY_ENABLED=false")
               .replace("WEB_ENFORCE_EAGER=false", "WEB_ENFORCE_EAGER=true")
               .replace("RECOVERY_ENABLED=true", "RECOVERY_ENABLED=false")
               .replace("--max-sessions 1", "--max-sessions 4"))
    config.write_bytes(updated.encode("utf-8"))
    proc = run()
    assert proc.returncode == 0, proc.stderr
    _, argv = json.loads(proc.stdout)
    from omnicommit_asr.web_settings import parse_web_settings
    _, settings, options = parse_web_settings(argv, protocol_detector=lambda _: "speaker")
    assert settings.decode_policy == policy and settings.max_sessions == 4
    assert not options.enable_recovery and settings.enforce_eager
    assert settings.max_new_tokens == 64
    if policy == "http":
        assert not settings.speaker_delay and settings.max_packet_seconds == 8
        assert settings.repetition_turns == 3 and settings.repeat_early_stop_count == 10
    else:
        assert not hasattr(settings, "max_packet_seconds")


def test_explicit_launch_bypasses_config_and_preserves_gpu(launch):
    _, run = launch
    proc = run(["my model", "--port", "8001"])
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == ["2", ["--model", "my model", "--host", "0.0.0.0",
                                            "--port", "8001"]]
