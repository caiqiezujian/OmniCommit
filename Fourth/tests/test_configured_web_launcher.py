"""Exercise the actual Bash launcher with a Python stub in place of the GPU service."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

FOURTH = Path(__file__).resolve().parents[1]


@pytest.fixture
def launch(tmp_path):
    if os.name == "nt":
        git = shutil.which("git")
        bash = Path(git).resolve().parents[1] / "bin" / "bash.exe" if git else None
    else:
        bash = shutil.which("bash")
    if not bash or not Path(bash).is_file():
        pytest.skip("Requires Bash or Git Bash")

    recipe = tmp_path / "Fourth"
    tools = recipe / "tools"
    tools.mkdir(parents=True)
    shutil.copy(FOURTH / "start_server.sh", recipe)
    shutil.copy(FOURTH / "web_config.sh", recipe)
    (tools / "serve_web.py").write_text(
        "import json, os, sys\nprint(json.dumps([os.getenv('CUDA_VISIBLE_DEVICES'), sys.argv[1:]]))\n",
        encoding="utf-8",
    )

    def run(args=(), config_path=None):
        if config_path is not None:
            config = (FOURTH / "web_config.sh").read_text(encoding="utf-8")
            config = config.replace("SILERO_VAD_MODEL=''", f"SILERO_VAD_MODEL='{config_path}'")
            (recipe / "web_config.sh").write_bytes(config.encode("utf-8"))
        return subprocess.run(
            [str(bash), "Fourth/start_server.sh", *args], cwd=tmp_path, capture_output=True,
            text=True, timeout=30, env={**os.environ, "PYTHON": Path(sys.executable).as_posix(),
            "CUDA_VISIBLE_DEVICES": "2", "MSYS2_ARG_CONV_EXCL": "*"},
        )

    return recipe, run


@pytest.mark.parametrize("gate", [True, False])
def test_no_args_read_config_and_only_pass_silero_when_enabled(launch, gate):
    recipe, run = launch
    model = "weights with spaces/silero.onnx"
    if gate:
        (recipe / model).parent.mkdir()
        (recipe / model).touch()
    proc = run(config_path=model if gate else None)
    assert proc.returncode == 0, proc.stderr
    gpu, args = json.loads(proc.stdout)
    assert gpu == "6"
    assert args[args.index("--model") + 1].endswith("sft-checkpoint-2721")
    assert args[args.index("--port") + 1] == "18895"
    assert args[args.index("--https-host") + 1] == "10.185.1.71"
    assert "--recovery" in args and "--no-recovery" not in args
    assert args[args.index("--recovery-wait-turns") + 1] == "5"
    assert args[args.index("--recovery-mode") + 1] == "merged_audio"
    assert args[args.index("--max-new-tokens") + 1] == "64"
    assert args[args.index("--forced-max-new-tokens") + 1] == "64"
    assert args[args.index("--repetition-turns") + 1] == "3"
    assert args[args.index("--repeat-early-stop-count") + 1] == "10"
    assert "--speaker-delay" in args and args[args.index("--speaker-delay-turns") + 1] == "2"
    assert "--moss-model-dir" not in args
    assert "--nemotron-model-dir" not in args
    assert args[args.index("--debug-dir") + 1] == "logs/web-debug"
    assert args[args.index("--event-log-mode") + 1] == "readable" and "--save-wait-audio" not in args
    if gate:
        assert args[args.index("--silero-vad-model") + 1] == model
        assert float(args[args.index("--silero-quiet-threshold") + 1]) == 0.10
    else:
        assert "--silero-vad-model" not in args and "--silero-quiet-threshold" not in args


def test_requested_missing_vad_reports_editable_setting(launch):
    _, run = launch
    proc = run(config_path="missing.onnx")
    assert proc.returncode == 2 and "missing.onnx" in proc.stderr
    assert "Fourth/web_config.sh" in proc.stderr


def test_recovery_config_can_disable_or_change_wait_threshold(launch):
    recipe, run = launch
    config = recipe / "web_config.sh"
    config.write_bytes(config.read_bytes().replace(b"RECOVERY_ENABLED=true", b"RECOVERY_ENABLED=false")
                       .replace(b"RECOVERY_WAIT_TURNS=5", b"RECOVERY_WAIT_TURNS=3"))
    proc = run()
    assert proc.returncode == 0, proc.stderr
    _, args = json.loads(proc.stdout)
    assert "--no-recovery" in args and "--recovery" not in args
    assert args[args.index("--recovery-wait-turns") + 1] == "3"


def test_explicit_launch_bypasses_config_and_preserves_gpu(launch):
    _, run = launch
    proc = run(["my model", "--port", "8001"])
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == ["2", ["--model", "my model", "--host", "0.0.0.0",
                                            "--port", "8001"]]


def test_moss_worker_gpu_and_interpreter_are_separate_from_fourth(launch):
    recipe, run = launch
    config = recipe / "web_config.sh"
    data = config.read_bytes()
    for key, value in ((b"MOSS_MODEL_DIR", b"/weights/current moss"), (b"MOSS_PYTHON", b"/venv moss/bin/python"),
                       (b"MOSS_CUDA_VISIBLE_DEVICES", b"1")):
        data = data.replace(key + b"=''", key + b"='" + value + b"'")
    config.write_bytes(data.replace(b"MOSS_DEVICE=cpu", b"MOSS_DEVICE=cuda:0"))
    proc = run()
    assert proc.returncode == 0, proc.stderr
    gpu, args = json.loads(proc.stdout)
    assert gpu == "6"
    for flag, value in (("--moss-model-dir", "/weights/current moss"), ("--moss-python", "/venv moss/bin/python"),
                        ("--moss-device", "cuda:0"), ("--moss-cuda-visible-devices", "1")):
        assert args[args.index(flag) + 1] == value


def test_nemotron_model_selects_one_worker_and_preserves_asr_gpu(launch):
    recipe, run = launch
    config = recipe / "web_config.sh"
    config.write_bytes(config.read_bytes()
                       .replace(b"NEMOTRON_MODEL_DIR=''", b"NEMOTRON_MODEL_DIR='/weights/NVIDIA speakers'")
                       .replace(b"NEMOTRON_CUDA_VISIBLE_DEVICES=''", b"NEMOTRON_CUDA_VISIBLE_DEVICES=2")
                       .replace(b"MOSS_MODEL_DIR=''", b"MOSS_MODEL_DIR='/weights/old moss'"))
    proc = run()
    assert proc.returncode == 0, proc.stderr
    gpu, args = json.loads(proc.stdout)
    assert gpu == "6" and "--moss-model-dir" not in args
    for key, expected in (("model-dir", "/weights/NVIDIA speakers"), ("device", "cuda:0"),
                          ("python", "/data/yb/venvs/nemotron-diarize/bin/python"), ("cuda-visible-devices", "2")):
        assert args[args.index("--nemotron-" + key) + 1] == expected
