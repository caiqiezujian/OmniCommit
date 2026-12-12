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


def test_no_args_read_config_for_direct_decoding(launch):
    _, run = launch
    proc = run()
    assert proc.returncode == 0, proc.stderr
    gpu, args = json.loads(proc.stdout)
    assert gpu == "6"
    assert args[args.index("--model") + 1].endswith("sft-checkpoint-2721")
    assert args[args.index("--port") + 1] == "18895"
    assert args[args.index("--https-host") + 1] == "10.185.1.71"
    assert args[args.index("--chunk-ms") + 1] == "1000"
    assert not any(word in arg for arg in args for word in ("silero", "recovery", "audio-prompt-reminder"))


def test_explicit_launch_bypasses_config_and_preserves_gpu(launch):
    _, run = launch
    proc = run(["my model", "--port", "8001"])
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == ["2", ["--model", "my model", "--host", "0.0.0.0",
                                            "--port", "8001"]]
