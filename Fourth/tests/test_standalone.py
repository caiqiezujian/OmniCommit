"""Exercise the published entry points with only a copy of Fourth installed."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
import wave

import pytest


FOURTH = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def deployed(tmp_path_factory):
    package = tmp_path_factory.mktemp("isolated") / "streaming asr"
    package.mkdir()
    for name in ("Data-Scripts", "SFT-Scripts", "fourth_asr", "tools", "web"):
        shutil.copytree(FOURTH / name, package / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("requirements-data.txt", "requirements-web.txt", "start_server.sh"):
        shutil.copy(FOURTH / name, package / name)
    return package


def python(*args, cwd, pythonpath=""):
    # Avoid inheriting the developer checkout on PYTHONPATH. Keep the normal
    # script-directory import behavior of "python tools/serve_web.py", etc.
    env = {**os.environ, "PYTHONPATH": str(pythonpath), "PYTHONUTF8": "1"}
    result = subprocess.run([sys.executable, "-s", *map(str, args)], cwd=cwd, env=env,
                            capture_output=True, text=True, encoding="utf-8", errors="replace",
                            timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.mark.parametrize("registry,qwen_module", [("swift/llm/template", "template"), ("swift/template", "templates")])
def test_recast_then_decode_fourth_training_row(deployed, tmp_path, registry, qwen_module):
    audio = tmp_path / "switch.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(2 * 16000 * 2))
    spans = ["<zh><spk1>你好。", "<en><spk2>Hello."]
    row = {
        "audios": [audio.name],
        "messages": [{"role": "assistant", "content": "".join(spans)}],
        "output": {"segments": [{"source_text": s} for s in spans]},
        "timestamps": [{"start_ms": 0, "end_ms": 1150}, {"start_ms": 1150, "end_ms": 2000}],
    }
    (tmp_path / "input.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    python(deployed / "Data-Scripts/build_sft.py", "input.jsonl", "--chunk-ms", 1000,
           "--output-dir", "data", cwd=tmp_path)
    train = tmp_path / "data/train.1000ms.jsonl"
    # Exercise Fourth's real --framework preflight without installing Megatron
    # or loading weights. Supply only the SWIFT registry API the plugin calls.
    swift = tmp_path / registry
    modules = swift / qwen_module
    modules.mkdir(parents=True)
    for package in [modules, *modules.parents]:
        if package == tmp_path:
            break
        (package / "__init__.py").touch()
    (swift / "register.py").write_text(
        "from types import SimpleNamespace\n"
        "TEMPLATE_MAPPING = {'qwen3_omni': SimpleNamespace()}\n"
        "def register_template(meta):\n    TEMPLATE_MAPPING[meta.template_type] = meta\n",
        encoding="utf-8")
    (modules / "qwen.py").write_text(
        "class Qwen3OmniTemplate:\n    def _preprocess_inputs(self, inputs):\n        return inputs\n",
        encoding="utf-8")
    checker = deployed / "SFT-Scripts/check_sft.py"
    result = json.loads(python(checker, train, "--decode", "--framework", cwd=tmp_path, pythonpath=tmp_path))
    assert result["checked_rows"] == 1 and result["decoded"] and result["framework_checked"]
    row = json.loads(train.read_text(encoding="utf-8"))
    old_prompt = ("Transcribe new speech. Use <|DIRECT|> for text, <|WAIT|> to wait, "
                  "and insert <|SPK_CHANGE|> when the speaker changes. Use digits for numbers.")
    prompt = old_prompt + " Transcribe in the original language. Do not translate."
    assert row["messages"][0] == {"role": "system", "content": prompt}
    assert [msg["content"] for msg in row["messages"] if msg["role"] == "assistant"] == [
        "<|WAIT|>", "<|DIRECT|>你好。<|SPK_CHANGE|>Hello.", "<|WAIT|>",
    ]
    verbatim = old_prompt.replace("Use digits for numbers.", "Preserve spoken numbers.")
    custom = old_prompt + " Keep the timestamps."
    probe = textwrap.dedent("""\
        import json, sys
        from types import SimpleNamespace
        sys.path.insert(0, sys.argv[1])
        from omnicommit_fourth_sft_plugin import OmniCommitQwen3OmniTemplate
        template = OmniCommitQwen3OmniTemplate()
        print(json.dumps([
            template._preprocess_inputs(SimpleNamespace(system=text, audios=[])).system
            for text in sys.argv[2:]
        ]))
    """)
    seen = python("-c", probe, deployed / "SFT-Scripts", old_prompt, prompt, verbatim, custom,
                  cwd=tmp_path, pythonpath=tmp_path)
    assert json.loads(seen) == [old_prompt, prompt, verbatim, custom]
    row["messages"][0]["content"] = old_prompt
    train.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert json.loads(python(checker, train, cwd=tmp_path))["checked_rows"] == 1


@pytest.mark.parametrize("script,option", [
    ("audit_encoded_lengths.py", "--max-length"),
    ("merge_lora.py", "--check-only"),
])
def test_model_tool_entrypoints_import_without_parent_checkout(deployed, tmp_path, script, option):
    assert option in python(deployed / "SFT-Scripts" / script, "--help", cwd=tmp_path)


def test_web_from_standalone_cli(deployed, tmp_path):
    pytest.importorskip("httpx")
    replies = tmp_path / "replies.json"
    replies.write_text(json.dumps(["<|DIRECT|>Hello.", "<|WAIT|>"]), encoding="utf-8")
    probe = textwrap.dedent("""\
        import runpy
        import sys
        from unittest.mock import patch
        from fastapi.testclient import TestClient

        def visit(app, **kwargs):
            with TestClient(app) as client:
                assert client.get("/health").json()["action_protocol"] == "speaker"
                page = client.get("/")
                assert page.status_code == 200
                assert "no-store" in page.headers["cache-control"]
                bundle = "/web/meeting-v2/"
                canonical = bundle + "index.html"
                current = client.get(canonical)
                assert current.status_code == 200 and current.content == page.content
                for asset in ("style.css", "app.js", "log-archive.js", "turn-log.js"):
                    url = bundle + asset
                    assert url in page.text and client.get(url).status_code == 200
                capture = bundle + "capture.js"
                assert capture in client.get(bundle + "app.js").text
                assert client.get(capture).status_code == 200

                # An already running static server still serves web/index.html;
                # a cached old HTML document still asks for /web/app.js.
                landing = client.get("/web/index.html")
                assert landing.status_code == 200 and 'http-equiv="refresh"' in landing.text
                assert canonical in landing.text
                legacy_app = client.get("/web/app.js")
                assert legacy_app.status_code == 200
                assert f'location.replace("{canonical}")' in legacy_app.text
                with client.websocket_connect("/stream") as ws:
                    ws.send_json({"type": "start", "sample_rate": 16000, "source_kind": "microphone"})
                    assert ws.receive_json()["protocol"] == "fourth"
                    ws.send_bytes(bytes(32000))
                    assert ws.receive_json()["text"] == "<|DIRECT|>Hello."
                    ws.send_json({"type": "end"})
                    assert ws.receive_json()["text"] == "<|WAIT|>"

        sys.argv = sys.argv[1:]
        with patch("uvicorn.run", side_effect=visit) as run:
            runpy.run_path(sys.argv[0], run_name="__main__")
            run.assert_called_once()
    """)
    python("-c", probe, deployed / "tools/serve_web.py", "--backend", "replay", "--replies", replies,
           "--no-recovery", "--chunk-ms", 1000, cwd=tmp_path)


def test_requirements_only_include_deployed_files(deployed):
    for requirements in deployed.rglob("requirements*.txt"):
        for line in requirements.read_text(encoding="utf-8").splitlines():
            if line.startswith("-r "):
                path = (requirements.parent / line[3:].strip()).resolve()
                assert deployed in path.parents and path.is_file(), (requirements, path)
