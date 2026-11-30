"""Run both missing-transcript entry points through the Web file decoder."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import shutil
import sys
import wave

import pytest


TOOLS = Path(__file__).resolve().parents[1] / "tools"
FIELD = "our_prediction"


def load_tool(name, monkeypatch):
    spec = spec_from_file_location(name, TOOLS / (name + ".py"))
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def make_wav(directory, name, sample):
    directory.mkdir(exist_ok=True, parents=True)
    with wave.open(str(directory / name), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(sample.to_bytes(2, "little", signed=True) * 8000)


@pytest.fixture
def web_cli(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg"):
        pytest.skip("Web file evaluation requires FFmpeg")
    original = load_tool("transcribe_manifests", monkeypatch)
    from fourth_asr.protocol import DIRECT, EOS, WAIT

    monkeypatch.setattr(original, "LANGUAGES", ["de"])
    config = tmp_path / "web_config.sh"
    config.write_bytes(b"ASR_MODEL=local-replay\nCUDA_VISIBLE_DEVICES=0\nSILERO_VAD_MODEL=''\n"
                       b"WEB_ARGS=(--backend replay --protocol speaker --recovery)\n")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr("fourth_asr.recovery.check_recovery_dependencies",
                        lambda: pytest.fail("Manifest evaluation requested recovery dependencies"))
    loads, audio_samples, end_turns = [], [], []

    class Replay:
        def generate(self, messages, audios):
            assert len(audios) == 1  # Every recording is exactly one nonempty audio turn.
            sample = round(float(audios[0][0]) * 32768)
            if messages[-1]["content"] == EOS:
                end_turns.append(sample)
                return {"text": WAIT}
            assert messages[-1] == {"role": "user", "content": "<audio>"}
            audio_samples.append(sample)
            return {"text": DIRECT + f"Transcribed {sample}"}

    def make_backend(args):
        assert not args.enable_recovery
        loads.append(args.model)
        return Replay()

    monkeypatch.setattr("fourth_asr.web_eval_settings.build_backend", make_backend)
    argv = ["--root", str(tmp_path), "--field", FIELD, "--web-config", str(config)]
    return original, argv, loads, audio_samples, end_turns


@pytest.mark.parametrize("dedicated,extension", [(True, "jsonl"), (False, "json")],
                         ids=["missing-only-script", "original-fill-missing-option"])
def test_fill_four_of_one_hundred_then_no_model_load(tmp_path, monkeypatch, web_cli, dedicated, extension):
    original, argv, loads, audio_samples, end_turns = web_cli
    if dedicated:
        entry = load_tool("transcribe_missing_manifests", monkeypatch)
    else:
        entry = original
        argv.append("--fill-missing")

    directory = tmp_path / "de"
    rows = [{"audio": f"recording_{i}.wav", "id": i, "text": f"Reference {i}",
             FIELD: f"  Existing {i}  "} for i in range(100)]
    selected = [0, 27, 62, 99]
    del rows[0][FIELD]
    rows[27][FIELD], rows[62][FIELD], rows[99][FIELD] = "", "  \t\n ", None
    expected = [dict(row) for row in rows]
    # No WAV exists for the 96 completed rows. Even attempting to open one
    # would make the run fail. Different PCM values verify output-to-row matching.
    for i in selected:
        sample = 1000 + i
        make_wav(directory / "splited_audios", rows[i]["audio"], sample)
        expected[i][FIELD] = f"Transcribed {sample}"
    manifest = directory / ("splited_manifest." + extension)
    if extension == "json":
        manifest.write_text(json.dumps(rows), encoding="utf-8")
    else:
        manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    assert entry.main(argv) == 0
    result = manifest.read_text(encoding="utf-8")
    actual = json.loads(result) if extension == "json" else [json.loads(line) for line in result.splitlines()]
    assert actual == expected
    decoded = [1000 + i for i in selected]
    assert audio_samples == end_turns == decoded
    assert len(loads) == 1

    saved = manifest.read_bytes()
    assert entry.main(argv) == 0
    assert manifest.read_bytes() == saved
    assert audio_samples == end_turns == decoded
    assert len(loads) == 1


def test_original_cli_overwrites_by_default_and_still_supports_resume(tmp_path, web_cli):
    entry, argv, loads, audio_samples, end_turns = web_cli
    directory = tmp_path / "de"
    make_wav(directory / "splited_audios", "one.wav", 1200)
    manifest = directory / "splited_manifest.json"
    row = {"audio": "one.wav", FIELD: "Existing"}
    manifest.write_text(json.dumps([row]), encoding="utf-8")

    assert entry.main([*argv, "--resume"]) == 0
    assert json.loads(manifest.read_text(encoding="utf-8")) == [row]
    assert loads == audio_samples == end_turns == []
    assert entry.main(argv) == 0
    assert json.loads(manifest.read_text(encoding="utf-8")) == [{**row, FIELD: "Transcribed 1200"}]
    assert audio_samples == end_turns == [1200]
    assert len(loads) == 1
