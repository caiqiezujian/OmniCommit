import json
from pathlib import Path
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr import moss_runner
from tools import moss_worker


@pytest.fixture
def fake_worker(tmp_path, monkeypatch):
    script = tmp_path / "fake_worker.py"
    script.write_text("""
import json, os, pathlib, struct, sys, time
root, device = pathlib.Path(sys.argv[1]), sys.argv[2]
count = 0
while header := sys.stdin.buffer.read(4):
    size, = struct.unpack('<I', header)
    raw = sys.stdin.buffer.read(size)
    if not size:
        print(json.dumps({'runtime': {'device': device}}), flush=True)
        continue
    count += 1
    (root/'received').write_text(str(count))
    if (root/'hang').exists():
        time.sleep(60)
    if (root/'bad').exists():
        print('corrupt reply', flush=True)
        continue
    label = device + '-' + os.environ['CUDA_VISIBLE_DEVICES']
    print(json.dumps({'segments':[dict(start=0, end=len(raw)/64000, speaker=label)]}), flush=True)
""", encoding="utf-8")
    monkeypatch.setattr(moss_runner, "WORKER", script)
    return tmp_path


def test_persistent_worker_sends_pcm_and_only_overrides_child_gpu(fake_worker, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    runner = moss_runner.MossRunner(fake_worker, device="cuda:0", cuda_visible_devices="3")
    try:
        assert runner.prepare() == {"device": "cuda:0"}
        for count in (1, 2):
            segments = runner(np.zeros(32000, dtype=np.float32))
            assert segments == [{"start": 0, "end": 2, "speaker": "cuda:0-3"}]
            assert (fake_worker / "received").read_text() == str(count)
        assert moss_runner.os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    finally:
        runner.close()
    with pytest.raises(RuntimeError, match="closed"):
        runner(np.zeros(2))


def test_worker_timeout_and_restart(fake_worker):
    (fake_worker / "hang").touch()
    runner = moss_runner.MossRunner(fake_worker, cuda_visible_devices="2", timeout_seconds=.25)
    try:
        with pytest.raises(TimeoutError):
            runner(np.zeros(16000))
        (fake_worker / "hang").unlink()
        (fake_worker / "bad").touch()
        runner.timeout_seconds = 10
        with pytest.raises(json.JSONDecodeError):
            runner(np.zeros(16000))
        (fake_worker / "bad").unlink()
        assert runner(np.ones(16000))[0]["speaker"] == "cpu-2"
    finally:
        runner.close()


def test_close_interrupts_ongoing_inference(fake_worker):
    (fake_worker / "hang").touch()
    runner = moss_runner.MossRunner(fake_worker)
    errors = []

    def infer():
        try:
            runner(np.zeros(16000))
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=infer)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while not (fake_worker / "received").exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert (fake_worker / "received").exists()
        runner.close()
        thread.join(5)
        assert not thread.is_alive() and errors
    finally:
        runner.close()


def test_official_processor_and_parser_contract_for_in_memory_audio(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    upstream = ModuleType("moss_transcribe_diarize")
    upstream.parse_transcript = Mock(return_value=[
        SimpleNamespace(start=0., end=.75, speaker="S01", text="private text"),
        SimpleNamespace(start=.75, end=2., speaker="S02", text="other private text"),
    ])
    helpers = ModuleType("moss_transcribe_diarize.inference_utils")
    helpers.build_transcription_messages = Mock(return_value=["upstream default"])
    processor = Mock()
    processor.feature_extractor.sampling_rate = 16000
    features = {key: torch.zeros(1) for key in
                ("input_ids", "input_features", "audio_feature_lengths", "audio_chunk_mapping")}
    features["attention_mask"] = torch.ones((1, 2))
    processor.return_value.to.return_value = features
    processor.tokenizer.decode.return_value = "output with timestamps"
    model = Mock()
    model.generation_config = SimpleNamespace()
    model.generate.return_value = torch.tensor([[0, 1, 2, 3]])
    transformers = ModuleType("transformers")
    transformers.AutoModelForCausalLM = Mock()
    transformers.AutoModelForCausalLM.from_pretrained.return_value.to.return_value.eval.return_value = model
    transformers.AutoProcessor = Mock()
    transformers.AutoProcessor.from_pretrained.return_value = processor
    monkeypatch.setitem(sys.modules, "moss_transcribe_diarize", upstream)
    monkeypatch.setitem(sys.modules, "moss_transcribe_diarize.inference_utils", helpers)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    infer = moss_worker.load_model(str(tmp_path), "cpu")
    assert model.generate.call_count == 1
    assert model.generate.call_args.kwargs["generation_config"].max_new_tokens == 1
    pcm = np.zeros(16000, dtype=np.float32)
    assert infer(pcm) == [{"start": 0., "end": .75, "speaker": "S01"},
                          {"start": .75, "end": 2., "speaker": "S02"}]
    assert processor.call_args.kwargs["audio"][0] is pcm
    assert processor.tokenizer.decode.call_args.args[0].tolist() == [2, 3]
    upstream.parse_transcript.assert_called_once_with("output with timestamps")
    assert transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs["local_files_only"]
    calls = model.generate.call_count
    diagnostic = infer(pcm, include_raw=True)
    assert diagnostic["raw_text"] == "output with timestamps"
    assert diagnostic["segments"][0] == {"start": 0., "end": .75, "speaker": "S01"}
    assert model.generate.call_count == calls + 1
    upstream.parse_transcript.return_value = []
    with pytest.raises(ValueError, match="without parseable timed segments"):
        infer(pcm)
    diagnostic = infer(pcm, include_raw=True)
    assert diagnostic["raw_text"] == "output with timestamps" and not diagnostic["segments"]
    assert "without parseable timed segments" in diagnostic["parse_error"]
    processor.tokenizer.decode.return_value = ""
    assert infer(pcm) == []


def test_missing_local_weights_isolated_from_fourth(tmp_path):
    runner = moss_runner.MossRunner(tmp_path / "missing")
    try:
        with pytest.raises(RuntimeError, match="MOSS model directory does not exist"):
            runner.prepare()
    finally:
        runner.close()
