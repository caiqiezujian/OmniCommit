"""MMS-300M shares one romanized head across the non-Qwen language runs."""
import json
from pathlib import Path
import string
import sys
from unittest.mock import MagicMock, call

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc_realign import acoustic, ctc, mms_fa, run


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "renamed"
    path.mkdir()
    labels = {s: i for i, s in enumerate(["<blank>", "<pad>", "</s>", "<unk>", *string.ascii_lowercase, "'"])}
    for name, data in [
        ("config", dict(model_type="wav2vec2", vocab_size=31, pad_token_id=0)),
        ("preprocessor_config", dict(sampling_rate=16000)),
        ("vocab", labels),
    ]:
        (path / f"{name}.json").write_text(json.dumps(data), encoding="utf8")
    (path / "model.safetensors").touch()
    return path, labels


def test_detect_shared_head_and_reject_malformed_metadata(checkpoint, monkeypatch):
    path, labels = checkpoint
    assert mms_fa.vocabulary(path) == labels
    monkeypatch.setattr(mms_fa, "find_spec", lambda _: None)
    with pytest.raises(ValueError, match="install uroman"):
        mms_fa.check_dependency()
    (path / "model.safetensors").unlink()
    with pytest.raises(ValueError, match="model.safetensors"):
        mms_fa.vocabulary(path)
    (path / "model.safetensors").touch()
    (path / "preprocessor_config.json").write_text('{"sampling_rate":8000}')
    with pytest.raises(ValueError, match="16 kHz"):
        mms_fa.vocabulary(path)
    labels["<pad>"], labels["<blank>"] = 0, 1
    (path / "vocab.json").write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="空白符"):
        mms_fa.vocabulary(path)


def test_shared_head_preflight_and_resume(checkpoint, tmp_path, monkeypatch):
    root, _ = checkpoint
    source = tmp_path / "source"
    source.mkdir()
    (source / "summary.json").write_text('{"audio_map_sha256":"fake","counts":{"B":1}}')
    (source / "audio_map.jsonl").touch()
    (source / "B.jsonl").write_text("{}\n")
    (source / "C.jsonl").touch()
    monkeypatch.setattr(mms_fa, "check_dependency", lambda: None)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "1.3.1.1")
    plans = []
    monkeypatch.setattr(run, "launch", lambda args, plan: plans.append(plan))
    cmd = ["align", str(source), str(tmp_path / "work"), "--asr-model", str(root),
           "--align-model", str(root), "--ctc-model", str(root)]
    run.main(cmd)
    run.main(cmd)
    assert plans[0] == plans[1] and plans[0]["mms_fa"]["uroman"] == "1.3.1.1"
    (root / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="发生变化"):
        run.main(cmd)


@pytest.mark.parametrize("text", ["٢", "เวลา 12:30", "v2", "۔۔۔"])
def test_missing_pronunciation_is_not_silently_dropped(checkpoint, text):
    _, vocab = checkpoint
    romanizer = MagicMock()
    romanizer.romanize_string.return_value = "a"
    with pytest.raises(ValueError):
        mms_fa.targets(text, "ara", vocab, romanizer)


def test_shared_net_restores_native_text_and_keeps_phrase_boundaries(checkpoint, monkeypatch):
    root, vocab = checkpoint
    hf, ur, torch = MagicMock(), MagicMock(), MagicMock()
    for name, mod in [("torch", torch), ("transformers", hf), ("uroman", ur)]:
        monkeypatch.setitem(sys.modules, name, mod)
    extractor = hf.Wav2Vec2FeatureExtractor.from_pretrained.return_value
    extractor.sampling_rate = 16000
    extractor.return_value.to.return_value = {}
    loader = hf.Wav2Vec2ForCTC.from_pretrained
    net = loader.return_value.to.return_value
    net.config.pad_token_id = 0
    net.config.inputs_to_logits_ratio = 320
    roman = ur.Uroman.return_value.romanize_string
    roman.side_effect = ["a", "b", "thii", "dii", "a", "b"]
    aligner = ctc.CTCAligner(str(root), "cpu")
    for code, phrases, seq in [
        ("ar", [" «أ،", " ب!»"], "ab"),
        ("th", ["ที่", "ดี!"], "thiidii"),
        ("ar", [" «أ،", " ب!»"], "ab"),
    ]:
        path = [0] + [label for c in seq for label in (vocab[c], 0)]
        scores = np.full((len(path), 31), -20.0)
        scores[np.arange(len(path)), path] = 0
        net.return_value.logits[0].float.return_value.log_softmax.return_value.cpu.return_value.numpy.return_value = scores
        audio = np.linspace(-0.25, 0.25, 320 * len(path))
        raw = " ".join(phrases)
        result = aligner.align(audio, raw, code)
        assert "".join(t["text"] for t in result) == raw
        aligned = acoustic.project_run([dict(text=p) for p in phrases], result, 500, 500 + 20 * len(path))
        assert ["".join(w["text"] for w in group) for group in aligned] == phrases
        assert aligned[0][0]["start_ms"] == 520
        assert aligned[1][-1]["end_ms"] == 500 + (len(path) - 1) * 20
    assert roman.call_args_list[2:4] == [call("ที่", lcode="tha"), call("ดี!", lcode="tha")]
    assert roman.call_args_list[0].kwargs["lcode"] == "ara"
    loader.assert_called_once_with(root, local_files_only=True, use_safetensors=True)
    net.load_adapter.assert_not_called()
    hf.Wav2Vec2Processor.from_pretrained.assert_not_called()
    ur.Uroman.assert_called_once()
