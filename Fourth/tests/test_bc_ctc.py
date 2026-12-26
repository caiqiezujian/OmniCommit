"""CPU-only checks for multilingual CTC target preparation and timing."""
import itertools
from pathlib import Path
import sys
from unittest.mock import MagicMock, call

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc_realign.ctc import CTCAligner, _align_logits, _targets, _viterbi, supports


def _scores(path, width=6):
    logp = np.full((len(path), width), -16.0)
    logp[np.arange(len(path)), path] = 0
    return logp


def test_repeated_label_needs_blank_and_preserves_silence():
    assert _viterbi(_scores([0, 2, 2, 0, 2, 1, 0]), [2, 2, 1], 0) == [
        [1, 3], [4, 5], [5, 6],
    ]
    with pytest.raises(ValueError, match="insufficient frames"):
        _viterbi(_scores([2, 2]), [2, 2], 0)


def test_viterbi_matches_exhaustive_best_path_with_nonzero_blank():
    logp = np.random.default_rng(33).standard_normal((6, 3))
    for ids in ([0], [1, 1], [0, 1, 0], [1, 0, 0, 1]):
        paths = (p for p in itertools.product(range(3), repeat=6)
                 if [k for k, _ in itertools.groupby(p) if k != 2] == ids)
        best = max(paths, key=lambda p: logp[np.arange(6), p].sum())
        actual = [2] * 6
        for label, (a, b) in zip(ids, _viterbi(logp, ids, 2)):
            actual[a:b] = [label] * (b - a)
        assert tuple(actual) == best


def test_arabic_keeps_diacritics_and_punctuation_in_original_only():
    text = "«أَهْـلًا،  ٤!»"
    ids, units = _targets(text, "ar", {"أ": 1, "ه": 2, "ل": 3, "ا": 4, "4": 5, "|": 6}, "|")
    assert ids == [1, 2, 3, 4, 6, 5]
    logp = _scores([0, 1, 2, 0, 3, 4, 0, 6, 5, 0], width=7)
    assert _align_logits(logp, ids, units, 0, 320) == [
        {"text": "«أَهْـلًا،  ", "start_ms": 20, "end_ms": 120},
        {"text": "٤!»", "start_ms": 160, "end_ms": 180},
    ]


def test_thai_retains_tone_marks_without_forcing_space_token():
    text = "ที่ดี ๒!"
    ids, units = _targets(text, "th", {"ท": 1, "ี": 2, "่": 3, "ด": 4, "2": 5}, "|")
    assert ids == [1, 2, 3, 4, 2, 5]
    assert _align_logits(_scores(ids), ids, units, 0, 320) == [
        {"text": "ที่", "start_ms": 0, "end_ms": 60},
        {"text": "ดี ", "start_ms": 60, "end_ms": 100},
        {"text": "๒!", "start_ms": 100, "end_ms": 120},
    ]


def test_normalization_does_not_change_output_text():
    text = "  Iİ, i!"
    ids, units = _targets(text, "tr", {"ı": 1, "i": 2, "|": 3}, "|")
    assert ids == [1, 2, 3, 2]
    assert "".join(raw for raw, _, _ in units) == text
    assert _targets("a\u0301", "vi", {"á": 1}, "|") == ([1], [("a\u0301", 0, 1)])
    with pytest.raises(ValueError, match="absent"):
        _targets("a字", "vi", {"a": 1}, "|")
    with pytest.raises(ValueError, match="no letters"):
        _targets("، ؟", "ar", {}, "|")


def test_reject_unsupported_transcript_even_when_path_exists():
    ids, units = _targets("abc d", "vi", {"a": 1, "b": 2, "c": 3, "d": 4}, "|")
    for path in ([0, 0, 0, 0], [4, 5, 4, 5], [1, 2, 3, 4, 1, 2, 1, 2, 1]):
        with pytest.raises(ValueError, match="mismatch"):
            _align_logits(_scores(path), ids, units, 0, 320)
    with pytest.raises(ValueError, match="no acoustic support"):
        _align_logits(_scores([1, 2, 3, 5]), ids, units, 0, 320)


def test_local_files_only_and_early_errors(tmp_path):
    assert supports("ar") and supports("th") and not supports("xx")
    aligner = CTCAligner(str(tmp_path), "cpu")
    samples = np.linspace(-0.1, 0.1, 1600)
    with pytest.raises(ValueError, match="Unsupported"):
        aligner.align(samples, "a", "xx")
    for invalid in (np.zeros(1600), samples[:, None], samples[:20], np.full(400, np.nan)):
        with pytest.raises(ValueError, match="audio"):
            aligner.align(invalid, "a", "th")
    with pytest.raises(ValueError, match="Missing local CTC"):
        aligner.align(samples, "ดี", "th")
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="adapter.tha.safetensors"):
        aligner.align(samples, "ดี", "th")


def test_reuse_mms_and_prefer_local_language_override(tmp_path, monkeypatch):
    hf = MagicMock()
    monkeypatch.setitem(sys.modules, "transformers", hf)
    processor = hf.Wav2Vec2Processor.from_pretrained.return_value
    processor.feature_extractor.sampling_rate = 16000
    loader = hf.Wav2Vec2ForCTC.from_pretrained
    net = loader.return_value.to.return_value
    for name in ("config.json", "adapter.ara.safetensors", "adapter.tha.safetensors"):
        (tmp_path / name).touch()
    a = CTCAligner(str(tmp_path), "cpu")
    for lang in ("ar", "ar", "th", "ar"):
        a._load(lang)
    kwargs = {"local_files_only": True, "use_safetensors": True}
    loader.assert_called_once_with(tmp_path, **kwargs)
    codes = ["ara", "tha", "ara"]
    assert processor.tokenizer.set_target_lang.call_args_list == [call(c) for c in codes]
    assert net.load_adapter.call_args_list == [call(c, **kwargs) for c in codes]
    (tmp_path / "th").mkdir()
    (tmp_path / "th" / "config.json").touch()
    a._load("th")
    loader.assert_called_with(tmp_path / "th", **kwargs)
    assert net.load_adapter.call_count == 3
