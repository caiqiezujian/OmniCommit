"""Second-pass crops respect parent blocks, track clocks and speaker boundaries."""

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edge_recheck.audio import prepare


def segment(start, end, text="明天去北京", **kwargs):
    return dict(start_ms=start, end_ms=end, text="<zh><spk1>" + text, **kwargs)


def audio(root, stamps, seconds=12):
    sf.write(root / "main.wav", np.full(16000 * seconds, 0.5), 16000)
    return {"audios": ["main.wav"], "timestamps": stamps}


def test_semantic_blocks_group_spans_and_preserve_times(tmp_path):
    row = audio(
        tmp_path,
        [
            segment(9000, 11700, index=3, spans=[segment(9100, 10100, "参加"), segment(10100, 11700, "会议")]),
            segment(0, 4000, index=1),
            segment(4100, 8900, index=2),
        ],
    )
    saved = (tmp_path / "main.wav").read_bytes()
    res = prepare(row, None, tmp_path)
    assert res["blocks"] == ["明天去北京", "参加会议"]
    assert res["has_previous"] and res["first_block"] == 2
    assert res["track"] == "source" and res["lang"] == "zh"
    assert not any(res[k] for k in ("overlap", "partial_ref", "mixed_last"))
    assert (res["start_ms"], res["end_ms"]) == (4000, 12000)
    assert res["wav"].shape == (8 * 16000,) and res["wav"].dtype == np.float32
    assert saved == (tmp_path / "main.wav").read_bytes()
    assert row["timestamps"][0]["index"] == 3


@pytest.mark.parametrize("tag", ["<en><spk1>", "<zh><spk2>"])
def test_hard_switch_stops_same_language_or_same_speaker(tmp_path, tag):
    row = audio(tmp_path, [segment(0, 10000), {"start_ms": 10000, "end_ms": 12000, "text": tag + " Hello!"}])
    res = prepare(row, None, tmp_path)
    assert res["blocks"] == [" Hello!"]
    assert res["start_ms"] == 10000 and not res["overlap"]
    assert not res["has_previous"]
    assert not res["mixed_last"]


def test_overlap_and_mixed_parent_are_explicit(tmp_path):
    last = segment(
        9000,
        12000,
        spans=[segment(9000, 11000), {"start_ms": 10700, "end_ms": 12000, "text": "<ko><spk2>좋아요"}],
    )
    res = prepare(audio(tmp_path, [segment(1000, 9000), last]), None, tmp_path)
    assert res["blocks"] == ["좋아요"] and res["lang"] == "ko"
    assert res["start_ms"] == 10700 and res["mixed_last"] and res["overlap"]
    row = audio(tmp_path, [segment(0, 9000), segment(8800, 12000)])
    res = prepare(row, None, tmp_path)
    assert res["overlap"] and not res["mixed_last"]
    assert res["start_ms"] == 8800


def test_very_long_final_block_and_large_unlabelled_tail(tmp_path):
    row = audio(tmp_path, [segment(0, 12000)], seconds=28)
    res = prepare(row, None, tmp_path)
    assert res["partial_ref"] and not res["has_previous"]
    assert res["end_ms"] == 13000 and 3800 < res["start_ms"] <= 4000
    assert res["duration_ms"] == 28000


def test_parent_timing_does_not_hide_overlapping_child_or_partial_reference(tmp_path):
    row = audio(
        tmp_path,
        [segment(0, 8000, spans=[segment(0, 9400)]), segment(9000, 12000, spans=[segment(9000, 12400)])],
    )
    res = prepare(row, None, tmp_path)
    assert res["start_ms"] == 9000 and res["overlap"] and res["partial_ref"]


@pytest.mark.parametrize("mode", ["valid", "short", "nan", "silent", "missing"])
def test_dry_preference_and_mix_fallback(tmp_path, mode):
    row = audio(tmp_path, [segment(4000, 12000)])
    if mode != "missing":
        values = {"nan": np.nan, "silent": 0.0}
        dry = np.full(((11 if mode == "short" else 12) * 24000, 2), values.get(mode, 0.25))
        sf.write(tmp_path / "dry.wav", dry, 24000, subtype="FLOAT")
    res = prepare(row, {"clean_audio": "dry.wav"}, tmp_path)
    assert res["track"] == ("clean" if mode == "valid" else "mix")
    assert bool(res["warning"]) == (mode != "valid")
    assert res["wav"].shape == (8160 * 16,)
    assert res["wav"].mean() == pytest.approx(0.25 if mode == "valid" else 0.5, abs=1e-4)


def test_unusable_window_is_not_silent_training_text(tmp_path):
    row = audio(tmp_path, [segment(15000, 16000)])
    with pytest.raises(ValueError):
        prepare(row, None, tmp_path)
    sf.write(tmp_path / "main.wav", np.zeros(16000 * 16), 16000)
    with pytest.raises(ValueError, match="全零信号"):
        prepare(row, None, tmp_path)
