from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from zero_asr.audio import read_pair


def sample(root):
    sf.write(root / "mix.wav", np.full(64000, 0.5), 16000)
    return dict(audio="mix.wav", clean_audio="clean.wav", event=dict(duration_ms=4000),
                left=dict(ref="你好", lang="zh", start_ms=1000, end_ms=2000),
                right=dict(ref="Hi", lang="en", start_ms=2000, end_ms=3000))


def test_separate_dry_crops_and_shifts(tmp_path, monkeypatch):
    job = sample(tmp_path)
    stereo = np.zeros((4 * 24000, 2))
    stereo[48000:, 0] = 0.25
    dry = tmp_path / "clean.wav"
    sf.write(dry, stereo, 24000)
    original = dry.read_bytes()
    reads = []
    read = sf.SoundFile.read

    def log_read(stream, frames, **kwargs):
        reads.append((stream.tell(), frames))
        return read(stream, frames, **kwargs)

    monkeypatch.setattr(sf.SoundFile, "read", log_read)
    data = read_pair(job, tmp_path)
    assert data["track"] == "clean" and data["path"] == str(dry) and not data["warning"]
    assert reads == [(24000, 48000)]
    assert set(data["pairs"]) == {"0", "-320", "320"}
    for key, (left, right) in data["pairs"].items():
        assert left["ref"] == "你好" and right["lang"] == "en"
        assert left["start_ms"] == 1000 and right["end_ms"] == 3000
        assert left["end_ms"] == right["start_ms"] == 2000 + int(key)
        for side in (left, right):
            assert side["wav"].dtype == np.float32 and side["wav"].ndim == 1
            assert len(side["wav"]) == 16 * (side["end_ms"] - side["start_ms"])
    left, right = data["pairs"]["0"]
    assert not left["wav"].any()  # no resampling across the cut
    assert np.isclose(right["wav"].mean(), 0.125, atol=1e-4)
    assert dry.read_bytes() == original and "wav" not in job["left"]


@pytest.mark.parametrize("bad", ["missing", "duration", "nan"])
def test_main_fallback(tmp_path, bad):
    job = sample(tmp_path)
    dry = tmp_path / "clean.wav"
    if bad == "duration":
        sf.write(dry, np.ones(63983), 16000)
    if bad == "nan":
        sf.write(dry, np.full(64000, np.nan), 16000, subtype="FLOAT")
    data = read_pair(job, tmp_path, shift_ms=0)
    assert data["track"] == "mix" and data["warning"]
    assert set(data["pairs"]) == {"0"}
    assert np.all(data["pairs"]["0"][1]["wav"] == 0.5)


def test_source_and_frame_rounding(tmp_path):
    job = sample(tmp_path)
    del job["clean_audio"]
    job["left"]["start_ms"] = 1700
    job["left"]["end_ms"] = job["right"]["start_ms"] = 2000.061
    data = read_pair(job, tmp_path)
    assert data["track"] == "source" and not data["warning"]
    assert set(data["pairs"]) == {"0", "320"}
    left, right = data["pairs"]["0"]
    assert left["end_ms"] == right["start_ms"] == 2000.0625
    assert len(left["wav"]) + len(right["wav"]) == 1300 * 16
    job["right"]["end_ms"] = 2300
    assert set(read_pair(job, tmp_path)["pairs"]) == {"0"}


def test_duration_tolerance_and_invalid_windows(tmp_path):
    job = sample(tmp_path)
    sf.write(tmp_path / "clean.wav", np.ones(63984), 16000)
    job["right"]["end_ms"] = 4000
    data = read_pair(job, tmp_path)
    assert data["track"] == "clean" and data["pairs"]["0"][1]["end_ms"] == 3999
    with pytest.raises(ValueError, match="范围"):
        read_pair(dict(job, right=dict(job["right"], end_ms=4020)), tmp_path)
    with pytest.raises(ValueError, match="相接"):
        read_pair(dict(job, right=dict(job["right"], start_ms=2000.001)), tmp_path)
    with pytest.raises(ValueError, match="短于"):
        read_pair(dict(job, left=dict(job["left"], start_ms=1930)), tmp_path)
    with pytest.raises(ValueError, match="审计"):
        read_pair(dict(job, event=dict(duration_ms=4400)), tmp_path)
    with pytest.raises((ValueError, OSError)):
        read_pair(dict(job, audio="gone.wav", clean_audio="also-missing.wav"), tmp_path)


def test_only_dry_mounted_needs_audited_clock(tmp_path):
    job = dict(sample(tmp_path), audio="gone.wav")
    sf.write(tmp_path / "clean.wav", np.ones(64000), 16000)
    data = read_pair(job, tmp_path)
    assert data["track"] == "clean" and data["warning"]
    with pytest.raises(ValueError, match="时长不符"):
        read_pair(dict(job, event={"duration_ms": 4500}), tmp_path)
    with pytest.raises((ValueError, OSError)):
        read_pair(dict(job, event={}), tmp_path)
