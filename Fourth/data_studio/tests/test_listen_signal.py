"""Synthetic signals only. Run from Fourth with python -m pytest data_studio/tests."""
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_studio.listen_signal import measure


def test_bounded_read_dry_switch_and_physical_tail(tmp_path, monkeypatch):
    sf.write(tmp_path / "mix.wav", np.full(32000, 0.25), 16000)
    values = np.full(16000, 0.5)
    values[7200:8800] = 0
    values[-1600:] = 0
    sf.write(tmp_path / "clean.wav", values, 8000)
    reads = []
    original = sf.SoundFile.read

    def counted(self, frames, *args, **kwargs):
        reads.append((self.tell(), frames))
        return original(self, frames, *args, **kwargs)

    monkeypatch.setattr(sf.SoundFile, "read", counted)
    points = [(1000, 1000), (1100, 900), (550, 450)]
    res = measure(tmp_path, "mix.wav", "clean.wav", points, signal=True)
    assert res["frames"] == 32000 and res["rate"] == 16000
    assert res["track"] == "clean" and not res["error"] and not res["warning"]
    assert reads == [(4800, 6400), (4800, 6400), (800, 6400), (9600, 6400)]
    central, overlap, active, tail = res["cues"]
    assert central == overlap == tail == dict(rms_dbfs=-120.0, relative_db=-114.0, quiet_ms=200)
    assert active == dict(rms_dbfs=-6.0, relative_db=0.0, quiet_ms=0)


def test_header_only_and_missing_training_track(tmp_path, monkeypatch):
    sf.write(tmp_path / "dry.wav", np.ones(16000), 16000)

    def fail(*args, **kwargs):
        pytest.fail("Unexpected samples read")

    monkeypatch.setattr(sf.SoundFile, "read", fail)
    res = measure(tmp_path, "dry.wav", "absent.wav", [(0, 20)], signal=False)
    assert res["frames"] == res["rate"] == 16000
    assert not res["warning"] and res["cues"] == [{}, {}]
    res = measure(tmp_path, "absent.wav", "dry.wav", [(40, 80)], signal=True)
    assert res["error"] and res["frames"] == res["rate"] == 0
    assert res["track"] == "" and res["cues"] == [{}, {}]


@pytest.mark.parametrize("extra,expected", [(None, "mix"), (16, "clean"), (17, "mix")])
def test_clean_fallback_and_sync_tolerance(tmp_path, extra, expected):
    sf.write(tmp_path / "mix.wav", np.full(16000, 0.5), 16000)
    if extra is not None:
        sf.write(tmp_path / "dry.wav", np.zeros(16000 + extra), 16000)
    res = measure(tmp_path, str(tmp_path / "mix.wav"), "dry.wav", [], signal=True)
    assert res["track"] == expected and bool(res["warning"]) == (expected == "mix")
    assert res["frames"] == 16000 and not res["error"]
    assert res["cues"][0]["quiet_ms"] == (800 if expected == "clean" else 0)


def test_short_antiphase_and_out_of_range(tmp_path):
    sf.write(tmp_path / "short.wav", np.tile([0.25, -0.25], (50, 1)), 16000)
    res = measure(tmp_path, "short.wav", None, [(0, 0), (3.125, 3.125), (8, 9)], signal=True)
    assert res["track"] == "source"
    assert res["cues"] == [dict(rms_dbfs=-12.0, relative_db=0.0, quiet_ms=0)] * 2 + [
        {}, dict(rms_dbfs=-12.0, relative_db=0.0, quiet_ms=0)]


def test_nonfinite_samples_preserve_header_without_bad_metrics(tmp_path):
    sf.write(tmp_path / "bad.wav", np.full(8000, np.nan), 8000, subtype="FLOAT")
    res = measure(tmp_path, "bad.wav", None, [], signal=True)
    assert res["warning"] and not res["error"] and res["cues"] == [{}]
    assert res["frames"] == 8000
