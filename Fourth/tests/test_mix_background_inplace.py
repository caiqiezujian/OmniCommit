"""原地混音和断点保护。所有文件都位于 pytest 临时目录。"""
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Data-Scripts"))
import mix_background_inplace as mix


def fixture(path, count=4800, rate=16000, channels=1, subtype="PCM_16", scale=0.1):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.random.default_rng(count).uniform(-scale, scale, (count, channels))
    sf.write(str(path), data, rate, subtype=subtype)
    return path


def test_mix_and_resume(tmp_path):
    root, bg = tmp_path / "原音", tmp_path / "底噪"
    sources = [fixture(root / "a.WAV", channels=2, subtype="PCM_24"),
               fixture(root / "子目录/a.WAV"), fixture(root / "b.flac", scale=1)]
    beds = [fixture(bg / "a/b/底噪.wav", 500, 8000), fixture(bg / "a/c/底噪.wav", 16000)]
    originals = {p: sf.read(str(p), always_2d=True)[0] for p in sources}
    before = [p.read_bytes() for p in beds]
    assert mix.run(root, bg, workers=2) == (3, 0, 0)
    assert sorted(mix.scan(root)) == sorted(sources)
    for path in sources:
        data, rate = sf.read(str(path), always_2d=True)
        assert rate == 16000 and data.shape == originals[path].shape
        assert np.max(np.abs(data)) < 1
        assert not np.array_equal(data, originals[path])
        if path.suffix != ".flac":
            noise = data - originals[path]
            snr = 20 * np.log10(mix.rms(originals[path]) / mix.rms(noise))
            assert 20 < snr < 24
            if data.shape[1] == 2:
                assert sf.info(str(path)).subtype == "PCM_24"
                np.testing.assert_allclose(noise[:, 0], noise[:, 1], atol=2e-7)
    after = [p.read_bytes() for p in sources]
    assert mix.run(root, bg, workers=1) == (0, 3, 0)
    assert after == [p.read_bytes() for p in sources]
    assert before == [p.read_bytes() for p in beds]
    assert not list(root.rglob("*.tmp"))


def test_bad_beds(tmp_path):
    root, bg = tmp_path / "src", tmp_path / "bg"
    paths = [fixture(root / f"{i}.wav") for i in range(3)]
    fixture(bg / "silent.wav", scale=0)
    (bg / "broken.wav").write_bytes(b"not wav")
    original = [p.read_bytes() for p in paths]
    with pytest.raises(ValueError, match="没有可用"):
        mix.run(root, bg, workers=1)
    assert original == [p.read_bytes() for p in paths]
    fixture(bg / "nested/good.wav", count=300)
    assert mix.run(root, bg, workers=2) == (3, 0, 2)
    assert all(p.read_bytes() != data for p, data in zip(paths, original))


def test_interrupted_replace_and_external_change(tmp_path, monkeypatch):
    root, bg = tmp_path / "src", tmp_path / "bg"
    a, b = fixture(root / "a.wav"), fixture(root / "b.wav")
    before = b.read_bytes()
    fixture(bg / "other.wav", 888)
    replace = os.replace

    def interrupt(src, dst):
        if dst == b:
            raise OSError("interrupt")
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupt"):
            mix.run(root, bg, workers=1)
    assert b.read_bytes() == before and not list(root.glob("*.tmp"))
    first = a.read_bytes()
    assert mix.run(root, bg, workers=1) == (1, 1, 0)
    assert a.read_bytes() == first and b.read_bytes() != before
    fixture(b, count=999)
    changed = b.read_bytes()
    with pytest.raises(RuntimeError, match="拒绝再次叠加"):
        mix.run(root, bg, workers=1)
    assert b.read_bytes() == changed


def test_overlap_and_broken_source(tmp_path):
    root, bg = tmp_path / "src", tmp_path / "bg"
    fixture(bg / "noise.wav", 999)
    good = fixture(root / "a.wav")
    prior = good.read_bytes()
    (root / "b.wav").write_bytes(b"broken")
    for left, right in [(root, root), (root, tmp_path), (tmp_path, bg)]:
        with pytest.raises(ValueError, match="互相包含"):
            mix.run(left, right)
    with pytest.raises(RuntimeError, match="b.wav"):
        mix.run(root, bg, workers=1)
    assert good.read_bytes() == prior and not list(root.glob("*.tmp"))
    broken = root / "b.wav"
    broken.write_bytes(prior[:-400])
    with pytest.raises(RuntimeError, match="实际长度小于文件头"):
        mix.run(root, bg, workers=1)
    assert broken.read_bytes() == prior[:-400] and good.read_bytes() == prior
