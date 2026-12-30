"""Exercises only small generated WAVs inside temporary directories."""

from __future__ import annotations

import argparse
import errno
import json
import sys
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paired_speech import collect


@pytest.fixture
def args(tmp_path):
    source = tmp_path / "原始文件"
    source.mkdir()
    p = argparse.ArgumentParser()
    collect.add_arguments(p)
    args = p.parse_args([str(source), str(source / "音频")])
    args.work_dir = source / "工作"
    return args


def pair(base, name="001", *, text="中文", ext=".txt", frames=320):
    base.mkdir(parents=True, exist_ok=True)
    wav = base / (name + ".WAV")
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(b"\x01\x00" * frames)
    txt = base / (name + ext)
    txt.write_text(text, encoding="utf-8-sig")
    return wav, txt


def rows(args, name="pairs"):
    return [
        json.loads(line)
        for line in (args.work_dir / (name + ".jsonl")).read_bytes().splitlines()
    ]


def test_preview_move_and_resume(args):
    a, t = pair(args.source_dir / "甲", text="今天\n介绍 Ascend\nP2", ext=".TEXT")
    b, _ = pair(args.source_dir / "乙", frames=960)
    c, _ = pair(args.source_dir, "另一条")
    collect.run(args)
    plan = rows(args, "collect_plan")
    assert len(plan) == 3 and not rows(args, "collect_issues")
    assert not args.audio_dir.exists() and a.exists()
    assert not (args.work_dir / "pairs.jsonl").exists()
    assert len({r["id"] for r in plan}) == len({r["audio"] for r in plan}) == 3
    original = {p: p.read_bytes() for p in (a, b, c)}
    args.mode = "move"
    collect.run(args)
    assert rows(args) == plan
    assert (args.audio_dir / "另一条.wav").exists()
    for row in plan:
        src, dst = Path(row["source_audio"]), Path(row["audio"])
        assert dst.parent == args.audio_dir and dst.read_bytes() == original[src]
        assert not src.exists() and Path(row["source_text_path"]).exists()
        if src == a:
            assert row["text"] == "今天介绍 Ascend P2"
            assert row["duration_ms"] == 20 and row["sample_rate"] == 16000
    collect.run(args)
    assert rows(args) == plan and len(list(args.audio_dir.iterdir())) == 3
    t.write_text("换了原文", encoding="utf8")
    with pytest.raises(ValueError, match="断点"):
        collect.run(args)
    assert rows(args) == plan


def test_copy_is_independent_with_explicit_encoding(args):
    wav, txt = pair(args.source_dir)
    txt.write_bytes("真实原文".encode("gb18030"))
    args.mode = "copy"
    args.encoding = "gb18030"
    collect.run(args)
    (item,) = rows(args)
    assert item["text"] == "真实原文"
    target = Path(item["audio"])
    assert target.read_bytes() == wav.read_bytes() and not wav.samefile(target)
    collect.run(args)
    assert rows(args) == [item]


def test_invalid_pairs_abort_before_any_move(args):
    valid, _ = pair(args.source_dir)
    no_text, orphan = pair(args.source_dir, "002")
    orphan.unlink()
    (args.source_dir / "003.txt").write_text("孤立文本", encoding="utf8")
    pair(args.source_dir, "004", text="")
    pair(args.source_dir, "005", text="<|DIRECT|>术语")
    pair(args.source_dir, "006")
    (args.source_dir / "006.text").write_text("重复", encoding="utf8")
    damaged, _ = pair(args.source_dir, "007")
    damaged.write_bytes(damaged.read_bytes()[:-6])
    invalid, _ = pair(args.source_dir, "008")
    invalid.write_bytes(b"not a wav")
    args.mode = "move"
    with pytest.raises(ValueError, match="7 个问题"):
        collect.run(args)
    assert valid.exists() and no_text.exists()
    assert (
        len(rows(args, "collect_issues")) == 7 and len(rows(args, "collect_plan")) == 1
    )
    assert not (args.work_dir / "pairs.jsonl").exists() and not args.audio_dir.exists()


def test_conflict_prevents_move_even_if_same_contents(args):
    src, _ = pair(args.source_dir)
    args.mode = "move"
    args.audio_dir.mkdir()
    existing = args.audio_dir / "001.wav"
    existing.write_bytes(src.read_bytes())
    with pytest.raises(ValueError, match="未移动"):
        collect.run(args)
    assert src.read_bytes() == existing.read_bytes()


def test_interrupted_move_resumes_and_restores_pairs(args, monkeypatch):
    a, _ = pair(args.source_dir)
    b, _ = pair(args.source_dir, "002")
    args.mode = "move"
    args.workers = 1
    real_release = collect._release

    def interrupted(row):
        if Path(row["source_audio"]) == b:
            raise OSError("模拟断点")
        real_release(row)

    monkeypatch.setattr(collect, "_release", interrupted)
    with pytest.raises(OSError, match="模拟断点"):
        collect.run(args)
    assert not a.exists() and b.exists()
    assert not (args.work_dir / "pairs.jsonl").exists()
    monkeypatch.setattr(collect, "_release", real_release)
    collect.run(args)
    assert len(rows(args)) == 2 and not b.exists()


def test_cross_device_copy_and_resume_guard(args, monkeypatch):
    src, _ = pair(args.source_dir)
    args.mode = "move"
    link = collect.os.link

    def cross_device(source, target):
        if Path(source) == src:
            raise OSError(errno.EXDEV, "simulated cross-device link")
        return link(source, target)

    monkeypatch.setattr(collect.os, "link", cross_device)
    payload = src.read_bytes()
    collect.run(args)
    dst = Path(rows(args)[0]["audio"])
    assert not src.exists() and dst.read_bytes() == payload
    dst.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="未移动"):
        collect.run(args)


def test_no_matching_inputs_or_unsafe_directory(args):
    with pytest.raises(ValueError, match="未移动"):
        collect.run(args)
    args.audio_dir = args.source_dir
    with pytest.raises(ValueError, match="源目录"):
        collect.run(args)


def test_mount_without_hard_links(args, monkeypatch):
    src, txt = pair(args.source_dir)
    payload = src.read_bytes()

    def unsupported(*_):
        raise OSError(errno.EPERM, "no hard links")

    monkeypatch.setattr(collect.os, "link", unsupported)
    args.mode = "move"
    collect.run(args)
    dst = Path(rows(args)[0]["audio"])
    assert dst.read_bytes() == payload and txt.is_file() and not src.exists()
    with pytest.raises(FileExistsError):
        collect._publish_new(txt, dst)
    assert dst.read_bytes() == payload
