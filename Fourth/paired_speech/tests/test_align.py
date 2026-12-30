"""CPU checks for real WAV handling, phrase timing and downstream SFT compatibility."""

import argparse
import hashlib
import json
import sys
import wave
from pathlib import Path

import pytest

FOURTH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FOURTH))
from bc_realign.run import dump, load
from fourth_asr.timestamped_source import parse_record
from paired_speech import align


def config(tmp_path, *extra):
    parser = argparse.ArgumentParser()
    align.add_arguments(parser)
    model = tmp_path / "mock-align"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_bytes(b"{}")
    args = parser.parse_args(["--align-model", str(model), *extra])
    args.work_dir = tmp_path
    return args


def example(root, key="01", silent=False):
    wav = root / f"{key}.wav"
    # Fractional final millisecond, resampled and downmixed by the production reader.
    with wave.open(str(wav), "wb") as f:
        f.setparams((2, 2, 8000, 0, "NONE", "not compressed"))
        f.writeframes((b"\0" * 4 if silent else b"\x32\x10\xff\x01") * 24007)
    parts = ["今天介绍", " Ascend P2 的产品。"]
    return {
        "id": key,
        "segments": parts,
        "text": "".join(parts),
        "audio": str(wav),
        "source_text_path": str(wav.with_suffix(".txt")),
        "audio_sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
    }


class FakeAligner:
    def align_joint(self, requests):
        for wav, phrases, duration in requests:
            assert wav.ndim == 1 and len(wav) == 48014
            assert duration == 3000
            assert phrases == [
                ("今天介绍", "Chinese"),
                (" Ascend P2 的产品。", "Chinese"),
            ]
        return [
            (
                [(160, 880), (1040, 3000)],
                {"zero_words": 1, "max_move_ms": 0, "valid": True},
            )
            for _ in requests
        ]


def test_timestamped_and_recast(tmp_path):
    from recast_1s import recast_record

    source = example(tmp_path)
    (row,) = align._batch([source], FakeAligner())
    assert row["audios"] == [source["audio"]]
    assert row["source_text_path"] == source["source_text_path"]
    units = parse_record(row, 3000, release_on="timed-span")
    assert [(unit.start_ms, unit.end_ms) for unit in units] == [
        (160, 880),
        (1040, 3000),
    ]
    assert "".join(unit.text for unit in units) == source["text"]
    assert row["timestamps"][1]["spans"][0]["text"] == "<zh><spk1> Ascend P2 的产品。"
    args = argparse.Namespace(
        tail_policy="short-open", continuation_gap_ms=300, number_format="normalized"
    )
    train, stats, _ = recast_record(row, tmp_path, args)
    assert stats["terminal_periods_removed"] == 1 and len(train["audios"]) == 3
    replies = "".join(
        m["content"] for m in train["messages"] if m["role"] == "assistant"
    )
    assert "Ascend P2" in replies and "<|SPK_CHANGE|>" not in replies


@pytest.mark.parametrize(
    "prediction",
    [
        ValueError("tokenization"),
        ([(0, 200)], {"valid": True, "zero_words": 0, "max_move_ms": 0}),
        ([(0, 720), (640, 1300)], {"valid": True, "zero_words": 0, "max_move_ms": 0}),
        ([(0, 720), (800, 3001)], {"valid": True, "zero_words": 0, "max_move_ms": 0}),
        ([(0, 720), (800, 1300)], {"valid": False, "zero_words": 0, "max_move_ms": 0}),
    ],
)
def test_bad_predictions_are_never_replaced_by_guessed_times(tmp_path, prediction):
    model = argparse.Namespace(align_joint=lambda batch: [prediction])
    (row,) = align._batch([example(tmp_path)], model)
    assert row["reason"] == "alignment_failed"
    assert "timestamps" not in row and "Ascend P2" in row["text"]


def test_resume_and_source_identity(tmp_path, monkeypatch):
    rows = [example(tmp_path, str(i), silent=i == 1) for i in range(3)]
    source = tmp_path / "segmented.jsonl"
    source.write_bytes(b"".join(map(dump, rows)))
    args = config(tmp_path, "--gpus", "0,3", "--batch-size", "1")
    calls = []

    def launch(devices, options, pending):
        from bc_realign import phrase_timing

        calls.append(len(pending))
        assert devices == ["0", "3"] and options.ctc_model is None
        assert options.alignment_policy == phrase_timing.NATIVE
        for path, batch in reversed(pending):
            path.write_bytes(dump(align._batch(batch, FakeAligner())))
            if len(calls) == 1:
                raise RuntimeError("interrupted")

    monkeypatch.setattr(align, "_launch", launch)
    with pytest.raises(RuntimeError, match="interrupted"):
        align.run(args)
    assert not (tmp_path / "timestamped.jsonl").exists()
    align.run(args)
    align.run(args)
    assert calls == [3, 2]
    assert load(tmp_path / "align_summary.json") == {
        "total": 3,
        "passed": 2,
        "review": 1,
        "phrases": 4,
        "reasons": {"audio_error": 1},
    }
    assert load(tmp_path / "align_review.jsonl")["id"] == "1"
    output = (tmp_path / "timestamped.jsonl").read_bytes()
    assert [json.loads(line)["id"] for line in output.splitlines()] == ["0", "2"]
    original = source.read_bytes()
    source.write_bytes(b"".join(map(dump, reversed(rows))))
    with pytest.raises(ValueError, match="输入"):
        align.run(args)
    source.write_bytes(original)
    Path(rows[0]["audio"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="WAV"):
        align.run(args)
    assert (tmp_path / "timestamped.jsonl").read_bytes() == output


def test_reject_changed_text(tmp_path):
    row = example(tmp_path)
    row["segments"] = ["今天介绍升腾的产品。"]
    (tmp_path / "segmented.jsonl").write_bytes(dump(row))
    with pytest.raises(ValueError, match="原文"):
        align.run(config(tmp_path))


def test_orphaned_cache_not_reused(tmp_path):
    row = example(tmp_path)
    (tmp_path / "segmented.jsonl").write_bytes(dump(row))
    cache = tmp_path / "align_cache"
    cache.mkdir()
    (cache / "000000.json").write_bytes(dump([row]))
    with pytest.raises(ValueError, match="断点"):
        align.run(config(tmp_path))


@pytest.mark.parametrize("devices", ["0,00", "0,0", "x", "1,"])
def test_device_list(tmp_path, devices):
    with pytest.raises(ValueError, match="gpus"):
        align.run(config(tmp_path, "--gpus", devices))
