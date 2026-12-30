"""Append the old standalone silence set to a real, sealed train publication."""

import json
import subprocess
import sys
import wave
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "Data-Scripts")]
import append_silence
import build_silence_sft
import checkpoints as cp
import finish
import mix_chunk_lengths as mix
import sources
import stages

from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.protocol import DIRECT, EOS, WAIT, get_protocol
from fourth_asr.sft_checks import read_tokens, validate_row
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS, LEGACY_SPEAKER_DIGITS


def _wav(path, seconds):
    path.parent.mkdir(exist_ok=True, parents=True)
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(bytes(round(16000 * seconds) * 2))


def _silence(path, seconds=2.25):
    _wav(path, seconds)
    _, raw, _, _, errors = build_silence_sft.prepare_recording(
        [path], chunk_ms=1000, number_format="normalized"
    )
    assert not errors
    return json.loads(raw)


def _publish(root, count=3):
    """Prepare one mergeable entity, ordinary recordings and a residual."""
    base = root / "build/000000"
    changes = root / "v2/entities/000000"
    base.mkdir(parents=True)
    changes.mkdir(parents=True)
    patch = {"row": 1, "users": [[1, "Entity Reference: 云端\n<audio>"]]}
    (changes / "patches.jsonl").write_bytes(stages.line(patch))
    classes = bytearray()
    with (
        (base / "train.jsonl").open("wb") as train,
        (base / "turns.jsonl").open("wb") as turns,
    ):
        for i in range(1, count):
            wav = root / f"{i}.wav"
            _wav(wav, 2 if i == 1 else 1)
            marked = "<zh><spk1>云端。"
            source = {
                "audios": [str(wav)],
                "messages": [{"role": "assistant", "content": marked}],
                "output": {"segments": [{"source_text": marked}]},
                "timestamps": [{"start_ms": 0, "end_ms": 800}],
            }
            if i == 2:
                source.update(source_batch="1230/new_data", source_batch_line=7)
            raw, info, error = sources.convert("main", stages.line(source), i, root)
            assert error is None
            train.write(raw)
            turns.write(stages.line(info))
            classes.append(stages.mix_class(json.loads(raw), i == 1))
        residual = _silence(root / "residual/same.wav", 1)
        train.write(stages.line(residual))
        turns.write(stages.line({"source": "residual", "source_line": 1}))
        classes.append(0)
    (changes / "classes.bin").write_bytes(classes)
    finish.publish(
        root,
        [{"id": "000000", "base": 0, "kept": count, "source": "main"}],
        {"paths": {}, "inputs": {}, "percent": 2, "seed": 42},
        workers=1,
        entity_counts={"rows": count, "output_hint_rows": 1},
    )
    return root / "v2/final"


def _append(root, silence, workers=1, *, fail=False):
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(HERE / "run.py"),
            "append-silence",
            "--root",
            str(root),
            "--silence",
            str(silence),
            "--workers",
            str(workers),
        ],
        check=False,
        capture_output=True,
        timeout=90,
    )
    assert (result.returncode != 0) == fail, (result.stdout, result.stderr)
    return root / "v2/final_with_silence"


def test_append_silence_global_rounding_and_resume(tmp_path):
    root = tmp_path / "root"
    base = _publish(root, count=99)
    before = {p.name: p.read_bytes() for p in base.iterdir() if p.is_file()}
    # Same filename as the residual, different directory. Only the exact paths
    # already present in train or earlier in the input should be skipped.
    new = _silence(tmp_path / "fresh/same.wav")
    new["messages"][0]["content"] = LEGACY_SPEAKER_DIGITS
    existing = json.loads(before["train.jsonl"].splitlines()[-1])
    silence = tmp_path / "train.silence.1000ms.jsonl"
    original = b"".join(map(stages.line, [existing, new, new]))
    silence.write_bytes(original)
    output = _append(root, silence, workers=2)
    train = output / "train.jsonl"
    for filename in finish.FILES:
        data = (output / filename).read_bytes()
        assert data.startswith(before[filename])
        assert len(data.splitlines()) == 100
    for filename in ("token.txt", "train.jsonl.tokens.txt"):
        assert (output / filename).read_bytes() == before[filename]
    tokens = read_tokens(output / "train.jsonl.tokens.txt")
    row = json.loads(train.read_bytes().splitlines()[-1])
    validate_row(row, tokens, check_headers=True)
    assert row["messages"][0]["content"] == ENTITY_SPEAKER_DIGITS
    assert [m["content"] for m in row["messages"][1::2]] == ["<audio>", "<audio>", EOS]
    assert all(m["content"] == WAIT for m in row["messages"][2::2])
    assert decode_chunk_ref(row["audios"][0])["end"] == 2
    assert row["audios"][-1] == new["audios"][-1]  # Never merge the 250 ms tail.
    origin = json.loads((output / "origins.jsonl").read_bytes().splitlines()[-1])
    assert origin["source"] == "silence" and origin["source_line"] == 2
    assert origin["train_line"] == 100 and origin["mix_widths"] == [2, 1]
    report = cp.read(output / "summary.json")
    cp.require_files(output, report["files"])
    assert report["counts"]["rows"] == 100 and report["counts"]["mixed"] == 2
    assert report["mix"]["target"] == report["mix"]["selected"] == 2
    assert report["mix"]["quotas"] == {"all_wait": 1, "entity": 1, "plain": 0}
    assert (output / "report.md").stat().st_size
    preflight = cp.read(output / "train.jsonl.preflight.json")
    assert preflight["source"] == str(train) and preflight["rows"] == 100
    assert [preflight["source_size"], preflight["source_mtime_ns"]] == cp.identity(
        train
    )
    assert preflight["entity_rows"] == preflight["entity_turns"] == 1
    assert (
        preflight["first_offsets"]
        == json.loads(before["train.jsonl.preflight.json"])["first_offsets"]
    )
    stamp = cp.identity(train)
    _append(root, silence)
    assert cp.identity(train) == stamp
    assert silence.read_bytes() == original
    assert all((base / name).read_bytes() == raw for name, raw in before.items())


def test_append_selection_independent_of_workers(tmp_path):
    silence = tmp_path / "silence.jsonl"
    rows = [_silence(tmp_path / f"quiet/{i}.wav", 4 if i else 0.75) for i in range(47)]
    silence.write_bytes(b"".join(map(stages.line, rows)))
    results = []
    for workers in (1, 2):
        root = tmp_path / f"root{workers}"
        _publish(root)
        output = _append(root, silence, workers=workers)
        results.append(
            [(output / name).read_bytes().splitlines()[3:] for name in finish.FILES]
        )
    assert results[0] == results[1]
    trains, origins = results[0]
    assert len(trains) == len(origins) == 47
    assert sum("mix_widths" in json.loads(raw) for raw in origins) == 1
    assert json.loads(trains[0])["audios"] == rows[0]["audios"]
    for raw in trains:
        row = json.loads(raw)
        assert row["messages"][0]["content"] == ENTITY_SPEAKER_DIGITS
        assert all(m["content"] == WAIT for m in row["messages"][2::2])


def test_resume_after_interrupted_write_and_report_shortfall(tmp_path, monkeypatch):
    root = tmp_path / "root"
    base = _publish(root)
    silence = tmp_path / "silence.jsonl"
    silence.write_bytes(
        b"".join(
            stages.line(_silence(tmp_path / f"short/{i}.wav", 0.25)) for i in range(47)
        )
    )
    monkeypatch.setattr(append_silence, "SHARD_ROWS", 24)
    render = append_silence._render

    def stop(root, part, *args):
        if part["first"] > 1:
            raise RuntimeError("simulated interruption")
        return render(root, part, *args)

    monkeypatch.setattr(append_silence, "_render", stop)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        append_silence.append(root, silence, 1)
    stage = root / "v2/.appending_silence"
    assert cp.read(stage / "progress.json")["done"] == 1
    with (stage / "train.jsonl").open("ab") as f:
        f.write(b'{"partial":')
    monkeypatch.setattr(append_silence, "_render", render)
    monkeypatch.setattr(
        append_silence, "_copy_base", lambda *args: pytest.fail("copied twice")
    )
    append_silence.append(root, silence, 1)
    output = root / "v2/final_with_silence"
    for filename in finish.FILES:
        data = (output / filename).read_bytes()
        assert data.startswith((base / filename).read_bytes())
        assert len(data.splitlines()) == 50 and b'{"partial":' not in data
    summary = cp.read(output / "summary.json")
    assert summary["mix"]["target"] == summary["silence"]["shortfall"] == 1
    assert summary["mix"]["selected"] == 0
    with silence.open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="已有结果输入不同"):
        append_silence.append(root, silence, 1)
    cp.require_files(output, summary["files"])


def test_cache_uses_appended_train_only_when_requested(tmp_path):
    root = tmp_path / "root"
    base = _publish(root)
    silence = tmp_path / "silence.jsonl"
    silence.write_bytes(stages.line(_silence(tmp_path / "quiet.wav")))
    output = _append(root, silence)
    for folder, args in [(base, []), (output, ["--with-silence"])]:
        cache = folder / "train.cache"
        cache.mkdir()
        for name in ("tokens.txt", "check.jsonl", "state.json", "dataset_info.json"):
            (cache / name).touch()
        info = cp.read(folder / "train.jsonl.preflight.json")
        info.update(
            hf_model=str(tmp_path.resolve()), entity_probe_verified=True, over_limit=0
        )
        cp.save(cache / "fourth_cache.json", info)
        cmd = [
            sys.executable,
            "-B",
            str(HERE / "run.py"),
            "cache",
            "--root",
            str(root),
            "--model",
            str(tmp_path),
            *args,
        ]
        result = subprocess.check_output(cmd, timeout=30)
        assert str(cache).encode() in result


@pytest.mark.parametrize("fault", ["speech", "mixed", "missing_wav", "stale_base"])
def test_invalid_input_does_not_publish(tmp_path, fault):
    root = tmp_path / "root"
    base = _publish(root)
    path = tmp_path / "bad.wav"
    row = _silence(path)
    if fault == "speech":
        row["messages"][2]["content"] = DIRECT + "这里有语音"
    elif fault == "mixed":
        row = mix.mix_row(row, [2, 1], get_protocol("speaker"))
    elif fault == "missing_wav":
        path.rename(tmp_path / "unmounted.wav")
    else:
        with (base / "origins.jsonl").open("ab") as f:
            f.write(b"{}\n")
    silence = tmp_path / "silence.jsonl"
    silence.write_bytes(stages.line(_silence(tmp_path / "good.wav")) + stages.line(row))
    output = _append(root, silence, fail=True)
    assert not output.exists()
