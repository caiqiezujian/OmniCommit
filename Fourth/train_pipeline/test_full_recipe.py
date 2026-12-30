"""Run the full CPU recipe on small WAVs across multiple checkpoint boundaries."""

import json
import subprocess
import sys
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "Data-Scripts")]
import sources

from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.protocol import WAIT
from fourth_asr.sft_checks import read_tokens, validate_row
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS


def _wav(path, seconds=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(bytes(32000 * seconds))
    return str(path)


def _sample(path, text, end, seconds=1):
    marked = "<zh><spk1>" + text
    return {
        "audios": [_wav(path, seconds)],
        "messages": [{"role": "assistant", "content": marked}],
        "output": {"segments": [{"source_text": marked}]},
        "timestamps": [{"start_ms": 0, "end_ms": end}],
    }


def _write(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return str(path)


def test_full_recipe_and_resume(tmp_path):
    # Exactly three mergeable recordings, one per class. At 2% of 150 all
    # three must be selected, independent of the seed and the worker count.
    entity = _sample(tmp_path / "entity.wav", "看一下 Ascend P2。", 730, 8)
    plain = _sample(tmp_path / "plain.wav", "呃，我们出发。", 850, 8)
    trim = _sample(tmp_path / "trim.wav", "保留这一句。", 1600, 4)
    trim["edge_triage"] = {
        "bucket": "usable",
        "action": "trim_tail",
        "keep_blocks": 1,
        "keep_audio_ms": [0, 1600],
    }
    main = tmp_path / "timestamps.jsonl"
    others = [
        _sample(tmp_path / f"ordinary{i}.wav", "已经到达。", 900) for i in range(144)
    ]
    _write(main, [entity, plain, trim, *others])
    raw, _, error = sources.convert("main", json.dumps(entity).encode(), 1, tmp_path)
    assert error is None
    old = json.loads(raw)
    hint = "Entity Reference: Ascend P2, Ascend P3\n<audio>"
    old["messages"][0]["content"] = ENTITY_SPEAKER_DIGITS
    old["messages"][1]["content"] = hint
    first = {
        "术语": "甲",
        "句子": "呃，甲。",
        "audio": _wav(tmp_path / "old.wav"),
        "timestamps": [{"start_ms": 0, "end_ms": 850, "text": "呃，甲。"}],
    }
    second = {
        "term": "乙",
        "text": "呃，乙。",
        "split_text": "呃，乙。",
        "audio": _wav(tmp_path / "new.wav"),
        "timestamps": [{"start_ms": 0, "end_ms": 850, "text": "呃，乙。"}],
    }
    _wav(tmp_path / "residual/silence.wav", 8)
    root = tmp_path / "out"
    command = [
        sys.executable,
        "-B",
        str(HERE / "run.py"),
        "all",
        "--root",
        str(root),
        "--timestamps",
        str(main),
        "--tts1",
        _write(tmp_path / "first.jsonl", [first]),
        "--tts2",
        _write(tmp_path / "second.jsonl", [second]),
        "--residual",
        str(tmp_path / "residual"),
        "--old-train",
        _write(tmp_path / "old_train.jsonl", [old]),
        "--workers",
        "2",
        "--shard-rows",
        "13",
    ]
    subprocess.run(command, check=True, timeout=120)
    final = root / "final"
    train = final / "train.jsonl"
    snapshot = train.read_bytes()
    mtime = train.stat().st_mtime_ns
    rows = [json.loads(raw) for raw in snapshot.splitlines()]
    tokens = read_tokens(final / "train.jsonl.tokens.txt")
    assert len(rows) == 150
    assert (root / "report.md").stat().st_size
    assert json.loads((final / "train.jsonl.preflight.json").read_bytes())
    assert (final / "origins.jsonl").stat().st_size
    mixed, replies, hints = {}, {}, []
    for row in rows:
        validate_row(row, tokens, check_headers=True)
        assert row["messages"][0]["content"] == ENTITY_SPEAKER_DIGITS
        refs = list(map(decode_chunk_ref, row["audios"]))
        name = Path(refs[0]["path"]).stem
        width = max(r["input_seconds"] for r in refs)
        if width > 1:
            mixed[name] = width
        if name == "trim":
            assert refs[-1]["end"] == 1.6
        replies[name] = "".join(m["content"] for m in row["messages"][2::2])
        for msg in row["messages"][1::2]:
            if msg["content"].startswith("Entity Reference:"):
                hints.append((name, msg["content"]))
    assert set(mixed) == {"entity", "plain", "silence"}
    assert 2 <= mixed["entity"] <= 5
    assert hints == [("entity", hint)]
    assert "Ascend P2" in replies["entity"] and "Ascend P3" not in replies["entity"]
    assert "呃" not in replies["plain"] and "我们出发" in replies["plain"]
    assert "呃，甲" in replies["old"] and "呃，乙" in replies["new"]
    assert replies["silence"] and not replies["silence"].replace(WAIT, "")
    subprocess.run(command, check=True, timeout=120)
    assert train.stat().st_mtime_ns == mtime
    with main.open("ab") as stream:
        stream.write(json.dumps(trim).encode() + b"\n")
    assert subprocess.run(command, check=False, timeout=120).returncode != 0
    assert train.read_bytes() == snapshot and train.stat().st_mtime_ns == mtime


def test_separate_commands_resume_partial_mix_and_count_duplicates_once(tmp_path):
    root = tmp_path / "state"
    first = _sample(tmp_path / "a.wav", "介绍 Ascend P2 的用法。", 1750, 2)
    second = _sample(tmp_path / "b.wav", "第二条。", 810)
    missing = _sample(tmp_path / "c.wav", "第三条。", 700)
    repeated = _sample(tmp_path / "d.wav", "第四条。", 800)
    old = []
    for item in (first, second, missing, repeated, repeated):
        data, _, err = sources.convert("main", json.dumps(item).encode(), 1, tmp_path)
        assert not err
        row = json.loads(data)
        row["messages"][0]["content"] = ENTITY_SPEAKER_DIGITS
        row["messages"][1]["content"] = "Entity Reference: Ascend P2, P3\n<audio>"
        old.append(row)
    # The old transcript was emitted in the first second, the new one in the second.
    old[0]["messages"][2], old[0]["messages"][4] = (
        old[0]["messages"][4],
        old[0]["messages"][2],
    )
    _wav(tmp_path / "silence/1.wav")
    stamp = [{"start_ms": 0, "end_ms": 650, "text": "甲。"}]
    opts = [
        "--timestamps",
        _write(tmp_path / "current.jsonl", [first, second, second, repeated]),
        "--tts1",
        _write(
            tmp_path / "tts1.jsonl",
            [{"术语": "甲", "句子": "甲。", "audio": "old.wav", "timestamps": stamp}],
        ),
        "--tts2",
        _write(
            tmp_path / "tts2.jsonl",
            [
                {
                    "term": "甲",
                    "text": "甲。",
                    "audio": _wav(tmp_path / "new.wav"),
                    "timestamps": stamp,
                }
            ],
        ),
        "--residual",
        str(tmp_path / "silence"),
        "--old-train",
        _write(tmp_path / "old.jsonl", old),
        "--shard-rows",
        "1",
    ]

    def cli(name, *options, success=True):
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(HERE / "run.py"),
                name,
                "--root",
                str(root),
                "--workers",
                "1",
                *options,
            ],
            timeout=90,
            check=False,
        )
        assert (result.returncode == 0) == success

    cli("prepare", *opts)
    cli("index")
    wav = tmp_path / "b.wav"
    hidden = tmp_path / "absent.wav"
    wav.rename(hidden)
    cli("build", success=False)
    assert not (root / "build/000001").exists()
    first_part = root / "build/000000/train.jsonl"
    mtime = first_part.stat().st_mtime_ns
    hidden.rename(wav)
    cli("build")
    assert first_part.stat().st_mtime_ns == mtime
    cli("clean")
    cli("entities")
    stats = json.loads((root / "summary.json").read_bytes())["entities"]
    assert (
        stats["status_duplicate_new"]
        == stats["status_missing_audio"]
        == stats["status_relocated"]
        == 1
    )
    assert stats["status_duplicate_old"] == 2
    wav.rename(hidden)
    cli("mix", success=False)
    assert not (root / "final").exists()
    partial = root / ".assembling"
    assert json.loads((partial / "progress.json").read_bytes())["done"] == 1
    # A crash can leave a suffix on just one of the two streams.
    with (partial / "train.jsonl").open("ab") as f:
        f.write(b'{"uncommitted":')
    hidden.rename(wav)
    cli("all")
    rows = [
        json.loads(r) for r in (root / "final/train.jsonl").read_bytes().splitlines()
    ]
    assert len(rows) == 6
    assert rows[0]["messages"][1]["content"] == "<audio>"
    assert (
        rows[0]["messages"][3]["content"] == "Entity Reference: Ascend P2, P3\n<audio>"
    )
    assert (
        sum(
            m["content"].startswith("Entity Reference:")
            for row in rows
            for m in row["messages"]
        )
        == 1
    )
    assert len((root / "final/origins.jsonl").read_bytes().splitlines()) == 6
