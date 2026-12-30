"""Run the full CPU recipe on small WAVs across multiple checkpoint boundaries."""

import json
import os
import subprocess
import sys
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "Data-Scripts")]
import sources

from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.protocol import DIRECT, WAIT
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


def test_default_term_manifests():
    help_text = subprocess.check_output(
        [sys.executable, "-B", str(HERE / "run.py"), "--help"],
        env={**os.environ, "COLUMNS": "4096", "PYTHONIOENCODING": "utf-8"},
        encoding="utf-8",
        timeout=30,
    )
    for relative in ("1221/TTS.timestamps.jsonl", "1224/merged.timestamps_v2.jsonl"):
        assert str(HERE.parent / "datasets" / relative) in help_text


def test_full_recipe_and_resume(tmp_path):
    # Exactly three mergeable recordings, one per class. At 2% of 150 all
    # three must be selected, independent of the seed and the worker count.
    chunks = ["看一下 Asc", "end P2 和", "华为云。"]
    entity = _sample(tmp_path / "entity.wav", "".join(chunks), 2730, 8)
    entity["output"]["segments"] = [{"source_text": "<zh><spk1>" + s} for s in chunks]
    entity["timestamps"] = [
        {"start_ms": i * 1000, "end_ms": i * 1000 + 730} for i in range(len(chunks))
    ]
    plain = _sample(tmp_path / "plain.wav", "呃，我们出发。", 850, 8)
    trim = _sample(tmp_path / "trim.wav", "保留这一句。", 1600, 4)
    trim["edge_triage"] = {
        "bucket": "usable",
        "action": "trim_tail",
        "keep_blocks": 1,
        "keep_audio_ms": [0, 1600],
    }
    paired = _sample(tmp_path / "1230/new_data/paired.wav", "已经出发。", 850)
    paired.update(source_batch="1230/new_data", source_batch_line=7)
    main = tmp_path / "timestamps.jsonl"
    others = [
        _sample(tmp_path / f"ordinary{i}.wav", "已经到达。", 900) for i in range(142)
    ]
    _write(main, [entity, plain, trim, paired, *others])
    raw, _, error = sources.convert("main", json.dumps(entity).encode(), 1, tmp_path)
    assert error is None
    old = json.loads(raw)
    old["messages"][0]["content"] = ENTITY_SPEAKER_DIGITS
    # A single delayed group now spans several live turns; check placement
    # before and after stitching, including preservation of the distractor.
    for t in (1, 2, 3):
        old["messages"][2 * t]["content"] = WAIT
    old["messages"][13]["content"] = (
        "Entity Reference: Ascend P2, Ascend P3, 华为云\n<audio>"
    )
    old["messages"][14]["content"] = DIRECT + "".join(chunks)
    first = {
        "术语": "甲",
        "句子": "呃，甲。",
        "audio": _wav(tmp_path / "TTS-terms-2/audio/old.wav"),
        "timestamps": [{"start_ms": 0, "end_ms": 850, "text": "呃，甲。"}],
    }
    second = {
        "term": "乙",
        "text": "呃，乙。",
        "split_text": "呃，乙。",
        "audio": _wav(tmp_path / "entity_yb_tts/audio/new.wav"),
        "timestamps": [{"start_ms": 0, "end_ms": 850, "text": "呃，乙。"}],
    }
    # The two old recordings of 乙 are superseded. Their WAVs need not exist.
    replaced = [
        {
            "术语": " 乙 ",
            "句子": second["text"],
            "timestamps": second["timestamps"],
            "audio": str(tmp_path / f"replaced{i}.wav"),
        }
        for i in range(2)
    ]
    another = dict(second, audio=_wav(tmp_path / "entity_yb_tts/audio/another.wav"))
    first_path = tmp_path / "1221/TTS.timestamps.jsonl"
    second_path = tmp_path / "1224/merged.timestamps_v2.jsonl"
    first_path.parent.mkdir()
    second_path.parent.mkdir()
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
        _write(first_path, [first, *replaced]),
        "--tts2",
        _write(second_path, [second, another]),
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
    v2 = root / "v2"
    final = v2 / "final"
    train = final / "train.jsonl"
    snapshot = train.read_bytes()
    mtime = train.stat().st_mtime_ns
    rows = [json.loads(raw) for raw in snapshot.splitlines()]
    tokens = read_tokens(final / "train.jsonl.tokens.txt")
    assert len(rows) == 150
    assert (root / "index/hints_v2.sqlite3").stat().st_size
    assert (root / "index/summary_v2.json").stat().st_size
    assert (v2 / "report.md").stat().st_size
    move = json.loads((v2 / "migration.jsonl").read_bytes())["moves"][0]
    assert move["status"] == "split" and move["new_turns"] == [1, 3]
    summary = json.loads((v2 / "summary.json").read_bytes())
    assert summary["sources"]["tts1_replaced"] == 2
    assert (
        summary["sources"]["shared_terms"]
        == summary["sources"]["first_only_terms"]
        == 1
    )
    assert summary["build"]["paired"] == summary["build"]["tts1"] == 1
    assert summary["build"]["tts2"] == 2
    stats = summary["entities"]
    assert (
        stats["migrated_turns"]
        == stats["split_groups"]
        == stats["cross_turn_occurrences"]
        == 1
    )
    assert (
        stats["matched_occurrences"]
        == stats["over_two_seconds"]
        == stats["output_hint_turns"]
        == 2
    )
    preflight = json.loads((final / "train.jsonl.preflight.json").read_bytes())
    assert preflight["source"] == str(train)
    origins = [
        json.loads(line) for line in (final / "origins.jsonl").read_bytes().splitlines()
    ]
    assert [o["train_line"] for o in origins] == list(range(1, 151))
    assert [
        (o["train_line"], o["source_batch_line"])
        for o in origins
        if o.get("source_batch") == "1230/new_data"
    ] == [(4, 7)]
    assert [
        (o["terms_batch"], o["term"], o["source_line"])
        for o in origins
        if o["source"] == "terms"
    ] == [(1, "甲", 1), (2, "乙", 1), (2, "乙", 2)]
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
    assert all(name == "entity" for name, _ in hints)
    assert [
        term
        for _, hint in hints
        for term in hint.removeprefix("Entity Reference: ")
        .removesuffix("\n<audio>")
        .split(", ")
    ] == ["Ascend P2", "Ascend P3", "华为云"]
    for turn, ref in enumerate(map(decode_chunk_ref, rows[0]["audios"]), 1):
        hint = rows[0]["messages"][2 * turn - 1]["content"]
        assert ("Ascend P2" in hint) == (ref["start"] == 0)
        assert ("华为云" in hint) == (ref["start"] <= 2 < ref["end"])
    assert replies["entity"].replace(DIRECT, "").replace(WAIT, "") == "".join(chunks)
    assert "呃" not in replies["plain"] and "我们出发" in replies["plain"]
    assert "呃，甲" in replies["old"] and "呃，乙" in replies["new"]
    assert "呃，乙" in replies["another"] and "已经出发" in replies["paired"]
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
    # Legacy migration, assembly and published output must all be ignored in place.
    legacy = [
        root / "entities/000000/done.json",
        root / ".assembling/progress.json",
        root / "final/train.jsonl",
    ]
    for path in legacy:
        path.parent.mkdir(parents=True)
        path.write_bytes(b'{"version":1}\n')
    v2 = root / "v2"
    cli("entities")
    assert (v2 / "entities/000000/done.json").is_file()
    assert (v2 / "unmatched_paths.jsonl").stat().st_size
    stats = json.loads((v2 / "summary.json").read_bytes())["entities"]
    assert (
        stats["status_duplicate_new"]
        == stats["status_missing_audio"]
        == stats["status_relocated"]
        == 1
    )
    assert stats["status_duplicate_old"] == 2
    wav.rename(hidden)
    cli("mix", success=False)
    assert not (v2 / "final").exists()
    partial = v2 / ".assembling"
    assert json.loads((partial / "progress.json").read_bytes())["done"] == 1
    # A crash can leave a suffix on just one of the two streams.
    with (partial / "train.jsonl").open("ab") as f:
        f.write(b'{"uncommitted":')
    hidden.rename(wav)
    cli("all")
    for path in legacy:
        assert path.read_bytes() == b'{"version":1}\n'
    rows = [json.loads(r) for r in (v2 / "final/train.jsonl").read_bytes().splitlines()]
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
    assert len((v2 / "final/origins.jsonl").read_bytes().splitlines()) == 6
