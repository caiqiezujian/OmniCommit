"""Inject only completed translations, in final SFT turn and physical line order."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_plan_translation import DIRECT, SPK_CHANGE, WAIT, lines, stamps, train, write
import build_history_intervention as builder
import translate_pipeline as pipeline
from fourth_asr.sft_checks import read_tokens, validate_row


def token_file(path):
    return Path(str(path) + ".tokens.txt")


def example(path, line, sample, *, open_end=False):
    replies = [DIRECT + "几点开会？", DIRECT + SPK_CHANGE + "내일 ", WAIT,
               DIRECT + "아홉 시에.", WAIT, DIRECT + "회의실은 2층이에요.", DIRECT + "늦지 마세요"]
    row = train(path, replies, widths=[1, 3, 1, 2, 1, 1, 1], open_end=open_end)
    task = dict(sample_id=sample, train_line=line, timestamp_line=20 + sample,
                source_audio=str(path), match="exact_path", languages=["ko", "zh"],
                source_lang="ko", target_lang="zh", translation_turns=[2, 4], speaker_change_turns=[2],
                texts=["내일 ", "아홉 시에."], translations=["明天 ", "九点。"],
                recovery_turn=6, recovery_text="회의실은 2층이에요.")
    return row, task


def training_file(root, rows):
    path = write(root / "train.jsonl", rows)
    token_file(path).write_bytes(f"{WAIT}\n{DIRECT}\n{SPK_CHANGE}\n".encode())
    return path


def test_cli_accepts_pipeline_plan_with_noisy_source_and_no_recast(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "ALIGNED_HISTORY", False)
    noisy = tmp_path / "noise" / "acoustic_one.wav"
    row = train(noisy, [DIRECT + "Hello!", WAIT, DIRECT + "See you."])
    del row["recast"]
    source = training_file(tmp_path, [row])
    annotations = [stamps(tmp_path / "one.wav", ("en", "Hello!"), ("en", "See you."))]
    monkeypatch.setattr(pipeline, "TRAIN_JSONL", source)
    monkeypatch.setattr(pipeline, "TIMESTAMP_JSONL", write(tmp_path / "timestamps.jsonl", annotations))
    monkeypatch.setattr(pipeline, "PERCENT", 100)
    monkeypatch.setattr(pipeline, "target_language", lambda *_: "zh")
    plan_dir = tmp_path / "plan"
    pipeline.prepare(plan_dir)
    item, = lines(plan_dir / "input.txt")
    assert item["source_audio"] == str(noisy) and item["translation_turns"] == [1]
    translated = write(plan_dir / "translated.jsonl", [dict(item, translations=["你好！"])])
    output = tmp_path / "train.intervention.jsonl"
    tokens = token_file(source).rename(tmp_path / "tokens.txt")
    result = subprocess.run(
        [sys.executable, "-X", "utf8", builder.__file__, str(source), str(translated), str(output),
         "--tokens-file", str(tokens), "--workers", "1", "--legacy-plan"],
        cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    actual, = lines(output)
    assert actual["history_intervention"] == dict(source_lang="en", target_lang="zh",
                                                  masked_turns=[1], recovery_turn=3)
    assert actual["messages"][2]["content"] == DIRECT + "你好！"
    assert actual["messages"][3:] == row["messages"][3:]
    assert token_file(output).read_bytes() == tokens.read_bytes()
    stats = json.loads((output.parent / "intervention_stats.json").read_text(encoding="utf-8"))
    assert Path(stats["output_jsonl"]) == output
    assert stats["first_intervention_offset"] == 0 and stats["first_plain_offset"] is None


def test_sparse_successes_in_place_parallel_match_serial(tmp_path, monkeypatch):
    a, first = example(tmp_path / "a.wav", 3, 2)
    b, second = example(tmp_path / "b.wav", 5, 4, open_end=True)
    untouched = train(tmp_path / "c.wav", [WAIT, DIRECT + "Hello!"])
    source = training_file(tmp_path, [untouched, a, untouched, b])
    # Physical line numbers include blank lines. A skipped translation leaves its training row intact.
    raw = source.read_bytes().splitlines(keepends=True)
    raw[0] = b"   " + raw[0]
    raw.insert(1, b"\n")
    source.write_bytes(b"".join(raw))
    translated = write(tmp_path / "translated.jsonl", [first, second])
    inputs = [source, token_file(source), translated]
    before = [p.read_bytes() for p in inputs]
    inventory = read_tokens(token_file(source))
    monkeypatch.setattr(builder, "BATCH_BYTES", 256)
    outputs = []
    for workers in (1, 2):
        output = tmp_path / str(workers) / "train.intervention.jsonl"
        output.parent.mkdir()
        report = builder.build_dataset(source, translated, output, workers=workers, legacy_plan=True)
        stats = json.loads((output.parent / "intervention_stats.json").read_text(encoding="utf-8"))
        for key, value in dict(train_rows=4, intervention_rows=2, unchanged_rows=2, masked_turns=4).items():
            assert report[key] == stats[key] == value
        assert token_file(output).read_bytes() == before[1]
        outputs.append(output.read_bytes())
        actual = outputs[-1].splitlines(keepends=True)
        assert len(actual) == len(raw)
        assert Path(stats["output_jsonl"]) == output
        assert stats["first_plain_offset"] == 0
        assert stats["first_intervention_offset"] == len(raw[0]) + len(raw[1])
        for i in (0, 1, 3):
            assert actual[i] == raw[i]
        for original, task in ((a, first), (b, second)):
            expected = deepcopy(original)
            expected["messages"][4]["content"] = DIRECT + SPK_CHANGE + "明天 "
            expected["messages"][8]["content"] = DIRECT + "九点。"
            expected["history_intervention"] = dict(source_lang="ko", target_lang="zh",
                                                   masked_turns=[2, 4], recovery_turn=6)
            result = json.loads(actual[task["train_line"] - 1])
            assert result == expected
            validate_row(result, inventory)
        with pytest.raises(FileExistsError):
            builder.build_dataset(source, translated, output, workers=workers, legacy_plan=True)
        assert output.read_bytes() == outputs[-1]
    assert outputs[0] == outputs[1]
    assert [p.read_bytes() for p in inputs] == before


@pytest.mark.parametrize("change", [
    {"source_audio": "wrong.wav"}, {"train_line": 3}, {"texts": ["내일 ", "incorrect"]},
    {"speaker_change_turns": []}, {"translation_turns": [2, 3]}, {"translation_turns": [2, 2]},
    {"recovery_turn": 4}, {"recovery_turn": 7, "recovery_text": "늦지 마세요"},
    {"recovery_text": "incorrect"}, {"translations": ["one"]}, {"translations": ["明天 ", "   "]},
    {"translations": ["明天 ", SPK_CHANGE + "九点。"]}, {"translations": ["明天 ", "<|im_end|>"]},
    {"target_lang": "ko"}, "duplicate", "reversed", "already_injected",
])
def test_reject_bad_join_or_unsafe_translation_without_partial_outputs(tmp_path, change):
    a, first = example(tmp_path / "a.wav", 1, 1)
    b, second = example(tmp_path / "b.wav", 2, 2)
    tasks = [first, second]
    if change == "duplicate":
        tasks.append(dict(second, sample_id=3))
    elif change == "reversed":
        tasks.reverse()
    elif change == "already_injected":
        b["history_intervention"] = dict(source_lang="ko", target_lang="zh",
                                         masked_turns=[2, 4], recovery_turn=6)
    else:
        second.update(change)
    source = training_file(tmp_path, [a, b])
    translated = write(tmp_path / "translated.jsonl", tasks)
    output = tmp_path / "train.intervention.jsonl"
    before = source.read_bytes()
    with pytest.raises(ValueError):
        builder.build_dataset(source, translated, output, workers=1, legacy_plan=True)
    assert source.read_bytes() == before
    assert not any(p.exists() for p in (output, token_file(output), tmp_path / "intervention_stats.json"))
