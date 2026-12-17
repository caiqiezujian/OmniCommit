"""Exercises the complete v3 data path with local WAVs and deterministic substitute MT output."""
import json
from contextlib import closing
from pathlib import Path
import random
import sqlite3
import sys
import wave

import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]
import build_history_intervention as build
import plan_history_mix as mix
import recast_1s
import translate_vllm as mt
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.sft_checks import validate_row


class Characters:
    all_special_ids = []

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def example(root, n=100):
    # Rejected lines count toward the denominator but never shift translation targets.
    with wave.open(str(root / "speech.wav"), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(32000 * 7))
    parts = ["明天上午", "九点出发。", "路上小心。", "准时到场。", "保持联络。"]
    spans = [dict(start_ms=turn*1000, end_ms=turn*1000+900, language="zh", speaker="spk1", text_plain=text)
             for turn, text in zip([0, 2, 3, 4, 5], parts)]
    text = "<zh><spk1>" + "".join(parts)
    obj = dict(audios=["speech.wav"], messages=[dict(role="assistant", content=text)],
               output=dict(segments=[dict(source_text=text)]), timestamps=[dict(start_ms=0, end_ms=5900, spans=spans)])
    source = root / "source.jsonl"
    source.write_text("{}\n" * (n // 5) + (mt.dump(obj) + "\n") * (n - n // 5), encoding="utf-8")
    clean = root / "clean"
    recast_1s.main([str(source), "--output-dir", str(clean)])
    return clean


def plans(path):
    files, fingerprint = mt.plan_files(path / "shards")
    assert len(files) == 16
    assert b"".join(f.read_bytes() for f in files) == (path / "input.txt").read_bytes()
    return list(mt.rows(files, fingerprint))


def translated(path):
    files, fingerprint = mt.plan_files(path / "shards")
    output = path / "vllm_translations"
    output.mkdir()
    with closing(sqlite3.connect(":memory:")) as db:
        info = mt.prepare(db, path / "shards", files, fingerprint, None, "test")
        db.execute("UPDATE jobs SET result='Travel.'")
        mt.merge(db, files, info, output)
    return output / "translated.jsonl"


def test_recast_sample_translate_and_rewrite(tmp_path, monkeypatch):
    root = example(tmp_path)
    path = tmp_path / "plan"
    stats = mix.plan(root, path, workers=2)
    assert stats["timestamp_rows"] == 100 and stats["train_rows"] == 80
    assert stats["by_mode"] == {"token": 3, "sentence": 5, "paragraph": 7}
    assert stats["target"] == stats["by_mode"]
    items = plans(path)
    assert len({sample["train_line"] for sample in items}) == len(items) == 15
    for item in items:
        assert item["timestamp_line"] == item["train_line"] + 20
        assert item["target_lang"] != "zh"
        assert 2 not in item["translation_turns"]
        if item["mode"] == "paragraph":
            assert item["translation_turns"] == [1, 3, 4, 5]
            assert item["recovery_turn"] == 6
        elif item["mode"] == "sentence":
            assert "".join(item["texts"]).count("。") == 1
            assert item["translation_turns"] in [[1, 3], [4], [5]]
        else:
            assert len(item["texts"]) == 1
    repeat = tmp_path / "repeat"
    mix.plan(root, repeat, workers=1)
    assert (path / "input.txt").read_bytes() == (repeat / "input.txt").read_bytes()
    trans = translated(path)
    original = root / "train.1000ms.jsonl"
    out = tmp_path / "sft" / "train.jsonl"
    monkeypatch.setattr(build, "worker_tokenizer", lambda _: Characters())
    report = build.build_dataset(original, trans, out, workers=1)
    assert report["by_mode"] == stats["by_mode"]
    assert report["alignment_version"] == 3 and report["intervention_rows"] == 15
    source = original.read_bytes().splitlines()
    rows = out.read_bytes().splitlines()
    assert len(rows) == len(source) == 80
    for n, (before, after) in enumerate(zip(source, rows), 1):
        orig, edited = json.loads(before), json.loads(after)
        validate_row(edited)
        if "history_intervention" not in edited:
            assert before == after
            continue
        meta = edited["history_intervention"]
        assert meta["train_line"] == n
        assert orig["audios"] == edited["audios"]
        assert orig["recast"] == edited["recast"]
        for j, (old, new) in enumerate(zip(orig["messages"], edited["messages"])):
            if j not in [2 * t for t in meta["masked_turns"]]:
                assert old == new
            elif meta["mode"] == "token":
                assert sum(a != b for a, b in zip(old["content"], new["content"])) == 1
                assert ord(new["content"][len(DIRECT) + meta["token_offset"]]) == meta["token_id"]
            else:
                assert new["content"] == DIRECT + "Travel."
    # Losing one translation and all safe token donors never drops an ASR training line.
    trans.write_bytes(b"".join(line for line in trans.read_bytes().splitlines(keepends=True)
                               if json.loads(line)["sample_id"] != next(p["sample_id"] for p in items
                                                                       if p["mode"] == "sentence")))
    monkeypatch.setattr(build, "exchange_token", lambda *args, **kwargs: None)
    report = build.build_dataset(original, trans, tmp_path / "other" / "x.jsonl", workers=1)
    assert report["missing_translations"] == 1 and report["token_skipped_no_candidate"] == 3
    assert report["unchanged_rows"] == 69 and report["by_mode"] == {"token": 0, "sentence": 4, "paragraph": 7}


def test_integrity_refuses_changed_training_and_forged_translation(tmp_path):
    root = example(tmp_path, 20)
    path = tmp_path / "plan"
    mix.plan(root, path, workers=1, percentages=(0, 10, 20))
    original = root / "train.1000ms.jsonl"
    trans = translated(path)
    output = tmp_path / "test" / "x.jsonl"
    actual = trans.read_bytes()
    with pytest.raises(ValueError, match="legacy-plan"):
        build.build_dataset(original, trans, output, workers=1, legacy_plan=True)
    trans.write_bytes(actual.replace(b'"sentence"', b'"token"', 1))
    with pytest.raises(ValueError, match="译文与新计划不符"):
        build.build_dataset(original, trans, output, workers=1)
    trans.write_bytes(actual)
    build.build_dataset(original, trans, tmp_path / "good" / "x.jsonl", workers=2)
    missing = next(i for i in range(16) if i+1 not in {p["train_line"] for p in plans(path)})
    lines = original.read_bytes().splitlines(keepends=True)
    lines[missing] = lines[missing].replace("明天".encode(), "今天".encode())
    original.write_bytes(b"".join(lines))
    with pytest.raises(ValueError, match="完整文件校验"):
        build.build_dataset(original, trans, output, workers=1)
    assert not output.exists()
    with pytest.raises(ValueError, match="turns.jsonl"):
        mix.plan(root, tmp_path / "bad", workers=1)


def test_worker_loads_local_asr_tokenizer_and_keeps_one_id(tmp_path):
    hf = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models

    root = example(tmp_path, 20)
    path = tmp_path / "plan"
    mix.plan(root, path, workers=1, percentages=(10, 0, 0))
    trans = translated(path)
    alphabet = sorted(set("".join("".join(item["texts"]) for item in plans(path)) + "Travel."))
    vocab = {piece: i for i, piece in enumerate(["[UNK]"] + alphabet)}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="[UNK]"))
    backend.decoder = decoders.Fuse()
    tokenizer_dir = tmp_path / "asr"
    hf.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]").save_pretrained(tokenizer_dir)
    original = root / "train.1000ms.jsonl"
    out = tmp_path / "trained" / "train.jsonl"
    report = build.build_dataset(original, trans, out, workers=2, asr_tokenizer=tokenizer_dir)
    assert report["by_mode"] == {"token": 2, "sentence": 0, "paragraph": 0}
    tokenizer = build.load_tokenizer(tokenizer_dir)
    for before, after in zip(original.read_bytes().splitlines(), out.read_bytes().splitlines()):
        if before == after:
            continue
        row = json.loads(after)
        meta = row["history_intervention"]
        m = 2 * meta["masked_turns"][0]
        source, changed = [tokenizer.encode(x["messages"][m]["content"], add_special_tokens=False)
                           for x in (json.loads(before), row)]
        assert source[1 + meta["token_offset"]] == meta["original_token_id"]
        source[1 + meta["token_offset"]] = meta["token_id"]
        assert source == changed


def test_barriers_and_sentence_boundaries():
    outputs = ["九点见。", SPK_CHANGE+"See you.", None, "Meet at ", "9.30 pm.", "OK!", "Wait.",
               "Ready?"+SPK_CHANGE+"出发。", "下一句。"]
    index = dict(languages=["zh", "eng"], turn_languages=["zh", "en", None, "en", "en", "en", "en", None, "zh"])
    messages = [{}]
    for body in outputs:
        messages.extend([{}, dict(content=WAIT if body is None else DIRECT+body)])
    row = dict(recast=dict(chunk_ms=1000), messages=messages, audios=outputs)
    direct, pools = mix.candidates(row, index)
    assert [[(direct[a][0], direct[b][0]) for a, b in pool] for pool in pools] == [
        [(4, 4), (5, 5), (6, 6)], [(4, 5), (6, 6)], [(4, 6)]]
    for code in ("ar", "th", "ara", "arb", "tha", "ar-EG"):
        assert mix.candidates(row, dict(index, languages=["en", "zh", code]))[1] == [[], [], []]


def test_quota_and_assignment():
    assert mix.quota(100, (3, 5, 7)) == [3, 5, 7]
    assert sum(mix.quota(3838697, (3, 5, 7))) == 575805
    rng = random.Random(22)
    for _ in range(200):
        choices = [rng.randrange(8) for _ in range(rng.randrange(1, 50))]
        goals = [rng.randrange(17) for _ in range(3)]
        work = bytearray(choices)
        n = mix.assign(work, goals, 32)
        # The least cut of the eight possible subsets of mode nodes bounds the number of edits.
        assert sum(n) == min(sum(g for i, g in enumerate(goals) if not m & (1 << i)) +
                             sum(bool(m & group) for group in choices) for m in range(8))
        assert all(x <= y for x, y in zip(n, goals))
        assert all(flag == 0 or mask & (1 << (flag-1)) for mask, flag in zip(choices, work))


@pytest.mark.parametrize("body", ["，", "2026", " ... "])
def test_numeric_or_punctuation_is_not_a_recovery_target(body):
    row = dict(recast=dict(chunk_ms=1000), messages=[{}, {}, {"content": DIRECT + "你好。"},
               {}, {"content": DIRECT + body}, {}, {"content": DIRECT + "明天见。"}], audios=[1, 2, 3])
    assert mix.candidates(row, dict(languages=["zh"], turn_languages=["zh"] * 3))[1] == [[], [], []]
