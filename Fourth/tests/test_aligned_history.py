"""从未延迟的训练行到单轮译文回填。只使用合成音频引用和离线译文。"""
from copy import deepcopy
import json
from pathlib import Path
import random
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_build_history_intervention import training_file, token_file
from test_plan_translation import DIRECT, SPK_CHANGE, WAIT, lines, stamps, train, write
import build_history_intervention as builder
import translate_pipeline as pipeline
import translate_vllm as mt


def select(row, annotation):
    refs = []
    _, replies = pipeline.read_training(row, audio_refs=refs)
    return pipeline.aligned_plan(replies, refs, annotation, random.Random(3))


def bilingual(path, **kwargs):
    row = train(path, [DIRECT + "明天呢？", DIRECT + SPK_CHANGE + "오전에 ",
                       DIRECT + "만나요.", WAIT, DIRECT + SPK_CHANGE + "好的。"], **kwargs)
    ann = stamps(path, ("zh", "明天呢？"), ("ko", "오전에 "), ("ko", "만나요."), ("zh", "好的。"))
    ann["timestamps"][-1].update(start_ms=4150, end_ms=4900)
    ann["timestamps"][1].update(start_ms=1005, end_ms=1999)
    return row, ann


def test_switch_one_history_turn_and_next_original(tmp_path):
    row, ann = bilingual(tmp_path / "meeting.wav")
    plan = select(row, ann)
    assert (plan["source_lang"], plan["target_lang"]) == ("ko", "zh")
    assert plan["translation_turns"] == plan["speaker_change_turns"] == [2]
    assert plan["texts"] == ["오전에 "]
    assert (plan["recovery_turn"], plan["recovery_text"]) == (3, "만나요.")
    assert plan["alignment"] == dict(version=2, speaker="spk2", previous_lang="zh",
        used_previous_lang=True, history=dict(index=2, speech_ms=[1005, 1999], audio_ms=[1000, 2000]),
        recovery=dict(index=3, speech_ms=[2000, 3000], audio_ms=[2000, 3000]))


def test_same_flat_text_with_shifted_boundaries_is_not_a_match(tmp_path):
    path = tmp_path / "crossed.wav"
    row = train(path, [DIRECT + "aa", DIRECT + "bbb", DIRECT + "ccc"])
    ann = stamps(path, ("en", "aab"), ("en", "bb"), ("en", "ccc"))
    # The old whole-recording test passes even though the first two turns moved a character.
    assert pipeline.align_replies(pipeline.read_training(row)[1], ann)[1] == ["en"]
    with pytest.raises(pipeline.Skip, match="timestamp_text_boundary"):
        select(row, ann)


@pytest.mark.parametrize("kind", ["ambiguous", "unknown", "speaker", "change", "ar", "th", "earlier",
                                 "late", "cross", "overlap", "negative", "unknown_time", "mixed", "wait"])
def test_unsafe_pairs_are_ineligible(tmp_path, kind):
    path = tmp_path / "a.wav"
    row, ann = bilingual(path)
    first, hist, rec, last = ann["timestamps"]
    if kind == "ambiguous":
        hist["speakers"] = ["spk2", "spk3"]
    if kind == "unknown":
        hist["speaker"] = "?"
    if kind == "speaker":
        rec.update(speaker="spk3", source_text="<ko><spk3>만나요.")
    if kind == "change":
        row["messages"][6]["content"] = DIRECT + SPK_CHANGE + "만나요."
    if kind in ("ar", "th"):
        last["spans"] = [dict(language=kind)]
    if kind == "earlier":
        first["end_ms"] = 1001
    if kind == "late":
        last["start_ms"] = 2900
    if kind == "cross":
        hist["start_ms"] = 900
    if kind == "overlap":
        rec["end_ms"] = 3001
    if kind == "negative":
        rec["end_ms"] = 1800
    if kind == "unknown_time":
        hist.pop("start_ms")
    if kind == "mixed":
        row["messages"][4]["content"] = DIRECT + "오" + SPK_CHANGE + "전에 "
    if kind == "wait":
        row = train(path, [DIRECT + "明天呢？", DIRECT + SPK_CHANGE + "오전에 ", WAIT,
                           DIRECT + "만나요.", DIRECT + SPK_CHANGE + "好的。"])
        rec.update(start_ms=3000, end_ms=3950)
    with pytest.raises(pipeline.Skip):
        select(row, ann)


def test_real_ref_duration_and_repeated_phrases(tmp_path):
    path = tmp_path / "varied.wav"
    row = train(path, [WAIT, DIRECT + "好。", DIRECT + "好。"], widths=[1, 3, 2], open_end=True)
    del row["recast"]
    ann = stamps(path, ("zh", "好。"), ("zh", "好。"))
    ann["timestamps"][0].update(start_ms=1040, end_ms=3920)
    ann["timestamps"][1].update(start_ms=4100, end_ms=5940)
    item = select(row, ann)
    assert item["translation_turns"] == [2]
    assert item["alignment"]["history"]["audio_ms"] == [1000, 4000]
    assert item["alignment"]["recovery"]["audio_ms"] == [4000, 6000]
    ann["timestamps"][1]["end_ms"] = 6001
    with pytest.raises(pipeline.Skip):
        select(row, ann)


def prepare(tmp_path, monkeypatch, workers=1, n=3):
    pairs = [bilingual(tmp_path / f"{i}.wav") for i in range(n)]
    rows, ann = zip(*pairs)
    noisy = bilingual(tmp_path / "noise" / "acoustic_0.wav")[0]
    source = training_file(tmp_path, [*rows, noisy])
    annotation = write(tmp_path / "ts.jsonl", list(reversed(ann)))
    for key, value in dict(TRAIN_JSONL=source, TIMESTAMP_JSONL=annotation, PERCENT=100, SAMPLE_WORKERS=workers,
                           SAMPLE_BLOCK_BYTES=600, ALIGNED_HISTORY=True).items():
        monkeypatch.setattr(pipeline, key, value)
    root = tmp_path / "plan"
    pipeline.prepare(root)
    return source, root, lines(root / "input.txt")


def test_deterministic_workers_quota_and_unique_noisy_sources(tmp_path, monkeypatch):
    _, root, plans = prepare(tmp_path, monkeypatch, workers=3, n=5)
    assert len(plans) == len({r["timestamp_line"] for r in plans}) == 5
    assert all(r["translation_turns"] == [2] for r in plans)
    stats = json.loads((root / "stats.json").read_text(encoding="utf-8"))
    assert stats["previous_language_rows"] == stats["translation_texts"] == 5
    assert stats["directions"] == {"ko->zh": 5}
    monkeypatch.setattr(pipeline, "SAMPLE_WORKERS", 1)
    monkeypatch.setattr(pipeline, "SAMPLE_BLOCK_BYTES", 1 << 20)
    other = tmp_path / "serial"
    pipeline.prepare(other)
    for name in ("input.txt", "stats.json", "sampled_train.jsonl", "manifest.json"):
        assert (root / name).read_bytes() == (other / name).read_bytes()


def test_cli_refuses_forced_wait_and_preserves_source(tmp_path):
    row, ann = bilingual(tmp_path / "delay.wav", deferred=(2,))
    source = training_file(tmp_path, [row])
    annotation = write(tmp_path / "timestamp.jsonl", [ann])
    output = tmp_path / "plan"
    cmd = [sys.executable, "-X", "utf8", pipeline.__file__, str(source), str(annotation), str(output),
           "--workers", "1", "--percent", "100"]
    result = subprocess.run(cmd, capture_output=True, encoding="utf-8", timeout=30)
    assert result.returncode and "switch_deferred" in result.stdout + result.stderr
    assert not (output / "input.txt").exists() and lines(source) == [row]
    row["recast"]["events"] = []
    write(source, [row])
    result = subprocess.run(cmd, capture_output=True, encoding="utf-8", timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert lines(output / "input.txt")[0]["alignment"]["version"] == 2


def test_invalid_unselected_training_line_is_reported_before_translation(tmp_path, monkeypatch):
    source, _, _ = prepare(tmp_path, monkeypatch)
    # Physical line numbers must include empty lines even across sampling blocks.
    with source.open("ab") as f:
        f.write(b'\n{"bad":1}{"joined":2}\n')
    output = tmp_path / "bad"
    with pytest.raises(pipeline.Problem, match="训练集第 6 行.*Extra data"):
        pipeline.prepare(output)
    assert not output.exists()


def test_default_percent_uses_all_timestamp_rows_with_shortfall(tmp_path, monkeypatch):
    prepare(tmp_path, monkeypatch, n=2)
    more = [stamps(tmp_path / f"missing-{n}.wav", ("en", "unmatched")) for n in range(18)]
    stamps_file = pipeline.TIMESTAMP_JSONL
    write(stamps_file, lines(stamps_file) + more)
    monkeypatch.setattr(pipeline, "PERCENT", 15)
    root = tmp_path / "quota"
    report = pipeline.prepare(root)
    assert (report["requested"], report["selected"]) == (3, 2)
    assert json.loads((root / "stats.json").read_text(encoding="utf-8"))["shortfall"] == 1


def test_reuse_old_translations_only_by_direction_and_text_and_preserve_order(tmp_path, monkeypatch):
    source, root, plans = prepare(tmp_path, monkeypatch)
    old = write(tmp_path / "old.jsonl", [
        dict(sample_id=1, source_lang="ko", target_lang="en", texts=["오전에"], translations=["morning"]),
        dict(sample_id=2, source_lang="ko", target_lang="zh", texts=["오후에"], translations=["下午"]),
        dict(sample_id=3, source_lang="ko", target_lang="zh", texts=["오전에"], translations=["오전에"]),
        dict(sample_id=424, source_lang="ko", target_lang="zh", texts=["내일", "오전에"],
             translations=["明天", "上午"])])
    monkeypatch.setattr(mt, "language_detector", lambda: None)
    monkeypatch.setattr(mt, "translate", lambda *_: pytest.fail("unnecessary model load"))
    monkeypatch.setattr(sys, "argv", [mt.__file__, str(root / "shards"), "--reuse-translations", str(old)])
    assert mt.main() == mt.main() == 0
    translated = root / "vllm_translations" / "translated.jsonl"
    results = lines(translated)
    assert results == [dict(p, translations=["上午 "]) for p in plans]
    write(translated, [results[0], results[2]])  # 一个翻译失败，跳过它的编号。
    sft = root / "sft" / "train.jsonl"
    report = builder.build_dataset(source, translated, sft, workers=2)
    assert report["alignment_version"] == 2
    assert report["masked_turns"] == report["intervention_rows"] == 2
    assert token_file(source).read_bytes() == token_file(sft).read_bytes()
    expected = lines(source)
    for p in [plans[0], plans[2]]:
        record = expected[p["train_line"] - 1]
        record["messages"][4]["content"] = DIRECT + SPK_CHANGE + "上午 "
        record["history_intervention"] = dict(source_lang="ko", target_lang="zh",
            train_line=p["train_line"], timestamp_line=p["timestamp_line"], masked_turns=[2], recovery_turn=3)
    assert lines(sft) == expected


@pytest.mark.parametrize("bad", ["old", "wrong_row", "direction", "altered_plan", "timing", "damaged",
                                 "unsafe", "shorter_train"])
def test_cross_plan_and_audio_changes_fail_before_publish(tmp_path, monkeypatch, bad):
    source, root, plans = prepare(tmp_path, monkeypatch)
    item = dict(deepcopy(plans[0]), translations=["上午 "])
    if bad == "old":
        item.pop("alignment")
    if bad == "wrong_row":
        rows = lines(source)
        rows[item["train_line"]-1]["messages"][0]["content"] += " "
        write(source, rows)
    if bad == "direction":
        item["target_lang"] = "en"
    if bad == "altered_plan":
        item["recovery_text"] += "!"
    if bad == "timing":
        item["alignment"]["history"]["audio_ms"][1] += 1
    if bad == "damaged":
        write(root / "input.txt", plans[:-1])
    if bad == "unsafe":
        item["translations"] = ["上\n午"]
    if bad == "shorter_train":
        write(source, lines(source)[:-1])
    translated = write(root / "translated.jsonl", [item])
    output = root / "train.intervention.jsonl"
    with pytest.raises(ValueError):
        builder.build_dataset(source, translated, output, workers=1)
    assert not output.exists() and not token_file(output).exists()
