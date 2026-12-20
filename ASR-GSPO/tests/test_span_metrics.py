"""Cross-check the offline score report and the rank-local training counters."""
import argparse
from collections import Counter
import json
from types import SimpleNamespace
import wave

import pytest

import evaluate
from asr_gspo import metrics
from asr_gspo.protocol import SPK_CHANGE, WAIT, initial_messages
from fourth_asr.training_prompt import FOCUSED_SPEAKER_DIGITS, LEGACY_SPEAKER_DIGITS
from .test_asr_rewards import task, turns


@pytest.mark.parametrize("language,speaker,cohort", [
    ([], [], "none"), ([2], [], "language_only"), ([], [2], "speaker_only"), ([2], [2], "both")
])
def test_boundary_cohort_uses_physical_changes(language, speaker, cohort):
    row = dict(bucket="general", language_changes=language, physical_speaker_changes=speaker,
               speaker_changes=language or speaker, speaker_scorable=True)
    assert evaluate.evaluation_groups(row) == ("all", "general", "boundary/" + cohort)


def test_replay_and_tensorboard_agree(tmp_path, monkeypatch):
    example = task([("zh", "开始"), ("en", "Hello again")], seconds=4,
                   anchors=[("开始", 0, 800), ("Hello", 1100, 1900), ("again", 2100, 2900)])
    example.update(id="x", bucket="switch", timing_mode="span-first", speaker_scorable=True,
                   speaker_changes=[2], physical_speaker_changes=[], language_changes=[2])
    candidates = [
        turns(example, {1: "开始", 2: SPK_CHANGE + "Hello ", 3: "again"}),
        turns(example, {1: "开始", 2: SPK_CHANGE + "你好 ", 4: "again"}),
        turns(example, {1: "开始" + SPK_CHANGE + "Hello ", 3: "again"}),
        turns(example, {})[:1],  # incomplete trajectories are invalid and add no opportunities
    ]
    args = argparse.Namespace(command="replay", dataset=tmp_path / "tasks.jsonl", traces=tmp_path / "traces.jsonl",
                              output=tmp_path / "scores.jsonl", reward_mode="quality_latency",
                              switch_grace_turns=4, limit=None)
    args.dataset.write_text(json.dumps({"asr_task": json.dumps(example)}), encoding="utf-8")
    args.traces.write_text("".join(json.dumps({"task_id": "x", "turns": tr}) + "\n" for tr in candidates),
                           encoding="utf-8")
    report = evaluate.evaluate(args)
    summary = report["all"]
    assert summary == report["boundary/language_only"]
    assert summary["cases"] == 4 and summary["invalid"] == 1 and summary["switch_grace_turns"] == 1
    assert summary["switch_first_spans"] == 3 and summary["switch_first_accuracy"] == 2 / 3
    assert summary["switch_recovery_opportunities"] == 1 and summary["switch_next_recovery_rate"] == 1
    assert summary["early_timed_units"] == 1 and summary["early_timed_rate"] == 1 / 9
    assert summary["late_timed_units"] == 1 and summary["late_timed_rate"] == 1 / 7

    scores = [r["score"] for r in evaluate.read_jsonl(args.output)]
    for rank, data in enumerate([scores[:1], scores[1:]]):
        monkeypatch.setenv("RANK", str(rank))
        monkeypatch.setattr(metrics, "TOTALS", Counter())
        metrics.publish_metrics(tmp_path, data)
    logs = {}
    metrics.update_logs({}, metrics.snapshots(tmp_path), logs)
    for name in (*metrics.SPAN_FIELDS, "switch_first_accuracy", "switch_next_recovery_rate",
                 "early_timed_rate", "late_timed_rate"):
        assert logs["asr_" + name] == summary[name]
    assert logs["asr_local_penalty"] == summary["mean_valid_local_penalty"]


def test_no_opportunities_do_not_report_zero_accuracy():
    summary = evaluate.summarize(Counter(), Counter(), Counter())
    logs = {}
    metrics.update_logs({}, {"rank0": Counter(trajectories=2, valid=2)}, logs)
    for name in ("switch_first_accuracy", "switch_next_recovery_rate", "early_timed_rate", "late_timed_rate"):
        assert summary[name] is None
        assert "asr_" + name not in logs


def test_model_eval_upgrades_known_legacy_prompt_and_rejects_stale_span_first(tmp_path):
    wav = tmp_path / "one.wav"
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(32000))
    row = {"messages": initial_messages()}
    row["messages"][0]["content"] = LEGACY_SPEAKER_DIGITS
    example = dict(id="one", audio_path=str(wav), chunks=[dict(start_seconds=0, end_seconds=1, input_seconds=1)])
    seen = []

    def generate(messages, audios):
        seen.append(messages[0]["content"])
        return {"text": WAIT}

    backend = SimpleNamespace(generate=generate)
    evaluate.model_turns(backend, row, example)
    assert seen == [FOCUSED_SPEAKER_DIGITS] * 2
    with pytest.raises(ValueError, match="unexpected Fourth prompt"):
        evaluate.model_turns(backend, row, dict(example, timing_mode="span-first"))
    assert len(seen) == 2
