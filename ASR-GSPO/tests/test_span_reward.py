"""Streaming reward contracts for the span-first partition of Fourth SFT."""

import json
from types import SimpleNamespace
import wave

import pytest

from asr_gspo.data import prepare_record
from asr_gspo.protocol import DIRECT, SPK_CHANGE as M, WAIT
from asr_gspo.reward import score_trajectory
from .test_asr_rewards import task, turns


def sample(spans, anchors, markers=(), seconds=5):
    t = task(spans, seconds=seconds, anchors=anchors)
    t.update(timing_mode="span-first", speaker_scorable=True, speaker_changes=list(markers))
    return t


def score(t, emissions, **kwargs):
    return score_trajectory(t, turns(t, emissions), **kwargs)


def test_only_language_change_can_wait_and_never_twice():
    anchors = [("几点", 100, 800), ("九点", 1000, 1800)]
    speaker = sample([("zh", "几点九点")], anchors, [2])
    language = sample([("zh", "几点"), ("ko", "아홉")], [anchors[0], ("아홉", 1000, 1800)], [2])
    a = score(speaker, {1: "几点", 2: M + "九点"})
    b = score(speaker, {1: "几点", 3: M + "九点"})
    c = score(language, {1: "几点", 2: M + "아홉"})
    d = score(language, {1: "几点", 3: M + "아홉"})
    e = score(language, {1: "几点", 4: M + "아홉"}, switch_grace_turns=4)
    assert a["reward"] == c["reward"] == d["reward"] == 1
    assert b["reward"] == e["reward"] < 1
    assert b["late_timed_units"] == 1 and b["switch_grace_used_units"] == 0
    assert d["switch_grace_used_units"] == 1 and d["late_timed_units"] == 0
    assert d["extra_wait_ms_histogram"] == {0: 1, 1000: 1}
    assert d["excess_wait_ms_histogram"] == {0: 2}
    assert e["switch_grace_turns"] == 1
    assert score(language, {1: "几点", 3: M + "아홉"}, switch_grace_turns=0)["reward"] < 1
    assert score(speaker, {1: "几点", 5: M + "九点"})["reward"] < b["reward"]
    assert score(speaker, {1: "几点", 5: M + "九点"}, mode="quality")["reward"] == 1


def test_switch_onset_in_an_earlier_chunk_gets_no_second_allowance():
    t = sample([("zh", "好"), ("en", "yes")], [("好", 0, 200), ("yes", 900, 1800)], [1])
    assert score(t, {1: "好", 2: M + "yes"})["reward"] == 1
    late = score(t, {1: "好", 3: M + "yes"})
    assert late["switch_grace_used_units"] == 0 and late["reward"] < 1
    # No exact timing for the internal switch in a coarse parent.
    t["alignment"] = [dict(text="好yes", char_start=0, char_end=4, start_ms=100, end_ms=800)]
    parent = score(t, {1: "好", 2: M + "yes"})
    assert parent["switch_first_spans"] == parent["switch_grace_used_units"] == 0
    assert parent["reward"] < 1 and parent["timed_units"] == 1


@pytest.mark.parametrize("lang,expected", [("zh", 1), ("en", 0)])
def test_only_last_marker_in_one_round_can_be_held(lang, expected):
    t = sample([("zh", "甲"), ("en", "yes "), (lang, "乙")],
               [("甲", 0, 250), ("yes", 300, 550), ("乙", 600, 950)], [1, 5])
    held = score(t, {1: "甲", 2: M + "yes " + M + "乙"})
    assert held["switch_grace_used_units"] == expected
    assert held["late_timed_units"] == 2 - expected
    assert held["reward"] < 1


def test_overlap_release_order_does_not_charge_impossible_delay():
    t = sample([("zh", "还没说完"), ("en", "yes")],
               [("还没说完", 0, 1800), ("yes", 300, 700)], [4])
    assert score(t, {2: "还没说完" + M + "yes"})["reward"] == 1
    assert score(t, {2: "还没说完", 3: M + "yes"})["reward"] < 1


def test_early_prefix_or_whole_span_costs_once_and_never_earns_a_speed_bonus():
    t = sample([("en", "the new budget")], [("the new budget", 1000, 2700)])
    timely = score(t, {2: "the new ", 3: "budget"})
    prefix = score(t, {1: "the ", 3: "new budget"})
    first_letter = score(t, {1: "t", 3: "he new budget"})
    whole = score(t, {1: "the new budget"})
    too_soon = score(t, {2: "the new budget"})
    late = score(t, {5: "the new budget"})
    assert timely["reward"] == 1
    assert prefix["early_units"] == 1 and whole["early_units"] == 3
    assert first_letter["reward"] == prefix["reward"]
    assert prefix["reward"] == whole["reward"] == too_soon["reward"] < late["reward"] < 1
    assert prefix["early_timed_units"] == 1 and prefix["timing_cost"] == 1.
    assert prefix["delay_samples"] == 0
    assert prefix["latency_penalty"] < 1 / prefix["reference_characters"]


def test_switch_original_followup_recovery_and_quality_floor():
    t = sample([("zh", "现在"), ("ko", "오늘 갑니다")],
               [("现在", 0, 700), ("오늘", 1200, 1600), ("갑니다", 2200, 2700)], [2])
    good = score(t, {1: "现在", 3: M + "오늘 갑니다"})
    fixed = score(t, {1: "现在", 3: M + "今天 갑니다"})
    wrong = score(t, {1: "现在", 3: M + "今天出发"})
    omitted = score(t, {1: "现在"})
    empty = score(t, {})
    invalid = score(t, {1: "现在", 2: M})
    assert good["switch_first_spans"] == good["switch_first_correct"] == 1
    assert good["switch_recovery_opportunities"] == 0
    assert fixed["switch_first_correct"] == 0
    assert fixed["switch_recovery_opportunities"] == fixed["switch_next_recovered"] == 1
    assert wrong["switch_next_recovered"] == omitted["switch_next_recovered"] == 0
    assert good["reward"] > fixed["reward"] > wrong["reward"] > empty["reward"] > invalid["reward"]
    assert good["reward"] > omitted["reward"] > empty["reward"]
    assert empty["reward"] == -2.5 and invalid["reward"] == -3
    assert omitted["timing_cost"] == 0 and omitted["timing_missing_or_early_units"] == 2
    assert omitted["quality"] - omitted["reward"] == pytest.approx(
        max(omitted["language_penalty"], omitted["speaker_penalty"]))
    assert omitted["speaker_penalty"] > 0 and omitted["language_penalty"] > 0


def test_no_recovery_credit_from_a_different_language_or_a_shared_number():
    t = sample([("zh", "开始"), ("en", "42 apples"), ("zh", "结束")],
               [("开始", 0, 500), ("42", 700, 800), ("apples", 1200, 1500), ("结束", 2100, 2900)],
               [2, 11])
    r = score(t, {1: "开始", 2: M + "42 苹果", 3: M + "结束"})
    assert r["switch_first_spans"] == 2 and r["switch_first_correct"] == 1
    assert r["switch_recovery_opportunities"] == 0


def test_late_exact_text_beats_a_one_character_error():
    text = "背景" * 100 + "今天开会"
    t = sample([("zh", text)], [(text, 0, 900)], seconds=60)
    late = score(t, {60: text})
    wrong = score(t, {1: text[:-1] + "汇"})
    assert 1 > late["reward"] > wrong["reward"]
    assert late["timed_units"] == 1 and late["delay_p95_seconds"] == 59


def test_sft_recast_and_span_scorer_agree_on_the_same_stream(tmp_path):
    with wave.open(str(tmp_path / "sample.wav"), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(32000 * 4))
    pieces = [("<zh><spk1>上午？", 0, 450), ("<zh><spk2>好的。", 500, 900),
              ("<ko><spk2>네.", 1050, 1200), ("<en><spk3>Yes.", 1300, 1800),
              ("<zh><spk1>明天见。", 2500, 3400)]
    row = dict(audios=["sample.wav"],
               messages=[dict(role="assistant", content="".join(p[0] for p in pieces))],
               output=dict(segments=[dict(source_text=text) for text, _, _ in pieces]),
               timestamps=[dict(source_text=text, start_ms=a, end_ms=b) for text, a, b in pieces])
    t = json.loads(prepare_record(row, tmp_path, timing_mode="span-first")["asr_task"])
    # prepare_record imports the same Fourth builder used in SFT.
    from recast_1s import recast_record
    args = SimpleNamespace(tail_policy="keep", continuation_gap_ms=None, number_format="normalized")
    sft, _, _ = recast_record(row, tmp_path, args)
    replies = [m["content"] for m in sft["messages"] if m["role"] == "assistant"]
    assert replies == [DIRECT + "上午？" + M + "好的。", DIRECT + M + "네.",
                       DIRECT + M + "Yes.", DIRECT + M + "明天见。", WAIT]
    rollout = turns(t, {})
    assert len(rollout) == len(replies)
    result = score_trajectory(t, [dict(r, response=s) for r, s in zip(rollout, replies)])
    assert result["reward"] == 1
    assert result["speaker_correct_changes"] == 4 and result["switch_grace_used_units"] == 1
    assert result["switch_first_correct"] == result["switch_first_spans"] == 3
