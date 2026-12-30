"""Run proposed Qwen replies through the wire format and independent CPU checks."""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edge_recheck.qwen_examples import EXAMPLES, RULES
from edge_recheck.qwen_policy import classify, make_job
from edge_recheck.qwen_prompt import messages, parse

from .test_rejudge import ending, head


def pending(row):
    origin = row.get("head", row.get("tail"))
    prior = {"lang": origin["lang"], "previous_reason": row["reason"]}
    return dict(row, line=42, rejudge=prior, reason="numeric")


def reply(label, pairs=()):
    return {"label": label, "pairs": list(pairs)}


def judge(row, **answers):
    row = pending(row)
    before = deepcopy(row)
    job, blocked = make_job(row)
    assert not blocked
    verdict = parse(job, json.dumps(answers, ensure_ascii=False))
    result = classify(row, {"verdict": verdict, "attempts": 1}, 3000)
    assert row == before
    assert result["qwen"]["verdict"] == verdict
    assert result["qwen"]["previous_reason"] == "numeric"
    assert result["rejudge"] == row["rejudge"]
    return result


@pytest.mark.parametrize("lang", sorted(RULES))
def test_prompt_examples_and_false_approvals(lang):
    for ref, asr, label, pairs in EXAMPLES[lang]:
        row = head(ref, asr, lang)
        result = judge(row, head=reply(label, pairs))
        if label in {"same", "minor", "itn"}:
            assert result["action"] == "keep", (ref, asr, result["reason"])
            assert result["head"] == row["head"]
        else:
            assert result["action"] in {"review", "drop"}
            if label in {"uncertain", "conflict"}:
                assert result["reason"] == "qwen_" + label
            # Pretend the model tried to hide the disagreement in an oversized quote.
            for wrong in (reply("same"), reply("minor"), reply("itn", [[ref, asr]])):
                assert judge(row, head=wrong)["action"] == "review", (ref, asr, wrong)


def test_only_saved_windows_sent_to_qwen():
    row = ending(blocks=["今天讨论", " 后台指标"])
    row["head"] = head("Room 01", "Room zero one", "en", partial_ref=True)["head"]
    job, blocked = make_job(pending(row))
    assert not blocked
    assert job == {
        "head": {
            "lang": "en",
            "ref": "Room 01",
            "asr": "Room zero one",
            "partial_ref": True,
        },
        "tail": {
            "lang": "zh",
            "ref": "我就这么做",
            "asr": "我就这",
            "partial_ref": False,
        },
        "second": {
            "lang": "zh",
            "ref": "今天讨论 后台指标",
            "asr": row["second"]["text"],
            "partial_ref": False,
            "blocks": row["second"]["blocks"],
        },
    }
    system, user = messages(job)
    assert json.loads(user["content"]) == job
    assert RULES["zh"] in system["content"] and RULES["en"] in system["content"]
    assert RULES["ko"] not in system["content"]


@pytest.mark.parametrize(
    "window,fields,reason",
    [
        ("second", {"blocks": []}, "failed"),
        ("second", {"error": "oom"}, "failed"),
        ("second", {"partial_ref": True}, "partial_ref"),
        ("second", {"mixed_last": True}, "mixed_last"),
        ("second", {"overlap": True}, "overlap"),
        ("second", {"lang": "en"}, "language"),
        ("tail", {"language": "French"}, "language"),
        ("tail", {"text": " "}, "empty"),
        ("tail", {"end_ms": float("nan")}, "bad_evidence"),
        ("tail", {"end_ms": 4599}, "short"),
        ("tail", {"ref": "长" * 4097}, "too_long"),
    ],
)
def test_bad_source_never_overridden(window, fields, reason):
    row = pending(ending())
    row[window].update(fields)
    assert make_job(row) == ({}, reason)
    assert classify(row, {"verdict": {}}, 3000)["action"] == "review"


def test_no_missing_window_substitution_or_cross_speaker_cut():
    row = pending(ending())
    del row["second"]
    assert make_job(row) == ({}, "failed")
    row = pending(ending(speaker="spk2"))
    row["tail"]["speaker"] = "spk1"
    assert make_job(row) == ({}, "mixed_last")
    row = pending(head("数字", "数字"))
    del row["head"]
    assert make_job(row) == ({}, "failed")


def test_engine_errors_and_incomplete_results():
    row = pending(ending())
    result = classify(row, {"attempts": 0, "error": "too long", "raw": ""}, 3000)
    assert result["action"] == "review" and result["reason"] == "qwen_error"
    with pytest.raises(ValueError):
        classify(row, {"verdict": {"tail": reply("same")}}, 3000)


@pytest.mark.parametrize(
    "raw",
    [
        "[]",
        "{}",
        "not json",
        '{"head": {}, "head": {}}',
        '{"head":{"label":"same","label":"same","pairs":[]}}',
        '{"head":{"label":"keep","pairs":[]}}',
        '{"head":{"label":"same","pairs":[],"action":"keep"}}',
        '{"head":{"label":"same","pairs":[]},"tail":{"label":"same","pairs":[]}}',
        '{"head":{"label":"same","pairs":[["3","三"]]}}',
        '{"head":{"label":"itn","pairs":[]}}',
        '{"head":{"label":"itn","pairs":[["3",3]]}}',
        '{"head":{"label":"itn","pairs":[["3","四"]]}}',
        '{"head":{"label":"itn","pairs":[["5","五"],["3","三"]]}}',
        '{"head":{"label":"itn","pairs":[["3","三"],["3","三"]]}}',
    ],
)
def test_parse_rejects_unsafe_output(raw):
    job, _ = make_job(pending(head("3号和5号", "三号和五号")))
    with pytest.raises(ValueError):
        parse(job, raw)


@pytest.mark.parametrize(
    "lang,ref,asr",
    [
        ("zh", "2019年", "一九年"),
        ("zh", "58", "五八九"),
        ("zh", "5²", "52"),
        ("zh", "SL64W", "S L 六四 V"),
        ("zh", "不满3个", "满三个"),
        ("zh", "5公斤", "五公里"),
        ("en", "$400,000", "four hundred dollars"),
        ("en", "€300", "three hundred dollars"),
        ("en", "not 3", "three"),
        ("en", "-25%", "twenty-five percent"),
        ("ko", "1/2", "1분의 2"),
    ],
)
def test_itn_cannot_mask_conflicts(lang, ref, asr):
    assert (
        judge(head(ref, asr, lang), head=reply("itn", [[ref, asr]]))["action"]
        == "review"
    )


@pytest.mark.parametrize(
    "ref,asr",
    [
        ("3 and 2 0", "three and 20"),
        ("3 and 2;0", "three and 20"),
        ("3 and 5", "three and 6"),
        ("not 3", "three"),
        ("G3", "J three"),
        ("23", "2three"),
        ("3 dollars", "three"),
        ("3 here", "here three"),
    ],
)
def test_unchanged_context_required_between_number_quotes(ref, asr):
    row = head(ref, asr, "en")
    assert judge(row, head=reply("itn", [["3", "three"]]))["action"] == "review"


def test_separate_number_quotes_cannot_hide_a_changed_sequence():
    row = head("总额为30，1", "总额为三十一")
    result = judge(row, head=reply("itn", [["30", "三十"], ["1", "一"]]))
    assert result["reason"] == "quote_context"
    row = head("数量为3、4", "数量为三四")
    assert (
        judge(row, head=reply("itn", [["3", "三"], ["4", "四"]]))["action"] == "review"
    )
    row = head("Servono 3000 scatole", "Servono tremila scatole", "it")
    assert judge(row, head=reply("itn", [["3000", "tremila"]]))["action"] == "keep"


def test_head_drops_require_unique_complete_remainder():
    row = head("Doing 33 hour plus", "Thirty-three hour plus.", "en")
    assert judge(row, head=reply("missing"))["action"] == "drop"
    row["head"]["partial_ref"] = True
    assert judge(row, head=reply("missing"))["action"] == "review"
    for ref, asr in [
        ("我明天要去开会", "明天要去开会"),
        ("明天明天去开会", "明天去开会"),
        ("2024年开始修建地铁", "年开始修建地铁"),
    ]:
        assert judge(head(ref, asr), head=reply("missing"))["action"] == "review"


def test_only_two_matching_tail_windows_can_trim():
    answers = {"tail": reply("missing"), "second": reply("missing")}
    trimmed = judge(ending(end=3100), **answers)
    assert trimmed["action"] == "trim_tail"
    assert trimmed["trim"] == {
        "keep_audio_ms": [0, 3100],
        "keep_blocks": 1,
        "remove_block": 2,
        "remove_text": "我就这么做",
    }
    assert judge(ending(end=3099), **answers)["action"] == "drop"
    assert judge(ending(start_ms=4200, end_ms=7330), **answers)["action"] == "review"
    assert judge(ending(second="我就这么"), **answers)["action"] == "review"
    row = ending(first="我就这么做")
    assert judge(row, tail=reply("same"), second=reply("missing"))["action"] == "review"
    row = ending()
    row["head"] = head("这个值是3", "这个值是四")["head"]
    assert judge(row, head=reply("conflict"), **answers)["action"] == "review"


def test_missing_with_itn_must_prove_numbers_in_both_windows():
    last = "我会让40到50人坐车回家"
    row = ending(
        first="我会让四五十人坐车",
        second="我会让四五十人坐车",
        blocks=["我们今天讨论", last],
    )
    row["tail"]["ref"] = last
    answer = reply("missing", [["40到50人", "四五十人"]])
    assert judge(row, tail=answer, second=reply("missing"))["action"] == "review"
    result = judge(row, tail=answer, second=answer)
    assert result["action"] == "trim_tail"
    assert result["trim"]["remove_text"] == last
    row["second"]["text"] = "我们今天讨论我会让四五百人坐车"
    wrong = reply("missing", [["40到50人", "四五百人"]])
    assert judge(row, tail=answer, second=wrong)["action"] == "review"
