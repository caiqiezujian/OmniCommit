"""Regression tests for publishing an existing Qwen run without a second text veto."""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edge_recheck import qwen_accept
from edge_recheck.qwen_accept import classify
from edge_recheck.qwen_examples import EXAMPLES
from edge_recheck.qwen_policy import classify as strict
from edge_recheck.qwen_policy import make_job
from edge_recheck.qwen_prompt import parse

from .test_qwen_policy import pending, reply
from .test_rejudge import ending, head


def _answer(row, **verdict):
    job, blocked = make_job(row)
    assert not blocked
    return {
        "verdict": parse(job, json.dumps(verdict, ensure_ascii=False)),
        "attempts": 1,
    }


@pytest.mark.parametrize(
    "row,verdict,old_reason",
    [
        (
            head("2019年开会", "一九年开会"),
            reply("itn", [["2019年", "一九年"]]),
            "quote_conflict",
        ),
        (
            head("安排3个座位", "安排了三个座位"),
            reply("itn", [["3", "三"]]),
            "quote_context",
        ),
        (head("先吃饭吧", "先吃饭"), reply("minor"), "unconfirmed"),
        (head("S.L. 出发", "SL出发"), reply("same"), "unconfirmed"),
    ],
)
def test_model_has_final_say_even_when_rules_disagree(
    monkeypatch, row, verdict, old_reason
):
    row = pending(row)
    before = deepcopy(row)
    answer = _answer(row, head=verdict)
    assert strict(row, answer, 3000)["reason"] == old_reason
    monkeypatch.setattr(
        qwen_accept, "tokens", lambda *_: pytest.fail("positive window rescored")
    )
    result = classify(row, answer)
    assert result["action"] == "keep" and result["reason"] == "qwen_" + verdict["label"]
    assert result["qwen"] == {"previous_reason": "numeric", **answer}
    assert result["head"] == row["head"] and row == before


@pytest.mark.parametrize("lang", sorted(EXAMPLES))
def test_positive_examples_previously_accepted_stay_accepted(lang):
    for ref, heard, label, pairs in EXAMPLES[lang]:
        if label in {"same", "itn", "minor"}:
            row = pending(head(ref, heard, lang))
            answer = _answer(row, head=reply(label, pairs))
            assert (
                strict(row, answer, 3000)["action"]
                == classify(row, answer)["action"]
                == "keep"
            )


def test_all_windows_required_and_any_conflict_takes_priority():
    row = pending(ending())
    row["head"] = head("安排3个座位", "安排了三个座位")["head"]
    answers = {
        "head": reply("itn", [["3", "三"]]),
        "tail": reply("same"),
        "second": reply("minor"),
    }
    assert classify(row, _answer(row, **answers))["action"] == "keep"
    for label in ("uncertain", "conflict", "missing"):
        answers["second"] = reply(label)
        result = classify(row, _answer(row, **answers))
        assert result["action"] == "review" and "trim" not in result
    answers.update(
        head=reply("uncertain"), tail=reply("missing"), second=reply("conflict")
    )
    assert classify(row, _answer(row, **answers))["reason"] == "qwen_conflict"
    with pytest.raises(ValueError, match="窗口"):
        classify(row, {"verdict": {"tail": reply("same")}})
    with pytest.raises(ValueError, match="标签"):
        classify(row, {"verdict": dict(answers, head=reply("other"))})


def test_failed_or_skipped_never_keep():
    row = pending(head("明天见", "明天见"))
    for item in ({"blocked": "failed"}, {"attempts": 1, "error": "invalid JSON"}):
        assert classify(row, item)["action"] == "review"


def test_confirmed_head_missing_still_drops_without_rescoring_the_tail():
    row = pending(ending())
    row["head"] = head("大家今天准时来开会", "今天准时来开会")["head"]
    answer = _answer(
        row, head=reply("missing"), tail=reply("same"), second=reply("minor")
    )
    assert classify(row, answer)["action"] == "drop"
    row["head"]["partial_ref"] = True
    assert classify(row, answer)["action"] == "review"


def test_confirmed_trims_use_only_the_missing_windows_and_trust_quoted_readings():
    # Here Qwen asserts a reading the old tokenizer could not map. Preserve
    # the reference text and locate the omitted trailing syllable outside it.
    ref = "今天会议在3号楼举行"
    heard = "今天会议在叁号楼举"
    row = pending(ending(first=heard, second=heard, blocks=["我们今天讨论", ref]))
    row["tail"]["ref"] = ref
    row["head"] = head("安排3个座位", "安排了三个座位")["head"]
    miss = reply("missing", [["3", "叁"]])
    answer = _answer(row, head=reply("itn", [["3", "三"]]), tail=miss, second=miss)
    result = classify(row, answer)
    assert result["action"] == "trim_tail"
    assert result["trim"] == {
        "keep_audio_ms": [0, 4200],
        "keep_blocks": 1,
        "remove_block": 2,
        "remove_text": ref,
    }
    assert classify(row, answer, 4101)["reason"] == "too_short_after_trim"


@pytest.mark.parametrize(
    "case",
    [
        ending(second="我就这么"),
        ending(start_ms=4200, end_ms=7330),
        ending(overlap=True),
        ending(previous_end_ms=4400),
    ],
)
def test_missing_still_requires_a_safe_timing_boundary(case):
    row = pending(case)
    miss = reply("missing")
    result = classify(row, {"verdict": {"tail": miss, "second": miss}, "attempts": 1})
    assert result["action"] == "review" and "trim" not in result


def test_numeric_omission_is_not_a_confirmed_safe_cut():
    row = pending(
        ending(
            first="订单编号", second="订单编号", blocks=["我们今天讨论", "订单编号302"]
        )
    )
    row["tail"]["ref"] = "订单编号302"
    missing = reply("missing")
    assert (
        classify(row, _answer(row, tail=missing, second=missing))["action"] == "review"
    )
