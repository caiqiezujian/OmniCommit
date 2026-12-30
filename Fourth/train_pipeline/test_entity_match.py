"""Exercise old-user-only hint transfer across timing, spelling and segmentation changes."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "Data-Scripts")]
from entity_match import extract_old, inject

from fourth_asr.chunk_refs import encode_chunk_ref
from fourth_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT
from fourth_asr.sft_checks import validate_row
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS

PATH = "/test/a.wav"


def _hint(terms):
    return f"Entity Reference: {terms}\n<audio>"


def _row(texts, hints=None):
    refs = []
    messages = [{"role": "system", "content": ENTITY_SPEAKER_DIGITS}]
    for i, text in enumerate(texts, 1):
        refs.append(encode_chunk_ref(PATH, i - 1, i, 1))
        terms = (hints or {}).get(i)
        messages.append(
            {"role": "user", "content": _hint(terms) if terms else "<audio>"}
        )
        messages.append(
            {"role": "assistant", "content": DIRECT + text if text else WAIT}
        )
    messages.extend(
        [{"role": "user", "content": EOS}, {"role": "assistant", "content": WAIT}]
    )
    return {"audios": refs, "messages": messages}


def _compare(old, new, expected, changes):
    untouched = deepcopy(new)
    data = json.loads(json.dumps(extract_old(old)))
    outcomes = inject(new, data)
    assert [(e["old_turn"], e["new_turn"], e["status"]) for e in outcomes] == expected
    for t, words in changes.items():
        untouched["messages"][2 * t - 1]["content"] = _hint(words)
    assert new == untouched
    validate_row(new)


def test_exact_preserves_negative_hints_and_never_imports_targets():
    hints = {1: "香槟, 酒", 2: "黑后", 3: "香槟", 4: "噪音"}
    old = _row(["香槟", SPK_CHANGE + "黑后。", "呃，香槟。", None], hints)
    new = _row(["香槟", SPK_CHANGE + "黑后，", "香槟。", None])
    _compare(
        old,
        new,
        [(1, 1, "exact"), (2, 2, "punctuation"), (3, 3, "filler"), (4, 4, "exact")],
        hints,
    )


def test_shifted_hints_and_merged_turns_keep_order_and_distractors():
    old = _row(
        ["介绍 Ascend P2", "和华为云。"], {1: "Ascend P2, P3", 2: "华为云, P3, 云盘"}
    )
    new = _row([None, "介绍 Ascend P2 和华为云，"])
    _compare(
        old,
        new,
        [(1, 2, "relocated"), (2, 2, "relocated")],
        {2: "Ascend P2, P3, 华为云, 云盘"},
    )


def test_cross_turn_entity_starts_at_first_new_fragment():
    terms = "P2, Ascend P2, Ascend P3"
    old = _row(["我想介绍", " Ascend", " P2 的用法。"], {3: terms})
    new = _row(["我想介绍 Asc", None, "end P2 的用法。"])
    _compare(old, new, [(3, 1, "relocated")], {1: terms})


def test_unchanged_first_word_cannot_restore_a_cross_turn_term_after_tail_trim():
    old = _row(["介绍 Ascend", " P2"], {1: "Ascend P2, Ascend P3"})
    new = _row(["介绍 Ascend"])
    _compare(old, new, [(1, None, "term_missing")], {})


def test_old_translated_history_is_not_a_ground_truth_anchor():
    old = _row(["华为云"], {1: "华为云"})
    old["history_intervention"] = {"masked_turns": [1]}
    _compare(old, _row(["华为云"]), [(1, None, "history_intervention")], {})


def test_context_selects_only_unambiguous_hit_and_respects_switches():
    terms = "香槟, 酒"
    old = _row(["前面提过香槟。", "我买了香槟。", "还要喝茶。"], {2: terms})
    new = _row(["前面提过香槟，", "我买了", "香槟。还要喝茶。"])
    _compare(old, new, [(2, 3, "relocated")], {3: terms})
    old = _row(["准备好香槟", SPK_CHANGE + "我买了香槟。"], {2: terms})
    _compare(
        old, _row(["准备好香槟", "我买了香槟。"]), [(2, None, "speaker_changed")], {}
    )


@pytest.mark.parametrize(
    "before,after,turn,terms,status",
    [
        (["讲华为云"], [None, "讲华为云，讲华为云"], 1, "华为云", "relocated"),
        (["华为云", None], [None, "华为云。", "华为云。"], 1, "华为云", "ambiguous"),
        (["华为云和黑后", None], ["华为云", "和黑后"], 1, "华为云, 黑后", "ambiguous"),
        (["夜间开会", None], [None, "夜间开会"], 1, "香槟", "no_anchor"),
        (["夏天", "喝香槟。"], ["夏天喝香槟。"], 2, "香槟", "outside_cut"),
        (["华为云"], [None, None, None, "华为云"], 1, "华为云", "too_far"),
        (["开会用华为云"], [None, "散场用华为云"], 1, "华为云", "context_changed"),
        (["测试 P2"], [None, "测试 P20"], 1, "P2", "term_missing"),
        (["a part"], [None, "a part"], 1, "apart", "no_anchor"),
        (["apart"], [None, "apart"], 1, "a part", "no_anchor"),
        (["a part"], [None, "apart"], 1, "a part", "term_missing"),
        (["a part"], [None, "a", "  part"], 1, "a part", "relocated"),
        (["room 1 2"], [None, "room 12"], 1, "room 12", "no_anchor"),
        (["买一把 chair"], [None, "买一把 chair"], 1, "AI", "no_anchor"),
        (["测试 12.5"], [None, "测试 12.5"], 1, "5", "no_anchor"),
        (
            ["选对华为云"],
            [None, "选对" + SPK_CHANGE + "华为云"],
            1,
            "华为云",
            "term_missing",
        ),
        (["华为"], [None, "华为"], 1, "华为", "weak_anchor"),
    ],
)
def test_conservative_relocation(before, after, turn, terms, status):
    target = 2 if status == "relocated" else None
    _compare(
        _row(before, {turn: terms}),
        _row(after),
        [(turn, target, status)],
        {target: terms} if target else {},
    )


def test_malformed_or_mismatched_source_is_not_used():
    assert extract_old(_row(["没有附加词表"])) is None
    old = _row(["黑后", "香槟"], {1: "黑后"})
    new = _row(["黑后", "香槟"], {1: "已有热词"})
    _compare(old, new, [(1, None, "existing_hint")], {})
    new["audios"][0] = encode_chunk_ref("/other/a.wav", 0, 1, 1)
    with pytest.raises(ValueError, match="路径"):
        inject(new, extract_old(old))
    old["audios"][1] = encode_chunk_ref("/other/a.wav", 1, 2, 1)
    with pytest.raises(ValueError, match="路径"):
        extract_old(old)
