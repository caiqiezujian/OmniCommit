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
    return outcomes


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
    result = _compare(old, new, [(3, 1, "relocated")], {1: terms})
    assert result[0]["terms"][0]["term"] == "Ascend P2"


def test_nested_alias_cannot_reappear_as_distractor_after_trim():
    old = _row(["介绍华为云和 Ascend", " P2 方案"], {1: "华为云, Ascend P2, P2, 测试"})
    new = _row(["介绍华为云和 Ascend"])
    _compare(old, new, [(1, 1, "partial")], {1: "华为云, 测试"})


def test_edited_and_trimmed_transcript_cannot_reassign_a_removed_repeat():
    phrase = "今天使用华为云。"
    old = _row(["原文" + phrase, phrase], {2: "华为云"})
    _compare(old, _row(["原稿" + phrase]), [(2, None, "ambiguous")], {})
    old = _row(["主题", SPK_CHANGE + phrase, SPK_CHANGE + phrase], {2: "华为云"})
    new = _row(["主题" + phrase, SPK_CHANGE + phrase])
    _compare(old, new, [(2, None, "speaker_changed")], {})


def test_context_recovers_valid_repeat_despite_edits_far_from_it():
    old = _row(
        ["原文第一条提到华为云", "第二条也提到华为云，准备上线。"], {2: "华为云"}
    )
    new = _row(["原稿第一条提到华为云第二条", "也提到", None, "华为云，准备上线。"])
    result = _compare(old, new, [(2, 4, "relocated")], {4: "华为云"})
    assert result[0]["terms"][0]["status"] == "context"


def test_long_shift_across_waits_and_missing_space_at_chunk_boundary():
    terms = "华为 Mate 60 Pro, Mate 50"
    old = _row(
        ["我们今天介绍的是", *([None] * 7), "华为 Mate 60 Pro 这款手机。"], {9: terms}
    )
    new = _row(
        ["我们今天", "介绍的是华为", None, "Mate 60", "Pro 这款手机。", *([None] * 4)]
    )
    result = _compare(old, new, [(9, 2, "relocated")], {2: terms})
    first = result[0]["terms"][0]
    assert first["status"] == "position" and first["shift_ms"] == -7000
    assert (first["new_turn"], first["end_turn"]) == (2, 5)


def test_split_list_across_turns_and_share_distractors_only_once():
    old = _row(["华为云和黑后", None], {1: "华为云, 云盘, 黑后, 酒, 树莓, 树莓"})
    new = _row(["华为云", "和黑后"])
    outcomes = _compare(
        old, new, [(1, None, "split")], {1: "华为云, 云盘, 树莓", 2: "黑后, 酒"}
    )
    assert outcomes[0]["new_turns"] == [1, 2]
    assert [r["new_turn"] for r in outcomes[0]["terms"]] == [1, 2]


def test_split_partial_and_merge_multiword_and_single_word_hints():
    old = _row(
        ["呃，华为云和 Ascend P2，", "在深圳。"],
        {1: "华为云, Ascend P2, P3", 2: "深圳, P3"},
    )
    new = _row(["华为", "云和 Asc", None, "end P2，在深圳。"])
    _compare(
        old,
        new,
        [(1, None, "split"), (2, 4, "relocated")],
        {1: "华为云, P3", 2: "Ascend P2", 4: "深圳, P3"},
    )
    old = _row(["介绍华为云和黑后。"], {1: "华为云, 黑后, 云盘"})
    outcomes = _compare(
        old, _row(["介绍华为云"]), [(1, 1, "partial")], {1: "华为云, 云盘"}
    )
    assert [e["status"] for e in outcomes[0]["terms"]] == ["position", "term_missing"]


def test_transcript_position_beats_identical_reply_and_time_for_repeats():
    x = "你好华为云"
    old = _row([x, x, None, x, x], {2: "华为云"})
    new = _row([x + x, x, None, None, x])
    _compare(old, new, [(2, 1, "relocated")], {1: "华为云"})
    old = _row([x, x], {2: "华为云"})
    _compare(old, _row([x, None]), [(2, None, "outside_cut")], {})
    old = _row([x + x], {1: "华为云, 测试"})
    _compare(old, _row([x, x]), [(1, None, "split")], {1: "华为云, 测试", 2: "华为云"})


def test_two_speakers_in_one_old_turn_split_but_never_crossed():
    old = _row(["华为云" + SPK_CHANGE + "黑后"], {1: "华为云, 黑后"})
    _compare(
        old,
        _row(["华为云", None, SPK_CHANGE + "黑后"]),
        [(1, None, "split")],
        {1: "华为云", 3: "黑后"},
    )
    # A term split by a speaker boundary cannot serve as a positive.
    _compare(
        _row(["介绍华为云"], {1: "华为云"}),
        _row(["介绍华为", SPK_CHANGE + "云"]),
        [(1, None, "term_missing")],
        {},
    )


def test_shift_only_does_not_imply_trim():
    _compare(
        _row(["夏天", "喝香槟。"], {2: "香槟"}),
        _row(["夏天喝香槟。"]),
        [(2, 1, "relocated")],
        {1: "香槟"},
    )
    _compare(
        _row(["华为云", None, None, None], {1: "华为云"}),
        _row([None, None, None, "华为云"]),
        [(1, 4, "relocated")],
        {4: "华为云"},
    )
    _compare(
        _row(["华为"], {1: "华为"}),
        _row([None, "华为"]),
        [(1, 2, "relocated")],
        {2: "华为"},
    )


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
        (["夜间开会", None], [None, "夜间开会"], 1, "香槟", "no_anchor"),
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
        (["华为"], [None, "华为发布"], 1, "华为", "weak_anchor"),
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
