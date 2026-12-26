"""Text selection before ASR/forced alignment. All inputs here are synthetic."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bc_realign import partition


def check(texts, lang="zh", speakers=None, **fields):
    stamps = [dict(start_ms=1000*i, end_ms=1000*(i+1), text=s,
                   language=lang if isinstance(lang, str) else lang[i],
                   speaker=speakers[i] if speakers else "spk1") for i, s in enumerate(texts)]
    row = dict(audio="/a.wav", timestamps=stamps, **fields)
    targets, groups, timing_issue = partition.inspect_text(row, None)
    assert not timing_issue
    return targets, groups


@pytest.mark.parametrize("lang,ok,over", [
    ("zh", "我们今天安排开会。", "我们需要进一步讨论"),
    ("zh-CN", "我们今天安排开会。", "我们今天安排开会吗？"),
    ("ja", "このあいうえおかきく", "このあいうえおかきくけ"),
    ("ko", "오늘 회의는 몇 시인가", "오늘 회의는 몇 시인가요"),
    ("en", "We'll run five more tests.", "We'll run five more tests tomorrow."),
    ("ru", "Мы будем на встрече завтра.", "Мы будем на этой встрече завтра."),
    ("ar", "هذا اختبار بسيط لهذا النظام", "هذا اختبار بسيط لهذا النظام الجديد"),
    ("de", "Das ist ein neuer Test.", "Das ist ein ganz neuer Test."),
    ("th", "ท" * 30, "ท" * 31),
])
def test_lengths(lang, ok, over):
    targets, _ = check([ok, over], lang)
    assert [(t["unit"], t["reasons"]) for t in targets] == [(2, ["long_text"])]


@pytest.mark.parametrize("lang,body", [
    ("zh", "那我们要吃喽。"), ("zh", "好的，没问题。"), ("zh", "费用为1,000.00元。"),
    ("zh", "明天10:30见。"), ("zh", "请用 Mate 70 Pro。"), ("ja", "ソファに"),
    ("en", "The price is 3.14 dollars."), ("en", "Dr. Jones is from U.S.A."),
    ("en", "Use state-of-the-art tools."), ("en", "We use V1.2.3."),
    ("en", "Our meeting is at 09:30."), ("ar", "نعم."), ("ko", "네."),
])
def test_preserve_intact_phrases(lang, body):
    assert check([body], lang) == ([], [])


@pytest.mark.parametrize("lang,body,reason", [
    ("zh", "好。我们走。", "multi_sentence"),
    ("zh", "明白；继续。", "multi_sentence"),
    ("zh", "开会前，先签到。", "inner_pause"),
    ("zh", "第一点：查清单。", "inner_pause"),
    ("en", "Yes! Let's go.", "multi_sentence"),
    ("en", "We agreed, they left.", "inner_pause"),
    ("ar", "كيف حالك؟ جيد.", "multi_sentence"),
    ("th", "ไปไหม? ได้เลย", "multi_sentence"),
    ("ru", "Раз, два, три, четыре, пять.", "inner_pause"),
])
def test_inner_boundaries(lang, body, reason):
    targets, _ = check([body], lang)
    assert reason in targets[0]["reasons"]


def test_fragment_groups_end_at_voice_language_and_sentence_boundaries():
    items = ["我们", "今天", "开会。", "你们", "明天", "讨论。", "好的。", "没问题。", "谢谢。"]
    targets, groups = check(items)
    assert [t["unit"] for t in targets] == list(range(1, 7))
    assert [(g["first_unit"], g["last_unit"]) for g in groups] == [(1, 3), (4, 6)]
    assert not check(items[:3], speakers=["spk1", "spk2", "spk2"])[0]
    assert not check(["我们", "今天", "meet"], ["zh", "zh", "en"])[0]
    assert not check(["好的", "明白", "谢谢", "没问题"])[0]
    assert not check(["今天上午，", "我们在机房", "做了三轮测试，", "两台交换机", "还是连不上。"])[0]


def test_orphan_gets_local_context_only():
    targets, groups = check(["我们明天", "把", "资料发出", "的"], speakers=["spk1"]*3+["spk2"])
    assert [t["reasons"] for t in targets] == [["orphan_word"], ["orphan_word"]]
    assert (groups[0]["left_context"], groups[0]["right_context"]) == (1, 3)
    assert "left_context" not in groups[1] and "right_context" not in groups[1]


@pytest.mark.parametrize("parts,metadata", [
    (["请用Mate ", "70 Pro测试。"], {}),
    (["温度为3.", "14摄氏度。"], {}),
    (["他走了5", "公里。"], {}),
    (["新方案1+8", "+N。"], {}),
    (["我们用", "昇腾系列", "处理器"], {"术语": "昇腾系列处理器"}),
    (["测试超长专用", "设备名称。"], {"term": "超长专用设备名称"}),
])
def test_broken_protected_tokens_require_joint_review(parts, metadata):
    targets, groups = check(parts, **metadata)
    assert groups[-1]["last_unit"] == len(parts)
    assert "broken_term" in targets[-1]["reasons"] and "broken_term" in targets[-2]["reasons"]
    assert targets[-1]["group"] == targets[-2]["group"]


def test_reference_hint_is_only_protected_when_present_in_one_voice():
    text = "<zh><spk1>测试智能<zh><spk1>技术平台。"
    pieces = ["测试智能", "技术平台。"]
    row = dict(audios=["/a.wav"], messages=[
        dict(role="user", content='<audio>**Entity Reference:** ["智能技术平台","其他未说出口的术语"]'),
        dict(role="assistant", content=text)],
        output=dict(segments=[dict(source_text=text)]),
        timestamps=[dict(index=1, start_ms=0, end_ms=4300, source_text=text,
                         spans=[dict(start_ms=2000*i, end_ms=2000*(i+1), text_plain=part,
                                     language="zh", speaker="spk1") for i, part in enumerate(pieces)])])
    targets, groups, _ = partition.inspect_text(row, None)
    assert [t["text"] for t in targets] == pieces
    assert [t["reasons"] for t in targets] == [["broken_term"], ["broken_term"]]
    assert len(groups) == 1
    assert not check(pieces, speakers=["spk1", "spk2"], term="智能技术平台")[0]
    assert not check(["新一代人工智能技术平台"], term="新一代人工智能技术平台")[0]
