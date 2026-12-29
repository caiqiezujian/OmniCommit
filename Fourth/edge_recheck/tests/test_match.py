"""Endpoint decisions only. No WAVs, GPU, models or network access."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from edge_recheck.match import REASONS, decide


def check(parts, text, *, lang="zh", first=None, detected=""):
    if first is None:
        first = {"ref": " ".join(parts), "text": text}
    out = decide(parts, lang, text, first, detected)
    assert out["reason"] in REASONS
    return out


@pytest.mark.parametrize(
    "parts,text,lang",
    [
        (["我觉得这个方案", "非常不错"], "我感觉这个方案非常不错", "zh"),
        (["我们今天开会", "讨论一下"], "我们今天开个会讨论一下", "zh"),
        (["我们明天一起", "去北京开会"], "我们明天一起去北京开会吧", "zh"),
        (["这个产品售价是350元"], "这个产品售价是三百五十元", "zh"),
        (["I have", "25 dollars"], "I have twenty-five dollars.", "en"),
        (["The service", "was actually quite good."], "the SERVICE was quite good", "en"),
    ],
)
def test_keep_matching_ends(parts, text, lang):
    # A second observation can restore the earlier missing word.
    assert check(parts, text, lang=lang, first={"category": "suspect"})["action"] == "keep"


@pytest.mark.parametrize(
    "parts,text,lang",
    [
        (["我就这么做"], "我就这", "zh"),
        (["我觉得这个方案", "非常不错"], "我感觉这个方案非常不", "zh"),
        (["我们明天一起", "去北京开会"], "我们明天一起去北京", "zh"),
        (["我们今天", "一起去北京", "参加一个会议。"], "我们今天一起去北京参加一个", "zh"),
        (["오늘 서울에서", "만나요"], "오늘 서울에서 만나", "ko"),
        (["明日は", "休みです。"], "明日は休みで", "ja"),
        (["We are leaving", "early tomorrow."], "We are leaving early", "en"),
        (["نحن نعمل هنا", "اليوم"], "نحن نعمل هنا", "ar"),
    ],
)
def test_last_block_only(parts, text, lang):
    out = check(parts, text, lang=lang)
    assert out["action"] == "trim_tail", out
    assert out["affected_blocks"] == 1
    assert out["missing"] == out["first_missing"]


def test_high_similarity_single_character_loss_and_clipped_first_pass():
    prefix = "昨天我们在松山湖的办公室开会讨论新的发展方向，" * 5
    first = {"ref": "非常不错。", "text": "非常不"}
    out = check([prefix, "我觉得这个方案非常不错"], prefix + "我觉得这个方案非常不", first=first)
    assert out["action"] == "trim_tail" and out["missing"] == ["错"]


def test_crossing_one_vs_two_blocks():
    text = "我们明天一起去北京"
    parts = ["我们明天一起", "去北京开会", "吧"]
    first = {"ref": "一起去北京开会吧", "text": "一起去北京"}
    out = check(parts, text, first=first)
    assert out["action"] == "drop" and out["affected_blocks"] == 2
    assert check(["我们明天一起去北京", "开会吧"], text, first=first)["action"] == "trim_tail"
    assert check(parts, text, first={"ref": first["ref"], "text": "一起去北京开会"})["action"] == "review"


def test_proposed_new_tail_has_to_match_too():
    parts = ["开会的时候", "请联系老张", "明早来接我"]
    out = check(parts, "开会的时候请联系老王明早来接")
    assert out["action"] == "review" and out["reason"] == "unstable_previous"


@pytest.mark.parametrize(
    "parts,text",
    [
        (["我们今天开会"], "我们今天吃饭"),
        (["来吧，明天再来", "明天再来。"], "来吧明天再来"),
        (["明天见见"], "明天见"),
        (["我们今天还要去开会"], "你下午几点过来开会"),
        (["完全不同"], "嗯"),
        (["时间是25分钟"], "时间是五十分钟"),
        (["时间是25"], "时间是"),
        (["我"], "我"),
        (["对了，明天见"], "对了明天见你们也一起来"),
        (["明天一起", "。"], "明天一起"),
        ([], "没有标注"),
        (["没有转录"], ""),
        (["长" * 4000], "太长"),
    ],
)
def test_ambiguous_never_trims_or_drops(parts, text):
    assert check(parts, text)["action"] == "review"


def test_language_checks_and_missing_first_evidence():
    ref, hyp = "一起去北京开会", "一起去北京"
    assert check([ref], hyp, detected="English")["reason"] == "language"
    assert check([ref], hyp, first={"ref": ref, "text": hyp, "language": "Korean"})["reason"] == "language"
    assert check([ref], hyp, first={"missing": "开会"})["action"] == "review"
    assert check([ref], hyp, first={"ref": ref, "text": ref})["action"] == "review"
