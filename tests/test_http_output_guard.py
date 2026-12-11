"""Detect suffix loops in streaming text without treating fragments as words."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnicommit_asr.http_output_guard import repeated_tail
from omnicommit_asr.protocol import DIRECT, SPK_CHANGE, WAIT


@pytest.mark.parametrize("text, expected", [
    ("我先可能先先先", ("先", 3)),
    ("我说过对的把，对的把，对的把", ("对的把", 3)),
    ("我说过对的把对的把对的把", ("对的把", 3)),
    ("收到，对，对，对，对，", ("对", 4)),
    ("我前面讲了" + "今天我们需要把整个方案重新核对一次" * 3,
     ("今天我们需要把整个方案重新核对一次", 3)),
    ("Now, let's go. LET’S GO! let's go. ", ("let's go", 3)),
    ("Hier ist es. Guten Tag, guten Tag, guten Tag!", ("guten Tag", 3)),
    ("Bonsoir. Déjà vu, de\u0301ja\u0300 vu, déjà vu!", ("déjà vu", 3)),
    ("Ну что, да, да, да. ", ("да", 3)),
    ("نعم، نعم، نعم.", ("نعم", 3)),
    ("次に確認確認確認", ("確認", 3)),
    ("그거 맞아, 맞아, 맞아!", ("맞아", 3)),
    ("วันนี้ดีดีดี", ("ดี", 3)),
])
def test_third_copy_of_suffix_matches(text, expected):
    assert repeated_tail(text, 3) == expected


def test_final_word_boundary_and_special_tokens():
    assert repeated_tail("we go go go", 3) is None
    assert repeated_tail("we go go goal", 3, final=True) is None
    assert repeated_tail("we go go go", 3, final=True) == ("go", 3)
    for ending in (" ", ".", "<|im_end|>", "<|endoftext|>", WAIT):
        assert repeated_tail(DIRECT + "we go go go" + ending, 3) == ("go", 3)
    assert repeated_tail("we go go go'", 3) is None


@pytest.mark.parametrize("text", [
    "1000", "100 100 100", "3.14, 3.14, 3.14.", "...，。?", "nononono!",
    "请先听，对，对，接下来", "yes yes no.", "错错" + SPK_CHANGE + "错",
    DIRECT + WAIT, "我知道" + SPK_CHANGE, DIRECT + "go go go<|im_", "re-enter re-enter re-interview.",
])
def test_no_repetition(text):
    assert repeated_tail(text, 3, final=True) is None


def test_threshold_and_actual_count():
    assert repeated_tail("对，" * 2, 3) is None
    assert repeated_tail("对，" * 12, 0) is None
    assert repeated_tail(DIRECT + "你好" + SPK_CHANGE + "对，" * 12, 12) == ("对", 12)
    assert repeated_tail("对，" * 256, 3) == ("对", 256)
    assert repeated_tail("test " * 1000 + "ok ok ok.", 3) == ("ok", 3)
