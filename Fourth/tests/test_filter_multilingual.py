"""Filter the original timestamped rows without audio access or training dependencies."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Data-Scripts"))
from filter_multilingual import recording_languages, run


def test_spans_win_over_stale_parent_and_reference():
    row = {
        "audios": ["codeswitch/cs_000000004.wav"],
        "timestamps": [{"languages": ["zh", "en"], "spans": [
            {"language": "zh-CN", "speaker": "spk1", "text_plain": "你好"},
            {"language": "cmn", "speaker": "spk2", "text_plain": "早上好"},
            {"language": "en", "text_plain": " "},
        ]}],
        "output": {"segments": [{"source_text": "<en><spk1>Hello"}]},
        "messages": [{"role": "assistant", "content": "<zh>你好<en>Hello"}],
    }
    assert recording_languages(row) == {"zh"}
    row["timestamps"][0]["spans"].append({"language": "kor", "speaker": "spk2"})
    assert recording_languages(row) == {"zh", "ko"}


def test_mixed_timestamp_granularities_and_legacy_reference():
    row = {
        "timestamps": [{"index": 2, "spans": None}, {"index": 1, "spans": [{"language": "zh"}]}],
        "output": json.dumps({"segments": [{"source_text": "<zh>好"}, {"source_text": "<ko>네"}]}),
    }
    assert recording_languages(row) == {"zh", "ko"}
    row["output"] = {}
    row["messages"] = [
        {"role": "system", "content": "<fr>example"},
        {"role": "user", "content": "<ru>example"},
        {"role": "assistant", "content": "<zh><spk1>好<JA><spk1>はい"},
    ]
    assert recording_languages(row) == {"zh", "ja"}


@pytest.mark.parametrize("stamps,expected", [
    ([{"text": "<zh><spk1>好<en><spk1>Yes<zh>好"}], {"zh", "en"}),
    ([{"language": "zh"}, {"language": "zh-Hant", "speaker": "spk2"}], {"zh"}),
    ([{"languages": ["en_US", "eng", "zxx", "und", "unk", "mul"]}], {"en"}),
    ([{"language": "th", "spans": []}, {"language": "arb"}, {"language": "ru"}], {"th", "ar", "ru"}),
    ([{"spans": [{"language": "zh"}, {"text_plain": "네"}], "languages": ["zh", "ko"]}], {"zh", "ko"}),
    ([{"text": "<spk1>大家好<spk2>下午好"}], set()),
])
def test_language_codes(stamps, expected):
    assert recording_languages({"timestamps": stamps}) == expected


def test_original_lines_in_order_across_parallel_blocks(tmp_path):
    source, output = tmp_path / "in.jsonl", tmp_path / "out" / "multilingual.jsonl"
    row = {"timestamps": [{"language": "zh"}, {"language": "ko"}],
           "synthesis": {"clips": [{"audio": "a.wav"}, {"audio": "b.wav"}]}}
    first = json.dumps(row).encode()
    last = '  {"audios":["c.wav"],"timestamps":[{"text":"<ja>はい<zh>好"}]}'.encode()
    mono = json.dumps({"timestamps": [{"language": "zh"}], "padding": "x" * 1048576}).encode()
    original = b"\xef\xbb\xbf" + b"\r\n".join([first, mono, b"  ", b"{}", last])
    source.write_bytes(original)
    stats = run(source, output, workers=2)
    assert stats == dict(mono=1, multi=2, unknown=1, blank=1, source_pair=1)
    assert output.read_bytes() == first + b"\n" + last + b"\n"
    assert source.read_bytes() == original


def test_bad_row_does_not_replace_existing_output(tmp_path):
    source, output = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    source.write_bytes(b'{}\n\n{}{}\n')
    output.write_bytes(b"previous\n")
    with pytest.raises(ValueError, match="第 3 行"):
        run(source, output, workers=1)
    assert output.read_bytes() == b"previous\n"
    with pytest.raises(ValueError, match="同一个文件"):
        run(source, source)
