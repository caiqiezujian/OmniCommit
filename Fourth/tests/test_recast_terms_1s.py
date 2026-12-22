"""Exercise the term TTS converter through its public command and Fourth's training reader."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import wave

import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT
from fourth_asr.sft_checks import read_tokens, validate_row
from fourth_asr.training_prompt import FOCUSED_SPEAKER_DIGITS


def term_record(path, segments, *, duration_ms=3250):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(32 * duration_ms))
    stamps = [dict(index=i, start_ms=a, end_ms=b, text=s, source_text=s, text_plain=s, backend="qwen")
              for i, (a, b, s) in enumerate(segments, 1)]
    return {"术语": "Ascend P2", "句子": "".join(t["text"] for t in stamps),
            "audio": str(path), "text": "\n".join(t["text"] for t in stamps), "timestamps": stamps}


def convert(root, rows, *flags):
    source, out = root / "terms.jsonl", root / "out"
    raw = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows).encode()
    source.write_bytes(raw)
    subprocess.run([sys.executable, str(FOURTH / "Data-Scripts" / "recast_terms_1s.py"),
                    str(source), "--output-dir", str(out), "--workers", "2", *flags], cwd=root, check=True)
    assert source.read_bytes() == raw
    return out


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    root = tmp_path_factory.mktemp("term-sft")
    rows = [
        term_record(root / "one.wav", [(560, 1440, "去年三月"), (1440, 2000, "现场反馈"),
                                       (2050, 3010, " Ascend P2 的包装标签。")]),
        term_record(root / "late.wav", [(500, 4100, "查 Ascend P2。")]),
        term_record(root / "wrong.wav", [(0, 720, "核对 Ascend P2。")]),
        term_record(root / "split.wav", [(0, 710, "核对"), (800, 1720, " Ascend"),
                                         (1720, 2210, " P2 的型号，"), (3000, 3250, "再查 Ascend P2。")]),
    ]
    rows[2]["句子"] = "确认 Ascend P2。"
    return rows, convert(root, rows)


def checked_rows(out, rows, source_lines):
    tokens = read_tokens(out / "token.txt")
    assert tokens == read_tokens(out / "train.1000ms.jsonl.tokens.txt") == {WAIT, DIRECT, SPK_CHANGE}
    raw = (out / "train.1000ms.jsonl").read_bytes().splitlines()
    index = list(map(json.loads, (out / "turns.jsonl").read_bytes().splitlines()))
    assert len(index) == len(raw)
    assert [entry["timestamp_line"] for entry in index] == source_lines
    results = []
    for line, meta in zip(raw, index):
        assert meta["train_sha256"] == hashlib.sha256(line).hexdigest()
        row = json.loads(line)
        validate_row(row, tokens, decode=True)
        assert meta["languages"] == ["zh"]
        assert meta["turn_languages"] == [None if msg["content"] == WAIT else "zh"
                                           for msg in row["messages"][2::2][:len(row["audios"])]]
        assert row["recast"]["source_audio"] == rows[meta["timestamp_line"] - 1]["audio"]
        results.append(row)
    return results


def test_terms_rejections_keep_source_line_numbers_and_training_hashes(converted):
    rows, out = converted
    bad = list(map(json.loads, (out / "rejected.jsonl").read_bytes().splitlines()))
    assert [entry["line"] for entry in bad] == [2, 3]
    assert all(entry["error"] for entry in bad)
    summary = json.loads((out / "summary.json").read_bytes())
    assert (summary["kept"], summary["rejected"]) == (2, 2)
    checked_rows(out, rows, [1, 4])


def test_terms_are_complete_and_only_released_after_their_audio(converted):
    rows, out = converted
    expected = [
        [WAIT, DIRECT + "去年三月现场反馈", WAIT, DIRECT + " Ascend P2 的包装标签"],
        [DIRECT + "核对", WAIT, DIRECT + " Ascend P2 的型号，", DIRECT + "再查 Ascend P2"],
    ]
    results = list(map(json.loads, (out / "train.1000ms.jsonl").read_bytes().splitlines()))
    assert len(results) == 2
    for source, result, replies in zip((rows[0], rows[3]), results, expected):
        messages = result["messages"]
        assert messages[0] == {"role": "system", "content": FOCUSED_SPEAKER_DIGITS}
        assert [m["content"] for m in messages[1::2]] == ["<audio>"] * 4
        actual = [m["content"] for m in messages[2::2]]
        assert actual == replies
        assert "".join(r.removeprefix(DIRECT) for r in actual if r != WAIT) == source["句子"].removesuffix("。")
        chunks = [decode_chunk_ref(ref) for ref in result["audios"]]
        end = source["timestamps"][-1]["end_ms"] / 1000
        assert [(c["start"], c["end"], c["input_seconds"]) for c in chunks] == [
            (0, 1, 1), (1, 2, 1), (2, 3, 1), (3, end, 0.5)]


@pytest.mark.parametrize("flags,duration_ms,first,open_tail", [
    ([], 2819, "我们把", True),  # 999 ms after the final annotation
    (["--continuation-gap-ms", "300"], 2820, "我们把", False),
    (["--continuation-gap-ms", "299"], 2819, "我们把。", True),
    (["--tail-policy", "keep", "--no-continuation-punctuation"], 2819, "我们把。", False),
])
def test_terms_tail_boundary_and_independent_continuation_flags(tmp_path, flags, duration_ms, first, open_tail):
    source = term_record(tmp_path / "gap.wav", [(0, 700, "我们把。"), (1000, 1820, "型号 Ascend P2 对齐。")],
                         duration_ms=duration_ms)
    out = convert(tmp_path, [source], *flags)
    row, = checked_rows(out, [source], [1])
    assert [m["content"] for m in row["messages"][1::2]] == (
        ["<audio>"] * 2 if open_tail else ["<audio>"] * 3 + [EOS])
    assert [m["content"] for m in row["messages"][2::2]] == [
        DIRECT + first, DIRECT + "型号 Ascend P2 对齐" + ("" if open_tail else "。"),
    ] + ([] if open_tail else [WAIT, WAIT])
    assert decode_chunk_ref(row["audios"][-1])["end"] == (1.82 if open_tail else duration_ms / 1000)


def test_terms_span_edits_preserve_complete_term_and_remove_timed_final_period(tmp_path):
    parts = [(0, 700, "我们把。"), (900, 1730, "型号 Ascend"), (1750, 2060, " P2 对齐"), (2100, 2320, "。")]
    source = term_record(tmp_path / "spans.wav", [(0, 2320, "".join(text for _, _, text in parts))])
    source["timestamps"][0]["spans"] = [
        dict(start_ms=a, end_ms=b, text=text, text_plain=text) for a, b, text in parts]
    out = convert(tmp_path, [source])
    row, = checked_rows(out, [source], [1])
    assert [m["content"] for m in row["messages"][2::2]] == [
        DIRECT + "我们把", WAIT, DIRECT + "型号 Ascend P2 对齐"]
    assert decode_chunk_ref(row["audios"][-1])["end"] == 2.06
