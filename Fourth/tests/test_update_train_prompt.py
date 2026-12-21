"""CLI checks for the in-place SFT prompt update and its paired turn index."""
from codecs import BOM_UTF8
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))
from fourth_asr.training_prompt import FOCUSED_SPEAKER_DIGITS, LEGACY_SPEAKER_DIGITS, SPEAKER_DIGITS


def run(source):
    return subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(FOURTH / "Data-Scripts" / "update_train_prompt.py"),
         str(source), "--workers", "2"],
        cwd=source.parent, capture_output=True, timeout=45)


def encode(item):
    return json.dumps(item, ensure_ascii=False).encode("utf-8")


def example(prompt):
    return {
        "metadata": {"messages": [{"role": "system", "content": prompt}]},
        "audios": ["sample.wav"],
        "messages": [
            {"role": "system", "content": prompt, "extra": {"content": prompt}},
            {"role": "user", "content": "<audio>" + prompt},
            {"role": "assistant", "content": "<|DIRECT|>" + prompt},
        ],
    }


def test_all_prompts_in_place_preserve_layout_and_idempotence(tmp_path):
    source = tmp_path / "train.jsonl"
    prompts = [LEGACY_SPEAKER_DIGITS, FOCUSED_SPEAKER_DIGITS, SPEAKER_DIGITS, '定制 "ASR"\n示例\\内容']
    rows = [example(p) for p in prompts]
    lines = [b"  " + encode(row) + b" " for row in rows]
    source.write_bytes(BOM_UTF8 + b"\r\n".join(lines))
    result = run(source)
    assert result.returncode == 0, result.stderr
    updated = source.read_bytes()
    assert updated.startswith(BOM_UTF8)
    assert not updated.endswith((b"\r", b"\n"))
    output_lines = updated[len(BOM_UTF8):].split(b"\r\n")
    assert output_lines[1] == lines[1]
    for row in rows:
        row["messages"][0]["content"] = FOCUSED_SPEAKER_DIGITS
    assert list(map(json.loads, output_lines)) == rows

    # Use an old timestamp so a rewrite is detectable even on coarse filesystems.
    os.utime(source, (1_600_000_000, 1_600_000_000))
    mtime = source.stat().st_mtime_ns
    result = run(source)
    assert result.returncode == 0, result.stderr
    assert source.read_bytes() == updated
    assert source.stat().st_mtime_ns == mtime


def turn(line, number):
    return dict(timestamp_line=number, languages=["zh"], turn_languages=["zh"],
                train_sha256=hashlib.sha256(line).hexdigest())


def test_paired_turn_hashes_match_written_bytes(tmp_path):
    source, index = tmp_path / "train.jsonl", tmp_path / "turns.jsonl"
    rows = [encode(example(p)) for p in ("手写提示", FOCUSED_SPEAKER_DIGITS, SPEAKER_DIGITS)]
    source.write_bytes(b"\n".join(rows) + b"\n")
    index.write_bytes(b"".join(encode(turn(raw, i)) + b"\n" for i, raw in enumerate(rows, 1)))
    result = run(source)
    assert result.returncode == 0, result.stderr
    updated = source.read_bytes().splitlines()
    assert len(updated) == len(rows)
    assert all(json.loads(raw)["messages"][0]["content"] == FOCUSED_SPEAKER_DIGITS for raw in updated)
    assert list(map(json.loads, index.read_bytes().splitlines())) == [
        turn(raw, i) for i, raw in enumerate(updated, 1)]


@pytest.mark.parametrize("bad", [b"{", b'{"messages":[{"role":"user","content":"wrong"}]}'])
def test_bad_row_never_publishes_partial_changes(tmp_path, bad):
    source, index = tmp_path / "train.jsonl", tmp_path / "turns.jsonl"
    rows = [encode(example(SPEAKER_DIGITS)), bad]
    original = b"\n".join(rows)
    meta = b"\n".join(encode(turn(raw, i)) for i, raw in enumerate(rows, 1))
    source.write_bytes(original)
    index.write_bytes(meta)
    assert run(source).returncode != 0
    assert source.read_bytes() == original
    assert index.read_bytes() == meta


def test_parallel_scan_boundaries_and_exact_bytes(tmp_path):
    source = tmp_path / "train.jsonl"
    block = 8 * 1024 * 1024
    old = encode('自定义\n"试试"')
    new = encode(FOCUSED_SPEAKER_DIGITS)

    def record(prompt, padding):
        # 独立验证 content 在 role 之前、嵌套同名字段、非标准数字写法及转义的键名。
        return (b'{"x":1.00e-09,"data":"' + b"a" * padding +
                b'","meta":{"messages":[{"content":' + old + b'}]},"mess\\u0061ges": [  { "content" : ' +
                prompt + b', "role": "system"}]}')

    pad = block - len(record(old, 0)) - 2
    source.write_bytes(record(old, pad) + b"\r\n" + record(new, block + 1) + b"\n\n" + record(old, 3))
    result = run(source)
    assert result.returncode == 0, result.stderr
    assert source.read_bytes() == record(new, pad) + b"\r\n" + record(new, block + 1) + b"\n\n" + record(new, 3)


def test_stale_turns_protected_and_unrelated_index_can_be_ignored(tmp_path):
    train, index = tmp_path / "train.jsonl", tmp_path / "turns.jsonl"
    original = encode(example(LEGACY_SPEAKER_DIGITS))
    meta = encode(turn(b"other dataset", 1))
    train.write_bytes(original)
    index.write_bytes(meta)
    assert run(train).returncode != 0
    assert train.read_bytes() == original and index.read_bytes() == meta
    subprocess.run([sys.executable, str(FOURTH / "Data-Scripts" / "update_train_prompt.py"),
                    str(train), "--no-turns"], check=True, timeout=30)
    assert json.loads(train.read_bytes())["messages"][0]["content"] == FOCUSED_SPEAKER_DIGITS
    assert index.read_bytes() == meta
