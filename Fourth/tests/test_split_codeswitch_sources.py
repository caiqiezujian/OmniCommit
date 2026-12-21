"""Split recordings by distinct nonempty synthesis clip paths."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Data-Scripts"))
from split_codeswitch_sources import run


def test_split_preserves_original_rows_in_order_across_batches(tmp_path):
    source, dest = tmp_path / "in.jsonl", tmp_path / "split"
    pair = '  {"synthesis": {"clips":[{"audio":" a "},{"audio":"乙"}]}}  '.encode()
    duplicate = (b'{"synthesis":{"clips":[{"audio":"a"},{"audio":" a "},{"audio":" "},'
                 b'{},{"audio":null},null]},"padding":"' + b"x" * 1048576 + b'"}')
    missing = b'{"audios":["a","b"]}'
    three = b'{"synthesis":{"clips":[{"audio":"a"},{"audio":"b"},{"audio":"c"}]}}'
    original = b"\xef\xbb\xbf" + b"\r\n".join([pair, duplicate, b" \t", missing, b"", three])
    source.write_bytes(original)

    run(source, dest, workers=2)

    assert (dest / "with_source_pair.jsonl").read_bytes() == pair + b"\n" + three + b"\n"
    assert (dest / "without_source_pair.jsonl").read_bytes() == duplicate + b"\n" + missing + b"\n"
    assert source.read_bytes() == original


def test_bad_json_leaves_no_partial_split(tmp_path):
    source, dest = tmp_path / "in.jsonl", tmp_path / "split"
    source.write_bytes(b'{}\n' + b" " * 1048576 + b"\n{}{}\n")
    with pytest.raises(ValueError, match="第 3 行"):
        run(source, dest, workers=1)
    assert not dest.exists()


def test_existing_split_is_preserved(tmp_path):
    source, dest = tmp_path / "in.jsonl", tmp_path / "split"
    source.write_bytes(b"{}\n")
    dest.mkdir()
    previous = dest / "with_source_pair.jsonl"
    previous.write_bytes(b"previous\n")
    with pytest.raises(FileExistsError):
        run(source, dest, workers=1)
    assert previous.read_bytes() == b"previous\n"
    assert not (dest / "without_source_pair.jsonl").exists()
