"""Exercise the offline migration through its CLI without opening source audio."""
import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "Data-Scripts" / "replace_sft_prompt.py"
OLD = ("Transcribe new speech. Use <|DIRECT|> for text, <|WAIT|> to wait, "
       "and insert <|SPK_CHANGE|> when the speaker changes. Use digits for numbers.")
NEW = OLD + " Transcribe in the original language. Do not translate."
VERBATIM = OLD.replace("Use digits for numbers.", "Preserve spoken numbers.")


def row(prompt):
    return {
        "audios": ["/missing/chunk1.wav", "/missing/chunk2.wav"],
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": "<audio>"},
            {"role": "assistant", "content": "<|WAIT|>"},
            {"role": "user", "content": "<audio>"},
            {"role": "assistant", "content": "<|DIRECT|>好。<|SPK_CHANGE|> Hello."},
        ],
        "recast": {"chunk_ms": 1000, "source_audio": "/missing/original.wav"},
        "metadata": {"source_instruction": OLD},
    }


def line(record):
    return b"  " + json.dumps(record, ensure_ascii=False).encode("utf-8") + b" \r\n"


def run(*args):
    return subprocess.run([sys.executable, "-I", "-X", "utf8", str(SCRIPT), *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8", timeout=15)


@pytest.mark.parametrize("in_place", [True, False])
def test_replaces_only_system_and_preserves_other_rows_and_sidecar(tmp_path, in_place):
    source = tmp_path / "train.1000ms.jsonl"
    destination = source if in_place else tmp_path / "converted.jsonl"
    unchanged = b"\n" + b"".join(line(row(prompt)) for prompt in (NEW, VERBATIM, OLD + " Custom."))
    original = line(row(OLD)) + unchanged
    source.write_bytes(original)
    inventory = b"<|WAIT|>\r\n<|DIRECT|>\r\n<|SPK_CHANGE|>\r\n"
    Path(str(source) + ".tokens.txt").write_bytes(inventory)

    result = run(source, "--in-place") if in_place else run(source, "--output", destination)
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert (summary["rows"], summary["replaced"], summary["already_current"], summary["other_prompts"]) == (4, 1, 1, 2)
    output = destination.read_bytes()
    first, rest = output.split(b"\n", 1)
    assert json.loads(first) == row(NEW)
    assert rest == unchanged
    assert Path(str(destination) + ".tokens.txt").read_bytes() == inventory
    if not in_place:
        assert source.read_bytes() == original

    rerun = run(destination, "--in-place")
    assert rerun.returncode == 0, rerun.stderr
    summary = json.loads(rerun.stdout)
    assert (summary["replaced"], summary["already_current"], summary["other_prompts"]) == (0, 2, 2)
    assert destination.read_bytes() == output


@pytest.mark.parametrize("bad", [b"invalid json\n", line({"messages": [{"role": "user", "content": OLD}]})])
@pytest.mark.parametrize("in_place", [True, False])
def test_error_after_valid_rows_leaves_no_partial_result(tmp_path, bad, in_place):
    source = tmp_path / "train.1000ms.jsonl"
    original = line(row(OLD)) + bad
    source.write_bytes(original)
    target = tmp_path / "converted.jsonl"
    result = run(source, "--in-place") if in_place else run(source, "--output", target)
    assert result.returncode != 0
    assert "第 2 行" in result.stderr
    assert source.read_bytes() == original
    assert not target.exists()
    assert not Path(str(target) + ".tokens.txt").exists()
