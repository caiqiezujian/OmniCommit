"""Exercise the offline migration and its training sidecars through the CLI."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import wave

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "Data-Scripts" / "replace_sft_prompt.py"
OLD = ("Transcribe new speech. Use <|DIRECT|> for text, <|WAIT|> to wait, "
       "and insert <|SPK_CHANGE|> when the speaker changes. Use digits for numbers.")
PREVIOUS = OLD + " Transcribe in the original language. Do not translate."
NEW = ("Transcribe speech exactly as spoken. Always follow the language of the current speech, "
       "regardless of the language of previous transcripts. Preserve all language switches. "
       "Never translate or paraphrase.\n\n"
       "Use <|DIRECT|> for new text and <|WAIT|> when no text is ready. "
       "Insert <|SPK_CHANGE|> when the speaker or language changes. Use digits for numbers.")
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
@pytest.mark.parametrize("original_prompt", [OLD, PREVIOUS])
def test_replaces_only_system_and_preserves_other_rows_and_sidecar(tmp_path, in_place, original_prompt):
    source = tmp_path / "train.1000ms.jsonl"
    destination = source if in_place else tmp_path / "converted.jsonl"
    unchanged = b"\n" + b"".join(line(row(prompt)) for prompt in (NEW, VERBATIM, OLD + " Custom."))
    original = line(row(original_prompt)) + unchanged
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


def index_record(raw, number):
    return dict(timestamp_line=number, languages=["zh", "ko"], turn_languages=[None, "ko"],
                train_sha256=hashlib.sha256(raw.rstrip(b"\r\n")).hexdigest())


@pytest.mark.parametrize("in_place", [True, False])
def test_paired_turns_index(tmp_path, in_place):
    source = tmp_path / "train.jsonl"
    index = tmp_path / "turns.jsonl"
    rows = [line(row(OLD)), line(row(PREVIOUS)), line(row(NEW))]
    original = b"".join(rows)
    source.write_bytes(original)
    metadata = b"".join(line(index_record(raw, n)) for n, raw in enumerate(rows, 1))
    index.write_bytes(metadata)
    result = run(source, "--in-place") if in_place else run(source)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["replaced"] == 2
    out = tmp_path if in_place else tmp_path / "prompt_v3"
    lines = (out / source.name).read_bytes().splitlines()
    assert [json.loads(raw) for raw in lines] == [row(NEW)] * 3
    assert [json.loads(raw) for raw in (out / index.name).read_bytes().splitlines()] == [
        index_record(raw, n) for n, raw in enumerate(lines, 1)]
    if not in_place:
        assert source.read_bytes() == original and index.read_bytes() == metadata
        assert (out / "train.jsonl.tokens.txt").read_bytes() == b"<|WAIT|>\n<|DIRECT|>\n<|SPK_CHANGE|>\n"
        assert run(source).returncode != 0
        assert (out / source.name).read_bytes().splitlines() == lines


@pytest.mark.parametrize("problem", ["short", "long", "mismatch"])
def test_stale_index_does_not_publish_or_modify_input(tmp_path, problem):
    source = tmp_path / "train.jsonl"
    index = tmp_path / "turns.jsonl"
    raw = line(row(PREVIOUS))
    source.write_bytes(raw)
    good = line(index_record(raw, 1))
    meta = {"short": b"", "long": good * 2, "mismatch": line(index_record(line(row(OLD)), 1))}[problem]
    index.write_bytes(meta)
    for flags in ([], ["--in-place"], ["--no-turns", "--in-place"]):
        result = run(source, *flags)
        assert result.returncode != 0 and "turns.jsonl" in result.stderr
        assert source.read_bytes() == raw and index.read_bytes() == meta
        assert not list((tmp_path / "prompt_v3").iterdir())
    assert run(source, "--no-turns").returncode == 0
    assert json.loads((tmp_path / "prompt_v3" / source.name).read_bytes()) == row(NEW)
    assert not (tmp_path / "prompt_v3" / index.name).exists()


def test_only_train_jsonl_is_required(tmp_path):
    source = tmp_path / "train.jsonl"
    item = row(PREVIOUS)
    item["messages"][-1]["content"] = "<|WAIT|>"
    raw = json.dumps(item, ensure_ascii=False).encode()
    source.write_bytes(raw)
    result = run(source)
    assert result.returncode == 0, result.stderr
    item["messages"][0]["content"] = NEW
    target = tmp_path / "prompt_v3" / source.name
    assert json.loads(target.read_bytes()) == item
    assert source.read_bytes() == raw
    assert Path(str(target) + ".tokens.txt").is_file()


def test_preflight_before_and_after_migration(tmp_path):
    sys.path.insert(0, str(SCRIPT.parents[1]))
    from fourth_asr.protocol import get_protocol
    from fourth_asr.recast import build_sft_row
    from fourth_asr.timestamped_source import Unit

    audio = tmp_path / "sample.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(3 * 16000 * 2))
    units = [Unit(0, 800, (("zh", "spk1", "几点？"),)),
             Unit(2050, 2900, (("ko", "spk2", "아홉 시요."),))]
    profile = get_protocol("speaker")
    items = [build_sft_row(values, audio, 48000, 16000, 1000, "normalized", protocol=profile,
                           silence_only=not values) for values in (units, [])]
    for item, prompt in zip(items, (PREVIOUS, OLD)):
        item["messages"][0]["content"] = prompt
    source = tmp_path / "train.jsonl"
    source.write_bytes(b"".join(map(line, items)))
    Path(str(source) + ".tokens.txt").write_text("\n".join(profile.tokens) + "\n", encoding="utf-8")
    target = tmp_path / "prompt_v3" / source.name
    result = run(source)
    assert result.returncode == 0, result.stderr
    for item in items:
        item["messages"][0]["content"] = NEW
    assert list(map(json.loads, target.read_bytes().splitlines())) == items
    checker = SCRIPT.parents[1] / "SFT-Scripts" / "check_sft.py"
    for dataset in (source, target):
        result = subprocess.run([sys.executable, str(checker), str(dataset), "--decode"],
                                capture_output=True, text=True, encoding="utf-8", timeout=30)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["checked_rows"] == 2
