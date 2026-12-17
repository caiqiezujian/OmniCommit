"""Run the 1 s experiment from a timestamp JSONL through Fourth's training reader."""
import json
import os
from pathlib import Path
import subprocess
import sys
import wave

import pytest


FOURTH = Path(__file__).resolve().parents[1]
SCRIPTS = FOURTH / "Data-Scripts"
sys.path[:0] = [str(FOURTH), str(SCRIPTS)]
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT, get_protocol
from fourth_asr.sft_checks import read_tokens, validate_row
from mix_chunk_lengths import mix_dataset, mix_row


TRAIN = "train.1000ms.jsonl"
PROFILE = get_protocol("speaker")


def run_script(source, out, *options, script="recast_1s_experiment.py", check=True):
    return subprocess.run(
        [sys.executable, str(SCRIPTS / script), str(source), "--output-dir", str(out), *options],
        cwd=source.parent, env=dict(os.environ, PYTHONIOENCODING="utf-8"), timeout=60, check=check,
    )


def record(tmp_path, index, texts, times):
    path = tmp_path / f"sample-{index}.wav"
    with wave.open(str(path), "wb") as wav:
        # Include an incomplete last second. Only the decoded input may be padded.
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(index.to_bytes(2, "little") * 68000)
    return json.dumps({
        "audios": [path.name],
        "messages": [{"role": "assistant", "content": "".join(texts)}],
        "output": {"segments": [{"source_text": text} for text in texts]},
        "timestamps": times,
    }, ensure_ascii=False)


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def replies(row):
    return [msg["content"] for msg in row["messages"][2:2 + 2 * len(row["audios"]):2]]


def transcript(row):
    return "".join(PROFILE.parse_reply(reply) for reply in replies(row))


def test_parallel_cli_preserves_reference_and_protects_language_wait(tmp_path):
    times = [
        dict(start_ms=50, end_ms=1780, spans=[
            dict(start_ms=50, end_ms=640, language="zh", speaker="spk1", text_plain="好。"),
            dict(start_ms=1120, end_ms=1780, language="zh", speaker="spk1", text_plain="明天见。"),
        ]),
        dict(start_ms=2450, end_ms=2790),
        dict(start_ms=3080, end_ms=3830),
    ]
    texts = ["<zh><spk1>好。明天见。", "<en><spk1>See", "<en><spk1> you."]
    # More than one worker batch, with a bad line inside the first and another beyond the limit.
    lines = [record(tmp_path, i, texts, times) for i in range(1, 10)]
    lines.insert(2, "{")
    lines.append("null")
    source = tmp_path / "input.jsonl"
    original = ("\n".join(lines) + "\n").encode()
    source.write_bytes(original)
    old, single, parallel = (tmp_path / name for name in ("old", "single", "parallel"))
    run_script(source, old, "--legacy", script="recast_1s.py")
    options = ("--language-window-ms", "1000", "--early-clauses", "--limit", "10")
    for out, workers in ((single, "1"), (parallel, "2")):
        run_script(source, out, "--workers", workers, *options)
        summary = json.loads((out / "summary.json").read_bytes())
        assert (summary["kept"], summary["rejected"]) == (9, 1)
        error, = rows(out / "rejected.jsonl")
        assert error["line"] == 3 and error["error"]
        assert "明天见。" in (out / "compare.md").read_text(encoding="utf-8")
        assert (out / "token.txt").read_bytes() == (out / (TRAIN + ".tokens.txt")).read_bytes()
    assert source.read_bytes() == original
    for name in (TRAIN, "rejected.jsonl", "token.txt", "compare.md"):
        assert (parallel / name).read_bytes() == (single / name).read_bytes()

    inventory = read_tokens(parallel / "token.txt")
    assert inventory == read_tokens(old / "token.txt") == set(PROFILE.tokens)
    before, after = rows(old / TRAIN), rows(parallel / TRAIN)
    assert len(before) == len(after) == 9
    for i, (base, row) in enumerate(zip(before, after), 1):
        validate_row(row, inventory, decode=True)
        assert Path(row["recast"]["source_audio"]).name == f"sample-{i}.wav"
        assert row["audios"] == base["audios"]
        assert transcript(row) == transcript(base) == "好。明天见。" + SPK_CHANGE + "See you."
        assert replies(base)[:2] == [WAIT, DIRECT + "好。明天见。"]
        assert replies(row) == [DIRECT + "好。", DIRECT + "明天见。", WAIT,
                                DIRECT + SPK_CHANGE + "See you.", WAIT]
        assert {"turn": 3, "kind": "switch_deferred"} in row["recast"]["events"]

    # A forced merge of turns 2 and 3 would swallow the extra WAIT, without touching the tag.
    with pytest.raises(ValueError):
        mix_row(after[0], [1, 2, 1, 1], PROFILE)
    mixed = tmp_path / "mixed.jsonl"
    assert mix_dataset(parallel / TRAIN, mixed, seed=17)["changed_rows"] == 1
    changed, = [(a, b) for a, b in zip(after, rows(mixed)) if a != b]
    row, merged = changed
    validate_row(merged, inventory, decode=True)
    assert merged["audios"][1:] == row["audios"][2:]
    assert replies(merged) == [DIRECT + "好。明天见。", WAIT, DIRECT + SPK_CHANGE + "See you.", WAIT]
    assert {"turn": 2, "kind": "switch_deferred"} in merged["recast"]["events"]


def test_same_language_switch_and_refuse_overwrite(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text(record(tmp_path, 1, ["<zh><spk1>几点？", "<zh><spk2>九点。"],
                             [dict(start_ms=0, end_ms=750), dict(start_ms=1400, end_ms=1800)]) + "\n",
                      encoding="utf-8")
    out = tmp_path / "train"
    run_script(source, out, "--language-window-ms", "1000")
    row, = rows(out / TRAIN)
    validate_row(row, decode=True)
    assert replies(row) == [DIRECT + "几点？", DIRECT + SPK_CHANGE + "九点。", WAIT, WAIT, WAIT]
    assert not any(e["kind"] == "switch_deferred" for e in row["recast"]["events"])
    snapshot = {p.name: p.read_bytes() for p in out.iterdir()}
    assert run_script(source, out, "--limit", "1", check=False).returncode != 0
    assert {p.name: p.read_bytes() for p in out.iterdir()} == snapshot
