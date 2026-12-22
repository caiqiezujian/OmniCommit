"""Check source-segment fidelity and one-turn switch deferral in the 1 s builder."""
import json
from pathlib import Path
import subprocess
import sys
import wave

import pytest


FOURTH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT
from fourth_asr.sft_checks import validate_row
from recast_1s import main as recast


def test_original_end_times_and_actions_through_training_reader(tmp_path):
    audio = tmp_path / "meeting.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(3500 * 16 * 2))

    # In the merge workflow a split decimal can move "3." into the second
    # turn. Here it must be committed at its original end, exactly 1000 ms.
    texts = ["<en><spk1>3.", "14", "<zh><spk1>收到了。", "<en><spk2> Yes.",
             "<en><spk2> See you.<zh><spk1>再见。"]
    times = [{"start_ms": start, "end_ms": end} for start, end in
             [(930, 1000), (1000, 1010), (1120, 1580), (1600, 1720), (1850, 3250)]]
    # A first child ends in turn 2. Even with validated subsegment times,
    # a mixed source segment is submitted only when its parent has ended.
    times[-1]["spans"] = [
        {"start_ms": 1850, "end_ms": 1980, "language": "en", "speaker": "spk2", "text": " See you."},
        {"start_ms": 2600, "end_ms": 3250, "language": "zh", "speaker": "spk1", "text": "再见。"},
    ]
    record = {"audios": [audio.name], "messages": [{"role": "assistant", "content": "".join(texts)}],
              "output": json.dumps({"segments": [{"source_text": text, "action": "WAIT"} for text in texts]}),
              "timestamps": times}
    source = tmp_path / "source.jsonl"
    original = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    source.write_bytes(original)
    out = tmp_path / "training"
    subprocess.run([sys.executable, str(FOURTH / "Data-Scripts/recast_1s.py"), str(source),
                    "--output-dir", str(out), "--tail-policy", "keep", "--legacy"], check=True)
    train = out / "train.1000ms.jsonl"
    row = json.loads(train.read_bytes())
    assert source.read_bytes() == original
    assert (out / "rejected.jsonl").read_bytes() == b""
    assert row["recast"]["merged_units"] == 0
    assert [m["content"] for m in row["messages"] if m["role"] == "assistant"] == [
        DIRECT + "3.", DIRECT + "14" + SPK_CHANGE + "收到了。", DIRECT + SPK_CHANGE + " Yes.",
        DIRECT + " See you." + SPK_CHANGE + "再见。", WAIT,
    ]
    assert row["messages"][-2]["content"] == EOS
    refs = [decode_chunk_ref(ref) for ref in row["audios"]]
    assert [(ref["start"], ref["end"]) for ref in refs] == [(0, 1), (1, 2), (2, 3), (3, 3.5)]
    assert all(Path(ref["path"]) == audio for ref in refs)
    assert Path(str(train) + ".tokens.txt").read_bytes() == (out / "token.txt").read_bytes()
    checked = subprocess.run([sys.executable, str(FOURTH / "SFT-Scripts/check_sft.py"), str(train), "--decode"],
                             capture_output=True, check=True)
    assert json.loads(checked.stdout)["checked_rows"] == 1


def run_recast(tmp_path, segments, duration_ms, *options):
    with wave.open(str(tmp_path / "sample.wav"), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(duration_ms * 16 * 2))
    record = {
        "audios": ["sample.wav"],
        "messages": [{"role": "assistant", "content": "".join(s[2] for s in segments)}],
        "output": {"segments": [{"source_text": s[2]} for s in segments]},
        "timestamps": [dict(start_ms=s[0], end_ms=s[1], **(s[3] if len(s) > 3 else {}))
                       for s in segments],
    }
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(record) + "\n", encoding="utf-8")
    out = tmp_path / "training"
    assert recast([str(source), "--output-dir", str(out), *options]) == 0
    row = json.loads((out / "train.1000ms.jsonl").read_bytes())
    validate_row(row, decode=True)
    n = len(row["audios"])
    replies = [m["content"] for m in row["messages"][2:2+2*n:2]]
    deferred = [e["turn"] for e in row["recast"]["events"] if e["kind"] == "switch_deferred"]
    stats = json.loads((out / "summary.json").read_bytes())["by_chunk_ms"]["1000"]
    assert stats["switch_deferred_turns"] == len(deferred)
    assert stats["wait_audio_turns"] == replies.count(WAIT)
    return replies, deferred


@pytest.mark.parametrize("audio,expected,deferred", [
    ("A B B", "A - +BB", [2]),
    ("AB B", "A +BB", [1]),
    ("A B C C", "A - +B +CC", [2, 3]),
    ("AB C C", "A +B +CC", [1, 2]),
    ("AB B C C", "A +BB - +CC", [1, 3]),
    ("AB BC C", "A +BB +CC", [1, 2]),
    ("A B A A", "A - +B +AA", [2, 3]),
    ("ABC C", "A+B +CC", [1]),
    ("AB - -", "A +B -", [1]),
    ("A B C", "A - +B+C", [2]),
    ("AB", "A+B", []),
    ("A A A", "A A A", []),
])
def test_speaker_changes_on_one_second_grid(tmp_path, audio, expected, deferred):
    # Each space separates audio turns. '+' denotes a marker and '-' silence/WAIT.
    turns = audio.split()
    segments = []
    for i, turn in enumerate(turns):
        if turn == "-":
            continue
        for j, who in enumerate(turn):
            start = i * 1000 + j * 300
            speaker = "ABC".index(who) + 1
            segments.append((start, start + 250, f"<zh><spk{speaker}>{who}"))
    replies, actual = run_recast(tmp_path, segments, len(turns) * 1000, "--legacy")
    assert replies == [WAIT if t == "-" else DIRECT + t.replace("+", SPK_CHANGE)
                       for t in expected.split()]
    assert actual == deferred


def test_natural_wait_not_extended_and_short_final_audio_flushes(tmp_path):
    replies, deferred = run_recast(tmp_path, [
        (0, 1000, "<zh><spk1>几点？"),
        (1000, 3800, "<ko><spk2>내일 아홉 시요."),
        (4100, 4300, "<zh><spk1>好。"),
        (5000, 5150, "<ko><spk2>네."),
    ], 6000, "--tail-policy", "annotated-prefix")
    # The existing short open-tail rule removes the final period, not the word.
    assert replies == [DIRECT + "几点？", WAIT, WAIT, DIRECT + SPK_CHANGE + "내일 아홉 시요.",
                       WAIT, DIRECT + SPK_CHANGE + "好。" + SPK_CHANGE + "네"]
    assert deferred == [5]


def test_mixed_parent_uses_child_onset_without_early_release(tmp_path):
    spans = [dict(language="zh", speaker="spk1", text_plain="好。", start_ms=0, end_ms=600),
             dict(language="en", speaker="spk2", text_plain=" Yes.", start_ms=1200, end_ms=1500)]
    replies, deferred = run_recast(tmp_path, [
        (0, 1700, "<zh><spk1>好。<en><spk2> Yes.", {"spans": spans}),
        (1800, 1900, "<en><spk2> Go"),
        (2000, 2500, "<en><spk2> ahead."),
    ], 3000, "--legacy")
    assert replies == [WAIT, DIRECT + "好。", DIRECT + SPK_CHANGE + " Yes. Go ahead."]
    assert deferred == [2]


def test_overlap_preserves_order_and_does_not_add_a_second_wait(tmp_path):
    replies, deferred = run_recast(tmp_path, [
        (0, 1900, "<zh><spk1>稍等一下。"),
        (700, 950, "<zh><spk2>好。"),
        (2050, 2800, "<en><spk2> OK."),
    ], 4000)
    assert replies == [WAIT, DIRECT + "稍等一下。" + SPK_CHANGE + "好。",
                       WAIT, DIRECT + SPK_CHANGE + " OK."]
    assert deferred == [3]


def test_tagged_language_and_speaker_boundaries_after_wait(tmp_path):
    audio = tmp_path / "tagged.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(3 * 16000 * 2))

    segments = [
        (0, 500, "<zh><spk1>会议"),
        (500, 900, "<zh><spk1>用 Zoom。"),   # Explicitly still zh.
        (1800, 2100, "<en>Yes."),             # First en text is due after WAIT.
        (2100, 2300, "<en><spk1> OK."),
        (2300, 2500, "<zh>收到。"),
        (2500, 2700, "<spk2>好。"),           # Only the speaker changes.
        (2700, 3000, "<en><spk1>Bye."),      # Both change together.
    ]
    record = {
        "audios": [audio.name],
        "messages": [{"role": "assistant", "content": "".join(s[2] for s in segments)}],
        "output": {"segments": [{"source_text": text} for _, _, text in segments]},
        "timestamps": [{"start_ms": a, "end_ms": b} for a, b, _ in segments],
    }
    source = tmp_path / "timestamped.jsonl"
    source.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

    for entry, extra, third_reply in [
        ("recast_1s", ["--tail-policy", "keep", "--continuation-gap-ms", "300"],
         DIRECT + SPK_CHANGE + "Yes. OK." + SPK_CHANGE + "收到。" + SPK_CHANGE + "好。" + SPK_CHANGE + "Bye."),
        ("build_sft", ["--release-on", "merged-unit"],
         DIRECT + "Yes. OK.收到。" + SPK_CHANGE + "好。" + SPK_CHANGE + "Bye."),
    ]:
        out = tmp_path / entry
        subprocess.run([sys.executable, str(FOURTH / f"Data-Scripts/{entry}.py"), str(source),
                        "--output-dir", str(out), *extra], check=True)
        assert not (out / "rejected.jsonl").read_bytes()
        row = json.loads((out / "train.1000ms.jsonl").read_bytes())
        replies = [m["content"] for m in row["messages"] if m["role"] == "assistant"]
        assert replies == [DIRECT + "会议用 Zoom。", WAIT, third_reply, WAIT]
        changes = [e["turn"] for e in row["recast"]["events"] if e["kind"] == "speaker_change"]
        assert changes == [3]


def test_parallel_recast_matches_serial_artifacts_in_input_order(tmp_path):
    audio = tmp_path / "source.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(2 * 16000 * 2))

    source = tmp_path / "input.jsonl"
    rejected_lines = [1, 19, 41]
    valid_lines = [n for n in range(1, 46) if n not in rejected_lines]
    with source.open("w", encoding="utf-8") as writer:
        for n in range(1, 46):
            if n in rejected_lines:
                writer.write("broken json\n")
                continue
            texts = [f"<zh><spk1>编号{n}。", "<en><spk1>Done."]
            # The largest gaps are tied on different batches. The earliest line wins.
            start = 1600 if n in (2, 34) else 1000
            record = dict(audios=[audio.name], messages=[dict(role="assistant", content="".join(texts))],
                          output={"segments": [{"source_text": text} for text in texts]},
                          timestamps=[dict(start_ms=0, end_ms=200), dict(start_ms=start, end_ms=1900)])
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")

    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    for workers, out in [(1, serial), (2, parallel)]:
        subprocess.run([sys.executable, str(FOURTH / "Data-Scripts/recast_1s.py"), str(source),
                        "--output-dir", str(out), "--workers", str(workers),
                        "--tail-policy", "short-open", "--legacy"], check=True)
    names = {"train.1000ms.jsonl", "rejected.jsonl", "summary.json", "token.txt",
             "train.1000ms.jsonl.tokens.txt"}
    assert {p.name for p in parallel.iterdir()} == {p.name for p in serial.iterdir()} == names
    for name in names:
        assert (parallel / name).read_bytes() == (serial / name).read_bytes()
    report = json.loads((parallel / "summary.json").read_bytes())
    assert (report["kept"], report["rejected"]) == (len(valid_lines), len(rejected_lines))
    assert report["longest_unannotated_gap"] == dict(line=2, start_ms=200, end_ms=1600, duration_ms=1400)
    assert [json.loads(line)["line"] for line in (parallel / "rejected.jsonl").read_bytes().splitlines()] == rejected_lines
    rows = [json.loads(line) for line in (parallel / "train.1000ms.jsonl").read_bytes().splitlines()]
    assert [row["messages"][2]["content"] for row in rows] == [DIRECT + f"编号{n}。" for n in valid_lines]
    assert all(row["messages"][-1]["content"] == DIRECT + SPK_CHANGE + "Done" for row in rows)


def test_invalid_worker_count_rejected_before_creating_output(tmp_path):
    source = tmp_path / "input.jsonl"
    source.touch()
    out = tmp_path / "training"
    result = subprocess.run([sys.executable, str(FOURTH / "Data-Scripts/recast_1s.py"), str(source),
                             "--output-dir", str(out), "--workers", "0"], capture_output=True)
    assert result.returncode == 2
    assert b"--workers" in result.stderr
    assert not out.exists()
