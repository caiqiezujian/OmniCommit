"""Exercise the standalone selector with synthetic annotations and no audio."""
import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "Data-Scripts" / "select_timestamp_rework.py"


def record(name, text="今天下午见。", *, duration=1300, language=None):
    unit = dict(start_ms=500, end_ms=500 + duration, text=text)
    if language:
        unit["language"] = language
    return dict(audio=f"/missing/{name}.wav", timestamps=[unit])


def merged(name, parts):
    spans = [dict(start_ms=a, end_ms=b, text_plain=t, language="zh") for a, b, t in parts]
    segment = dict(start_ms=spans[0]["start_ms"], end_ms=spans[-1]["end_ms"],
                   text_plain="".join(s["text_plain"] for s in spans), spans=spans)
    return dict(audios=[f"/missing/{name}.wav"], timestamps=[segment], metadata={"keep": [1, "原文"]})


def save(path, rows):
    lines = [r if isinstance(r, str) else json.dumps(r, ensure_ascii=False) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def run(source, output, *, workers=1, sample_size=10, seed=41, matches=None, fail=False):
    assert SCRIPT.is_file()
    cmd = [sys.executable, "-I", "-S", "-X", "utf8", str(SCRIPT), str(source), str(output),
           "--workers", str(workers), "--sample-size", str(sample_size), "--seed", str(seed)]
    if matches:
        cmd.extend(["--matches", str(matches)])
    result = subprocess.run(cmd, capture_output=True, encoding="utf-8")
    if fail:
        assert result.returncode != 0
        assert not output.exists()
    else:
        assert result.returncode == 0, result.stdout + result.stderr


def test_leaf_duration_segment_fallback_and_physical_line_numbers(tmp_path):
    short = merged("短标注", [(500, 1800, "今天下午"), (1800, 3100, "我们一起"),
                             (3100, 4400, "研究新的"), (4400, 5700, "测试方案。")])
    long = merged("长标注", [(500, 1800, "今天下午"), (1800, 6800, "我们一起研究新的测试方案。")])
    fallback = record("无子标注", "我们明天早上一起去公园散步。", duration=5000)
    source = save(tmp_path / "时间戳.jsonl", [short, long, "{broken", fallback])
    original = source.read_bytes()
    output = tmp_path / "results"
    run(source, output, workers=2)
    assert source.read_bytes() == original
    assert read(output / "selected.jsonl") == [long, fallback]
    assert read(output / "controls.jsonl") == [short]
    assert [r["line"] for r in read(output / "invalid.jsonl")] == [3]
    issues = read(output / "issues.jsonl")
    assert [r["line"] for r in issues] == [2, 4]
    for issue in issues:
        reasons = issue["reasons"]
        assert isinstance(reasons, list) and reasons
        assert all(isinstance(reason, str) and reason for reason in reasons)
    summary = json.loads((output / "summary.json").read_bytes())
    assert (summary["rows"], summary["selected"], summary["unflagged"], summary["invalid"]) == (4, 2, 1, 1)


def test_language_mismatch_with_term_mixed_and_correctly_tagged_controls(tmp_path):
    sentence = "We will meet outside the central station tomorrow."
    mismatch = record("错标", sentence, language="zh", duration=1900)
    clean = [record("术语", "Open Source", language="zh"),
             record("混合", "今天介绍一下 Python 工具。", language="zh"),
             record("英文", sentence, language="en", duration=1900)]
    source = save(tmp_path / "input.jsonl", [*clean, mismatch])
    output = tmp_path / "results"
    run(source, output)
    assert read(output / "selected.jsonl") == [mismatch]
    assert [r["line"] for r in read(output / "issues.jsonl")] == [4]
    assert sorted(r["audio"] for r in read(output / "controls.jsonl")) == sorted(r["audio"] for r in clean)


def test_reproducible_sampling_of_unflagged_rows_across_workers(tmp_path):
    clean = [record(i) for i in range(1100)]
    flagged = [record(f"long{i}", duration=6000) for i in range(2)]
    source = save(tmp_path / "input.jsonl", [flagged[0], *clean, flagged[1], "{broken"])
    samples = []
    for i, (workers, seed) in enumerate([(1, 27), (2, 27), (2, 86)]):
        output = tmp_path / f"results{i}"
        run(source, output, workers=workers, seed=seed, sample_size=9)
        assert read(output / "selected.jsonl") == flagged
        assert [r["line"] for r in read(output / "issues.jsonl")] == [1, 1102]
        controls = read(output / "controls.jsonl")
        assert len(controls) == len({r["audio"] for r in controls}) == 9
        assert all(r in clean for r in controls)
        samples.append(controls)
    assert samples[0] == samples[1]
    assert {r["audio"] for r in samples[0]} != {r["audio"] for r in samples[2]}


def write_matches(source, hits):
    folder = source.parent / "long_wait_spans"
    folder.mkdir()
    (folder / "summary.json").write_text(json.dumps({"timestamps": [str(source.resolve())]}), "utf-8")
    return save(folder / "matches.jsonl", [
        dict(timestamp_source=0, timestamp_line=line, train_line=i, audio=audio)
        for i, (line, audio) in enumerate(hits, 10)
    ])


def test_matches_include_short_rows_once_in_source_order(tmp_path):
    short, long, clean = record("short"), record("long", duration=5000), record("other")
    source = save(tmp_path / "input.jsonl", [short, clean, long])
    matches = write_matches(source, [(3, long["audio"]), (1, short["audio"]), (1, short["audio"])])
    output = tmp_path / "results"
    run(source, output, matches=matches)
    assert read(output / "selected.jsonl") == [short, long]
    assert [r["line"] for r in read(output / "issues.jsonl")] == [1, 3]
    assert read(output / "controls.jsonl") == [clean]


@pytest.mark.parametrize("line,audio", [(1, "/elsewhere/one.wav"), (2, "/missing/one.wav")])
def test_stale_match_aborts_without_publishing(tmp_path, line, audio):
    source = save(tmp_path / "input.jsonl", [record("one")])
    matches = write_matches(source, [(line, audio)])
    run(source, tmp_path / "results", matches=matches, fail=True)


def test_matches_from_different_timestamp_file_with_same_basename(tmp_path):
    row = record("same")
    original = save(tmp_path / "input.jsonl", [row])
    matches = write_matches(original, [(1, row["audio"])])
    other = tmp_path / "other"
    other.mkdir()
    source = save(other / original.name, [row])
    run(source, tmp_path / "results", matches=matches, fail=True)


def test_mixed_wait_never_selects_a_row_by_itself(tmp_path):
    # The same original recording can have one mixed window and one 1s-grid window.
    clean = merged("clean", [(i*1000, (i+1)*1000, "短句") for i in range(8)])
    flagged = record("coarse", duration=8000)
    both = record("both", duration=4600)
    source = save(tmp_path/"source.jsonl", [clean, flagged, both])
    matches = write_matches(source, [(1, clean["audios"][0]), (2, flagged["audio"]),
                                     (3, both["audio"]), (3, both["audio"])])
    save(matches, [dict(hit, group=group) for hit, group in
                   zip(read(matches), ("mixed", "mixed", "regular", "mixed"))])
    run(source, tmp_path/"out", matches=matches)
    assert read(tmp_path/"out/selected.jsonl") == [flagged, both]
    assert read(tmp_path/"out/controls.jsonl") == [clean]
    coarse, single = read(tmp_path/"out/issues.jsonl")
    assert "long_unit" in coarse["reasons"] and "wait_match" not in coarse["reasons"]
    assert single["reasons"] == ["wait_match"]
    summary = json.loads((tmp_path/"out/summary.json").read_bytes())
    assert summary["mixed_only_selected"] == summary["mixed_only_unflagged"] == 1


def test_routes_separate_sparse_script_and_internal_sentence_stops(tmp_path):
    sparse = record("sparse", "He gets 7900 from Ray Miller.", duration=16240, language="en")
    multi = record("multiple", "先给你打个电话。我们一会儿再讨论。", duration=3800, language="zh")
    mismatch = record("tag", "We should confirm the meeting time again.", duration=2500, language="zh")
    decimal = record("normal", "模型的参数是 3.14。", duration=3400, language="zh")
    source = save(tmp_path/"input.jsonl", [sparse, multi, mismatch, decimal])
    run(source, tmp_path/"out")
    a, b, c = read(tmp_path/"out/issues.jsonl")
    assert "sparse_text" in a["reasons"] and a["route"] == "review_first"
    assert b["reasons"] == ["multi_sentence"] and b["route"] == "resplit"
    assert c["reasons"] == ["script_mismatch"] and c["route"] == "review_first"
    assert read(tmp_path/"out/controls.jsonl") == [decimal]
