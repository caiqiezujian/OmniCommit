"""Only JSONL files are created. No source WAV or inference package is required."""
from argparse import Namespace
import json
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"Data-Scripts"), str(HERE.parent), str(HERE)]
import find_long_wait_spans as find
from test_audit_sft_quality import execute, save, row, example_stamp, DIRECT, SPK_CHANGE

LONG = "我们今天主要讨论一下人工智能技术在未来的发展方向。"


def stamp(path, *parts):
    return dict(audio=path, timestamps=[dict(start_ms=start, end_ms=end, text=text)
                                       for start, end, text in parts])


def build(root, data):
    train = save(root/"train.jsonl", [r for r, _ in data])
    ts = save(root/"ts.jsonl", [t for _, t in reversed(data) if t is not None])
    execute(train, "audit", timestamps=[ts])
    return root/"audit"


def scan(folder, name="cases", **kw):
    args = dict(workers=1, examples=5, min_chars=20, export_rows=False)
    args.update(kw)
    return find.run(Namespace(audit_dir=folder, output_dir=folder/name, **args))


def rows(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def test_actual_audit_cli_no_audio_packages_and_residual_and_nonempty_all_wait(tmp_path):
    a, b, c = "/missing/ordinary.wav", "/missing/silence.wav", "/missing/take_residual.wav"
    source = example_stamp(a, "uncut", LONG)
    source["timestamps"][0].update(end_ms=8750)
    source["timestamps"][0]["spans"][0]["end_ms"] = 8500
    train = row([None]*8+[LONG], a)
    folder = build(tmp_path, [(train, source), (row([None]*9, b, silent=True), None),
                              (row([None]*12, c, silent=True), None)])
    files = [tmp_path/"train.jsonl", tmp_path/"ts.jsonl", folder/"wait_windows.jsonl", folder/"summary.json"]
    original = [p.read_bytes() for p in files]
    subprocess.run([sys.executable, "-X", "utf8", "-I", "-S", find.__file__, str(folder),
                    "--workers", "2", "--export-rows"], check=True)
    assert original == [p.read_bytes() for p in files]
    out = folder/"long_wait_spans"
    counts = json.loads((out/"summary.json").read_bytes())["counts"]
    assert counts["silence"] == 2 and counts["windows"] == counts["matches"] == 1
    assert counts["priority_eight"] == 1
    hit, = rows(out/"matches.jsonl")
    assert hit["first_turn"] == 1 and hit["last_turn"] == 8 and hit["direct_turn"] == 9
    assert hit["wait_chunks_ms"] == [1000]*8 and hit["direct"] == DIRECT+LONG
    assert hit["whole_reply"] and hit["units"][0]["end_ms"] == 8500
    assert hit["units"][0]["origin"] == "span" and hit["units"][0]["coverage_pct"] == 100
    assert [hit] == rows(out/"eight_wait.jsonl") == rows(out/"priority.jsonl")
    assert rows(out/"matched_train.jsonl") == [train]
    assert rows(out/"matched_timestamps.jsonl") == [source]
    assert LONG in (out/"examples.txt").read_text("utf-8")


@pytest.mark.parametrize("stop,category", [(6000, "late"), (6200, "other")])
def test_wrong_unit_repeated_words_and_overlapping_short_unit(tmp_path, stop, category):
    a, b, c = "/a.wav", "/b.wav", "/c.wav"
    # A previously committed fragment covers 100% of the wait. Only a different
    # occurrence of the same text (covering 600 ms) lands in the next turn.
    wrong = stamp(a, (1000, 9400, "相同内容"), (8400, 9500, "相同内容"))
    # An earlier ending overlap puts the same long span outside the uncut group.
    other = stamp(b, (0, 8500, LONG), (4000, stop, "嗯"))
    future = stamp(c, (0, 9800, "提前提交"))
    folder = build(tmp_path, [
        (row(["相同内容"]+[None]*8+["相同内容"], a), wrong),
        (row([None]*8+[LONG+"嗯"], b), other),
        (row([None]*8+["提前提交", None], c), future)])
    entries = rows(folder/"wait_windows.jsonl")
    assert entries[0]["shape"] == "uncut_dense" and entries[0]["in_next"]
    assert entries[1]["case"] == category
    counts = scan(folder)
    assert counts["checked"] == 3 and counts["not_confirmed"] == 2
    hit, = rows(folder/"cases"/"matches.jsonl")
    assert hit["audio"] == b and [u["text"] for u in hit["units"]] == [LONG, "嗯"]
    assert hit["whole_reply"] and hit["coverage_pct"] == 100 and hit["evidence"] == "long_unit"
    assert hit["units"][0]["origin"] == "segment"


def test_precise_grid_and_threshold_and_multiple_occurrences(tmp_path):
    a, b, c, d, e = (f"/missing/{x}.wav" for x in "abcde")
    t = SPK_CHANGE + "明早九点到。"
    repeated = row([None]*5 + [LONG] + [None]*8 + [t], a, [1]*14+[.5])
    data = [
        (repeated, stamp(a, (1000, 5500, LONG), (6000, 14500, t[len(SPK_CHANGE):]))),
        (row([None, LONG], b, [8, 1]), stamp(b, (0, 8500, LONG))),
        (row([None]*5 + [LONG], c), stamp(c, (1001, 5400, LONG))),
        (row([None]*8 + [LONG], d), stamp(d, (0, 8900, "正文不一致"))),
        (row([None]*8 + [LONG], e), None)]
    folder = build(tmp_path, data)
    counts = scan(folder, export_rows=True)
    assert (counts["matched_rows"], counts["matches"], counts["eight"], counts["priority"]) == (2, 3, 1, 1)
    assert counts["no_stamp"] == counts["mixed"] == counts["unaligned"] == 1
    out = folder/"cases"
    h1, h2, h3 = rows(out/"matches.jsonl")
    assert [h["timestamp_line"] for h in (h1,h2,h3)] == [4,4,3]
    assert [h["subset_line"] for h in (h1,h2,h3)] == [1,1,2]
    assert rows(out/"matched_train.jsonl") == [repeated, data[1][0]]
    assert rows(out/"matched_timestamps.jsonl") == [data[0][1], data[1][1]]
    assert h1["units"][0]["coverage_pct"] == 80 and h2["speaker_change"]
    assert h2["direct"] == DIRECT+t and h2["direct_end_ms"] == 14500
    assert rows(out/"eight_wait.jsonl") == [h2] and rows(out/"priority.jsonl") == [h1]
    assert h3["wait_turns"] == 1 and h3["wait_ms"] == 8000
    assert counts["labels_only_eight"] == 2
    assert [x["audio"] for x in rows(out/"labels_only.jsonl")] == [c, d, e]


def test_nine_second_example_short_units_silence_and_overlaps(tmp_path):
    parts = ["我们今天", "主要", "讨论一下", "人工智能", "技术", "在未来", "的发展", "方", "向。"]
    assert "".join(parts) == LONG
    paths = [f"/missing/{name}.wav" for name in ("short", "late", "overlap", "gap", "tail")]
    a, b, c, d, e = paths
    folder = build(tmp_path, [
        (row([None]*8+[LONG], a), stamp(a, *((i*1000, (i+1)*1000, t) for i, t in enumerate(parts)))),
        (row([None]*8+[LONG], b), stamp(b, (0, 7100, LONG))),
        (row([None]*8+[LONG], c), stamp(c, (0, 4000, LONG[:8]), (2000, 5500, LONG[8:]))),
        (row([None]*8+[LONG], d), stamp(d, (8000, 8900, LONG))),
        (row([LONG]+[None]*8, e), stamp(e, (0, 900, LONG)))])
    counts = scan(folder, export_rows=True)
    out = folder/"cases"
    assert counts["eight"] == counts["matches"] == 2
    assert counts["labels_only_eight"] == 2
    x, y = rows(out/"eight_wait.jsonl")
    assert x["evidence"] == "multiple_units" and x["direct"] == DIRECT+LONG
    assert x["coverage_pct"] == 100 and [u["text"] for u in x["units"]] == parts[:-1]
    assert y["evidence"] == "already_ended" and y["coverage_pct"] == 88.75
    assert [x["audio"] for x in rows(out/"labels_only.jsonl")] == [c, d]
    assert len(rows(out/"matched_train.jsonl")) == 2


def test_input_mismatch_aborts_without_publishing(tmp_path):
    a = "/one.wav"
    folder = build(tmp_path, [(row([None]*8 + [LONG], a), stamp(a, (0, 8500, LONG)))])
    path = tmp_path/"ts.jsonl"
    saved = path.read_bytes()
    path.write_bytes(saved.replace(b"/one", b"/two"))
    with pytest.raises(ValueError, match="路径"):
        scan(folder)
    assert not (folder/"cases").exists()
    path.write_bytes(saved)
    manifest = folder/"wait_windows.jsonl"
    manifest.write_bytes(b"")
    with pytest.raises(ValueError, match="清单"):
        scan(folder)
    assert not (folder/"cases").exists()


def test_stable_outputs_across_workers(tmp_path, monkeypatch):
    monkeypatch.setattr(find, "BATCH", 2)
    names = [f"/session/{i}.wav" for i in range(20)]
    folder = build(tmp_path, [(row([None]*8+[LONG], name), stamp(name, (0, 8500, LONG))) for name in names])
    assert scan(folder, workers=1) == scan(folder, "multi", workers=2)
    for file in (folder/"cases").iterdir():
        assert file.read_bytes() == (folder/"multi"/file.name).read_bytes()
    assert not (folder/"cases"/"matched_train.jsonl").exists()
    with pytest.raises(ValueError, match="已存在"):
        scan(folder)


def test_silence_only_and_no_match(tmp_path):
    folder = build(tmp_path, [(row([None]*10, "/silence.wav", silent=True), None)])
    assert scan(folder)["matches"] == 0
    assert (folder/"cases"/"matches.jsonl").read_bytes() == b""


def test_preview_uses_only_exported_examples_and_deduplicates(tmp_path):
    a, b, c = "/one.wav", "/overlap.wav", "/silence.wav"
    folder = build(tmp_path, [
        (row([None]*8+[LONG], a), stamp(a, (0, 8500, LONG))),
        (row(["上一句"]+[None]*8+["短回复"], b),
         stamp(b, (1000, 9400, "上一句"), (8400, 9500, "短回复"))),
        (row([None]*15, c, silent=True), None)])
    isolated = tmp_path/"preview"
    isolated.mkdir()
    source = isolated/"examples.jsonl"
    source.write_bytes((folder/"examples.jsonl").read_bytes())
    p = subprocess.run([sys.executable, "-X", "utf8", "-I", "-S", find.__file__, str(isolated),
                        "--preview"], check=True, capture_output=True, encoding="utf-8")
    assert "匹配 1 段" in p.stdout and "第 1～8 轮 WAIT" in p.stdout
    assert p.stdout.count(DIRECT+LONG) == 1 and "短回复" not in p.stdout
    assert list(isolated.iterdir()) == [source]
