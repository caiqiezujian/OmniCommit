"""Exercise manifest-only B/C partitioning with no audio files or site packages."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "bc_realign" / "partition.py"


def partition(src, out, *, fail=False, work=None):
    assert SCRIPT.is_file()
    extra = ["--aligned-work", str(work)] if work else []
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-X", "utf8", str(SCRIPT), str(src), str(out), "--workers", "2", *extra],
        cwd=src.parent, capture_output=True, encoding="utf-8", timeout=60,
    )
    assert (proc.returncode != 0) == fail, proc.stdout + proc.stderr


def write(path, rows):
    # Deliberately keep spaces and Unicode escapes to catch reserialization.
    lines = [(json.dumps(row) + "\n").encode() for row in rows]
    path.write_bytes(b"".join(lines))
    return lines


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def segment(ms, text="请核对会议时间。"):
    return dict(audio="/clean/term.wav", timestamps=[dict(start_ms=100, end_ms=100 + ms, text=text)])


def meeting(second_ms, english="We are ready."):
    text = "<zh><spk1>大家好。<en><spk2>" + english
    spans = [
        dict(start_ms=0, end_ms=1700, text_plain="大家好。", language="zh", speaker="spk1"),
        dict(start_ms=1800, end_ms=1800 + second_ms, text_plain=english, language="en", speaker="spk2"),
    ]
    return dict(audios=["/clean/shared.wav"], messages=[dict(role="assistant", content=text)],
                output=dict(segments=[dict(source_text=text)]),
                timestamps=[dict(index=1, start_ms=0, end_ms=4000, source_text=text, spans=spans)])


@pytest.fixture
def prepared(tmp_path):
    src = tmp_path / "timestamp_bc_clean"
    src.mkdir()
    # A rows and a blank original line leave gaps in the two source coordinates.
    rows = [segment(0, ""), meeting(2200), meeting(1400, "We are ready for the meeting."),
            segment(900, "The price is 3.14 dollars.")]
    mapping = []
    for row, grade, pos, line in zip(rows, "CBBC", [1, 1, 2, 2], [1, 3, 4, 6]):
        mixed = None
        if grade == "B":
            mixed = f"/mix/{line + 1:09d}_{'a' * 20}.wav"
            row["_bc_audio"] = dict(original_line=line + 1, background_audio=mixed)
        mapping.append(dict(grade=grade, grade_line=pos, line=line, original_line=line + 1,
                            shortened=False, shortened_line=None, background_audio=mixed,
                            clean_audio=row["audios"][0] if mixed else row["audio"]))
    b1, b2 = write(src / "B.jsonl", rows[1:3])
    c1, c2 = write(src / "C.jsonl", [rows[0], rows[3]])
    write(src / "audio_map.jsonl", mapping)
    digest = hashlib.sha256((src / "audio_map.jsonl").read_bytes()).hexdigest()
    write(src / "summary.json", [dict(counts=dict(A=2, B=2, C=2), audio_map_sha256=digest)])
    return src, tmp_path / "out", [c1, b1, b2, c2]


def test_map_order_preserves_raw_rows_and_uses_child_text(prepared):
    src, out, rows = prepared
    before = {p: p.read_bytes() for p in src.iterdir()}
    partition(src, out)
    assert (out / "merged.jsonl").read_bytes() == b"".join(rows)
    assert (out / "need_split.jsonl").read_bytes() == rows[0] + rows[2]
    assert (out / "no_split.jsonl").read_bytes() == rows[1] + rows[3]
    index = read(out / "index.jsonl")
    assert [(r["merged_line"], r["grade"], r["grade_line"], r["bucket"], r["bucket_line"]) for r in index] == [
        (1, "C", 1, "need_split", 1), (2, "B", 1, "no_split", 1),
        (3, "B", 2, "need_split", 2), (4, "C", 2, "no_split", 2),
    ]
    assert [r["review_only"] for r in index] == [True, False, False, False]
    assert [[(t["unit"], t["reasons"]) for t in r["targets"]] for r in index] == [
        [], [], [(2, ["long_text"])], []]
    summary = json.loads((out / "summary.json").read_bytes())
    assert [summary[k] for k in ("rows", "need_split", "no_split", "review_only")] == [4, 2, 2, 1]
    assert before == {p: p.read_bytes() for p in src.iterdir()}


def test_without_map_uses_b_then_c_and_preserves_unusable_records(tmp_path):
    src, out = tmp_path / "bc", tmp_path / "out"
    src.mkdir()
    b = write(src / "B.jsonl", [segment(ms) for ms in (2000, 2001, 3000, 3001)] + [segment(900, "到了吗？到了。")])
    mismatch = meeting(2200)
    mismatch["messages"][0]["content"] += "Extra."
    c = write(src / "C.jsonl", [mismatch, dict(_abc_line=8, _abc_error="invalid_json", _abc_raw="{")])
    partition(src, out)
    assert (out / "merged.jsonl").read_bytes() == b"".join(b + c)
    assert (out / "no_split.jsonl").read_bytes() == b"".join(b[:4])
    assert (out / "need_split.jsonl").read_bytes() == b"".join(b[4:] + c)
    index = read(out / "index.jsonl")
    assert [r["review_only"] for r in index] == [False] * 5 + [True, True]
    assert [[t["reasons"] for t in r["targets"]] for r in index] == [
        [], [], [], [], [["multi_sentence"]], [], []]


def test_broken_time_coordinates_do_not_decide_text_quality(tmp_path):
    src, out = tmp_path / "bc", tmp_path / "new"
    src.mkdir()
    b = write(src / "B.jsonl", [segment(5360, "那我们要吃喽。"), segment(0, "那我们要吃喽。")])
    c = write(src / "C.jsonl", [segment(0, "我们需要进一步讨论"), meeting(5000)])
    partition(src, out)
    assert (out / "no_split.jsonl").read_bytes() == b"".join(b + c[1:])
    assert (out / "need_split.jsonl").read_bytes() == c[0]
    rows = read(out / "index.jsonl")
    assert [bool(r["timing_issue"]) for r in rows] == [False, True, True, True]
    assert not any(r["review_only"] for r in rows)
    target, = rows[2]["targets"]
    assert target["start_ms"] is target["end_ms"] is target["duration_ms"] is None
    assert target["length"] == 9 and target["reasons"] == ["long_text"]
    assert json.loads((out / "summary.json").read_bytes())["timing_issue_rows"] == 3


def test_abc_index_skips_a_rows(tmp_path):
    src, out = tmp_path / "abc", tmp_path / "out"
    src.mkdir()
    b, = write(src / "B.jsonl", [segment(2500)])
    c, = write(src / "C.jsonl", [segment(0)])
    write(src / "A.jsonl", [segment(500)])
    (src / "index.tsv").write_text("line\tgrade\tgrade_line\treasons\n1\tC\t1\tbad_timing\n"
                                  "2\tA\t1\t\n3\tB\t1\tshort_ratio\n", encoding="utf-8")
    partition(src, out)
    assert (out / "merged.jsonl").read_bytes() == c + b


def test_group_exports_are_bounded_and_do_not_join_mixed_attributions(tmp_path):
    src, out = tmp_path / "bc", tmp_path / "out"
    src.mkdir()
    fragments = ["我们", "今天", "主要", "讨论", "一下"]
    row = dict(audio="/meeting.wav", timestamps=[
        dict(text=t, language="zh", speaker="spk1", start_ms=i*900, end_ms=(i+1)*900)
        for i, t in enumerate(fragments)])
    write(src / "B.jsonl", [row] * 8)
    write(src / "C.jsonl", [segment(800, "<zh><spk1>你好<en><spk2>Hello")])
    partition(src, out)
    report = json.loads((out / "summary.json").read_bytes())
    assert report["row_reasons"] == {"fragment_run": 8}
    assert report["unit_reasons"] == {"fragment_run": 40}
    assert report["candidate_rows"] == report["target_groups"] == 8
    assert report["review_only"] == 1
    examples = read(out / "examples.jsonl")
    assert len(examples) == 5
    assert examples[0]["fragments"] == fragments
    assert examples[0]["group"]["first_unit"] == 1 and examples[0]["group"]["last_unit"] == 5
    assert read(out / "review.jsonl")[0]["targets"] == []


@pytest.mark.parametrize("damage", ["digest", "counts", "order", "marker", "extra", "missing"])
def test_rejects_inconsistent_prepared_inputs_without_publishing(prepared, damage):
    src, out, _ = prepared
    path = src / "B.jsonl"
    rows = read(path)
    summary, = read(src / "summary.json")
    if damage == "digest":
        summary["audio_map_sha256"] = "0" * 64
    elif damage == "counts":
        summary["counts"]["B"] += 1
    elif damage == "order":
        mapping = read(src / "audio_map.jsonl")
        mapping[2]["grade_line"] = 1
        write(src / "audio_map.jsonl", mapping)
        summary["audio_map_sha256"] = hashlib.sha256((src / "audio_map.jsonl").read_bytes()).hexdigest()
    elif damage == "marker":
        write(path, reversed(rows))  # Same clean path, different _bc_audio.
    elif damage == "extra":
        write(path, rows + rows[:1])
    else:
        write(path, rows[:1])
    write(src / "summary.json", [summary])
    partition(src, out, fail=True)
    assert not out.exists()


def test_never_overwrites_an_existing_output(prepared):
    src, out, _ = prepared
    out.mkdir()
    (out / "merged.jsonl").write_bytes(b"existing\n")
    partition(src, out, fail=True)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {"merged.jsonl": b"existing\n"}


@pytest.mark.parametrize("fault", [None, "partial", "stale", "missing", "extra", "wrong_map"])
def test_align_audit_never_selects_by_duration_and_requires_complete_matching_results(prepared, fault):
    src, out, raw = prepared
    work = src.parent / "work"
    folder = work / "align"
    folder.mkdir(parents=True)
    summary, = read(src / "summary.json")
    parts = []
    for grade, group in (("B", [1, 2]), ("C", [0, 3])):
        start = 0
        for number, i in enumerate(group, 1):
            name = f"{grade}-{number:04d}"
            parts.append(dict(name=name, grade=grade, start=start, end=start + len(raw[i])))
            start += len(raw[i])
            result = dict(source_sha256=hashlib.sha256(raw[i]).hexdigest(),
                          issues=["text_mismatch"] if grade == "C" else [], duration_ms=5000)
            if grade == "B":
                result["words"] = [
                    [dict(text="大家好。", start_ms=0, end_ms=900)],
                    [dict(text="We ", start_ms=1200, end_ms=1600),
                     dict(text="are ready." if i == 1 else "are ready for the meeting.",
                          start_ms=3800 if i == 1 else 1600,
                          end_ms=4550 if i == 1 else 2600)],
                ]
            if fault == "stale" and i == 2:
                result["source_sha256"] = "0" * 64
            rows = [result]
            if i == 3 and fault in ("missing", "extra"):
                rows = [] if fault == "missing" else rows * 2
            write(folder / f"{name}.jsonl", rows)
    if fault == "wrong_map":
        summary["audio_map_sha256"] = "0" * 64
    write(work / "plan.json", [dict(summary, version=1, partial=fault == "partial", parts=parts)])
    partition(src, out, work=work, fail=fault is not None)
    if fault:
        assert not out.exists()
        return
    assert (out / "merged.jsonl").read_bytes() == b"".join(raw)
    assert (out / "no_split.jsonl").read_bytes() == raw[1]
    assert (out / "need_split.jsonl").read_bytes() == raw[0] + raw[2] + raw[3]
    _, first, second, _ = read(out / "index.jsonl")
    assert first["targets"] == []  # Long internal gap, short text
    assert second["targets"] == [dict(unit=2, origin="span", language="en", speaker="spk2",
                                      start_ms=1200, end_ms=2600, duration_ms=1400, group=1,
                                      text="We are ready for the meeting.", reasons=["long_text"],
                                      length=6, metric="words")]
    assert [r["merged_line"] for r in read(out / "review.jsonl")] == [1, 4]
    report = json.loads((out / "summary.json").read_bytes())
    assert report["timing_source"] == "aligned_words"
    assert report["by_grade"]["C"]["review_only"] == 2
    assert report["by_grade"]["B"]["target_groups"] == 1
    assert report["unit_reasons"] == {"long_text": 1}
