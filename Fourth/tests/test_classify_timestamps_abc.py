"""用不含音频的临时目录和隔离的标准库 Python 检查全量分流 CLI。"""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys


SCRIPT = Path(__file__).resolve().parents[1] / "Data-Scripts" / "classify_timestamps_abc.py"


def check_index(output, source_lines, groups):
    header, *entries = (output / "index.tsv").read_text(encoding="utf-8").splitlines()
    assert header == "line\tgrade\tgrade_line\treasons"
    assert len(entries) == len(source_lines)
    positions = dict.fromkeys("ABC", 0)
    for number, (entry, original) in enumerate(zip(entries, source_lines), 1):
        line, grade, grade_line, reasons = entry.split("\t")
        positions[grade] += 1
        assert (int(line), int(grade_line)) == (number, positions[grade])
        assert bool(reasons) == (grade != "A")
        restored = groups[grade][int(grade_line) - 1]
        if restored != original:
            assert grade == "C" and json.loads(restored)["_abc_line"] == number


def run(source, output, workers, *, fail=False):
    assert SCRIPT.is_file()
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-X", "utf8", str(SCRIPT), str(source), str(output),
         "--workers", str(workers)],
        cwd=source.parent, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True, encoding="utf-8", timeout=60,
    )
    if fail:
        assert result.returncode != 0
        return
    assert result.returncode == 0, result.stdout + result.stderr
    groups = {key: (output / f"{key}.jsonl").read_bytes().splitlines() for key in "ABC"}
    summary = json.loads((output / "summary.json").read_bytes())
    assert summary["workers"] == workers
    assert summary["counts"] == {key: len(lines) for key, lines in groups.items()}
    for field in ("by_source", "by_language", "by_format"):
        for grade, count in summary["counts"].items():
            assert sum(g[grade] for g in summary[field].values()) == count
    assert summary["span_units"] + summary["fallback_units"] == sum(summary["unit_durations"].values())
    source_lines = source.read_bytes().removeprefix(b"\xef\xbb\xbf").splitlines()
    assert summary["rows"] == len(source_lines) == sum(map(len, groups.values()))
    check_index(output, source_lines, groups)
    assert (output / "report.md").read_text(encoding="utf-8").strip()
    return groups


def term():
    return dict(audio="未提供/术语.wav", timestamps=[dict(start_ms=100, end_ms=1500, text="今天下午见。")])


def full(text, end_ms, language="zh"):
    tagged = f"<{language}><spk1>{text}"
    span = dict(start_ms=100, end_ms=end_ms, text_plain=text, speaker="spk1", language=language)
    stamp = dict(start_ms=100, end_ms=end_ms, text_plain=text, spans=[span])
    return dict(audios=["未提供/会议.wav"], messages=[dict(role="assistant", content=tagged)],
                output=json.dumps(dict(segments=[dict(source_text=tagged)])), timestamps=[stamp])


def test_serial_and_parallel_preserve_all_objects_in_source_order(tmp_path):
    text = "明天下午我们准备一起去图书馆查阅相关资料，然后逐项确认下周会议的具体安排。"
    cases = [
        ("A", term()),
        ("B", full(text, 8300)),
        ("C", full(text, 8300, language="en")),  # 既有长段又有语种错误，优先复核。
        ("A", dict(term(), 术语="下午", 句子="今天下午见。")),
        ("C", dict(term(), timestamps=[dict(start_ms=900, end_ms=100, text="时间倒置。")])),
        ("A", full("明天下午开会。", 1500)),
    ]
    lines = []
    expected = {key: [] for key in "ABC"}
    for i in range(4801):  # 跨越多个约 1 MiB 的批次。
        key, sample = cases[i % len(cases)]
        # 不同转义和空格能检出对原行的重新序列化。相同路径、相同记录均不能去重。
        row = dict(sample, metadata={"序号": i, "值": [None, "保留"]})
        raw = json.dumps(row, ensure_ascii=bool(i % 2), separators=(", ", " : ")).encode()
        lines.append(raw)
        expected[key].append(raw)
    lines.append(lines[0])
    expected["A"].append(lines[0])
    source = tmp_path / "全量 时间戳.jsonl"
    original = b"\r\n".join(lines)  # 末行无换行
    source.write_bytes(original)
    for workers in (1, 2):
        assert run(source, tmp_path / f"输出 {workers}", workers) == expected
        assert source.read_bytes() == original


def test_invalid_lines_are_recoverable_json_in_c_with_physical_line_numbers(tmp_path):
    good = json.dumps(term(), ensure_ascii=False).encode()
    bad = [b"{", b"", b"null", b'["array"]', b"\xffbad"]
    source = tmp_path / "input.jsonl"
    original = b"\xef\xbb\xbf" + b"\r\n".join([good, *bad, b"{}", good]) + b"\r\n"
    source.write_bytes(original)
    groups = run(source, tmp_path / "output", 2)
    assert groups["A"] == [good, good]
    assert groups["B"] == []
    assert len(groups["C"]) == len(bad) + 1
    assert groups["C"][-1] == b"{}"  # 合法对象即使缺标注也原样保留。
    for number, raw in enumerate(bad, 2):
        error = json.loads(groups["C"][number - 2].decode("utf-8"))
        assert error["_abc_error"] and error["_abc_line"] == number
        if "_abc_base64" in error:
            assert base64.b64decode(error["_abc_base64"], validate=True) == raw
        else:
            assert error["_abc_raw"] == raw.decode("utf-8", errors="replace")
    assert source.read_bytes() == original


def test_report_reconciles_exclusive_grades_and_overlapping_reasons(tmp_path):
    source = tmp_path / "metrics.jsonl"
    incorrect = full("We will talk about the training data tomorrow. Please be on time.", 8500)
    incorrect["tags"] = ["<|DIRECT|>"]
    samples = [term(), incorrect, full("今天上午我们用了一点时间讨论了下一步的工作安排。", 4100)]
    source.write_text("\n".join(json.dumps(row) for row in samples), encoding="utf-8")
    output = tmp_path / "report"
    run(source, output, 1)
    summary = json.loads((output / "summary.json").read_bytes())
    assert summary["counts"] == {"A": 1, "B": 1, "C": 1}
    assert summary["reasons"]["long_unit"] == 2
    assert summary["reasons"]["script_mismatch"] == 1
    assert summary["by_format"]["带 tags"]["C"] == 1
    assert summary["examples"]["script_mismatch"][0]["line"] == 2


def test_refuse_to_overwrite_existing_output_directory(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_bytes(json.dumps(term()).encode())
    output = tmp_path / "existing"
    output.mkdir()
    (output / "A.jsonl").write_bytes(b"keep me")
    run(source, output, 1, fail=True)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == {"A.jsonl": b"keep me"}
