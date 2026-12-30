"""Saved edge pairs, no WAVs, models, GPU, or training manifests."""

import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import orjson
import pytest

FOURTH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FOURTH))

from edge_recheck.number_audit import main
from edge_recheck.number_compare import analyze
from edge_recheck.number_report import Audit


def tail(blocks, text, lang="zh", reason="numeric"):
    return {
        "line": 1,
        "reason": reason,
        "tail": {"lang": lang, "ref": blocks[-1], "text": "首轮短窗"},
        "second": {"lang": lang, "blocks": blocks, "text": text, "start_ms": 2200, "end_ms": 5240},
    }


@pytest.mark.parametrize(
    "blocks,text,expected",
    [
        (["三百", "五十元"], "350元", "join_exact"),
        (["三百", "五十元"], "350元啊", "join_numbers"),
        (["一", "下"], "一下", "join_exact"),
        (["收了35元"], "收了35", "sign_unit"),
        (["-3"], "3", "sign_unit"),
        (["12.5%"], "12.5", "sign_unit"),
        (["打9折"], "打折", "ref_only"),
        (["打折"], "打9折", "asr_only"),
        (["3个和7个"], "3个", "count"),
        (["3个和7个"], "7个和3个", "value"),
        (["有3个"], "有三个", "equal"),
        (["明天再来"], "明天", "none"),
        (["有3个"], "   ", "unavailable"),
    ],
)
def test_issues(blocks, text, expected):
    record = analyze(tail(blocks, text))
    assert record["issue"] == expected
    assert record["pairs"]["second"]["ref"] == "".join(blocks)
    assert record["pairs"]["tail"]["ref"] == blocks[-1]


def test_head_override_and_opposite_language():
    row = tail(["三百", "五十元"], "350元", reason="head_number")
    row["head"] = {"lang": "ko", "ref": "3개", "text": "세 개", "language": "Korean", "partial_ref": True}
    record = analyze(row)
    assert (record["stage"], record["lang"], record["issue"]) == ("head", "ko", "ref_only")
    assert record["forms"] == ["unit", "spoken_written"]
    assert record["numbers"] == {"by_block": ["3"], "joined": ["3"], "asr": []}
    assert "partial_ref" in record["flags"]
    assert record["pairs"]["second"]["ref"] == "三百五十元"


def test_failed_rerun_does_not_reuse_wrong_window():
    row = tail(["五"], "7", reason="read_error")
    row["second"] = {"error": "read_error", "detail": "/secret/private.wav"}
    record = analyze(row)
    assert record["stage"] == "second" and record["issue"] == "unavailable"
    assert record["lang"] == "zh" and "numbers" not in record
    assert b"private.wav" not in orjson.dumps(record)


def test_existing_numbers_not_called_errors_and_join_can_hurt():
    row = tail(["收到三百", "五十元"], "收到300、50元", reason="weak_anchor")
    result = analyze(row)
    assert "join_breaks_match" in result["flags"]
    assert result["issue"] == "equal" and not result["forms"]
    row["second"]["text"] = "收到400元"
    assert "other_reason_diff" in analyze(row)["flags"]


@pytest.mark.parametrize(
    "lang,ref,text",
    [
        ("en", "the item weighs 10 kg", "the item weighs 10 km"),
        ("zh", "这批货10公斤", "这批货10公里"),
        ("ko", "지금 세 개", "지금 두 개"),
    ],
)
def test_supplementary_clues(lang, ref, text):
    record = analyze(tail([ref], text, lang, reason="replacement"))
    assert "unit" in record["forms"] and "surface_only" in record["flags"]
    assert "number_diff" not in record["flags"]


def test_original_reason_and_count_by_language():
    group = Audit({"mode": "website", "scope": "test", "total": 3}, 3)
    for n, row in enumerate(
        [
            tail(["他买了", " 3瓶"], "他买了 5瓶"),
            tail(["he has", " 3"], "he has 4", "en", "language"),
            tail(["he has", " 3"], "they have 3", "en", "weak_anchor"),
        ],
        1,
    ):
        group.add(analyze(dict(row, line=n)))
    s, examples = group.results()
    assert s["flags"]["original_numeric"] == 1
    assert s["flags"]["number_diff"] == 2 and s["flags"]["other_reason_diff"] == 1
    assert s["by_language"]["en"]["issues"] == {"equal": 1, "value": 1}
    assert s["by_language"]["zh"]["forms"] == {"unit": 1}
    assert len(examples) == 3 and sum(s["issues"].values()) == 3


def create_reports(folder, n):
    audit = folder / "timestamp_audit"
    report = audit / "edge_recheck/report"
    report.mkdir(parents=True)
    triage = folder / "triage"
    triage.mkdir()
    cases = [
        tail(["三百", "五十元"], "350元"),
        tail(["明天", "下午3:30"], "明天下午三点半"),
        tail(["there are", " 30"], "there are 13", "en"),
        {"reason": "head_number", "head": {"lang": "ko", "ref": "3개", "text": "세 개"}},
    ]
    with (report / "review.jsonl").open("wb") as src, (triage / "review.jsonl").open("wb") as dst:
        for i in range(1, n + 1):
            base = cases[i % len(cases)]
            meta = {"reason": base["reason"], "action": "review", "explanation": "候选"}
            row = dict(base, **meta, line=i, audio="private.wav", source_sha256="a" * 64)
            src.write(orjson.dumps(row) + b"\n")
            dst.write(
                orjson.dumps(
                    {"audios": [row["audio"]], "edge_triage": dict(meta, source_line=i, bucket="review")}
                )
                + b"\n"
            )
    (report / "summary.json").write_bytes(
        orjson.dumps(
            {
                "total": n,
                "source": ["private.jsonl", 1, 2],
                "candidates": n,
                "untouched": 0,
                "counts": {"keep": 0, "drop": 0, "review": n, "trim_tail": 0},
            }
        )
    )
    (triage / "summary.json").write_bytes(
        orjson.dumps(
            {
                "total": n,
                "input": "private.jsonl",
                "trimmed": 0,
                "counts": {"usable": 0, "filtered": 0, "review": n},
            }
        )
    )
    return audit


def test_entrypoint_parallel_deterministic_and_sharing(tmp_path):
    root = create_reports(tmp_path, 1024)
    out = root / "review_numbers"
    other = tmp_path / "serial"
    args = ["--audit-dir", str(root), "--examples", "2"]
    main([*args, "--workers", "1", "--output-dir", str(other)])
    result = subprocess.run(
        [sys.executable, "-B", str(FOURTH / "edge_recheck/number_audit.py"), *args, "--workers", "2"],
        cwd=tmp_path,
        capture_output=True,
        check=True,
    )
    assert b"share.zip" in result.stdout
    with ZipFile(out / "share.zip") as bundle:
        assert set(bundle.namelist()) == {"summary.json", "report.md", "examples.jsonl", "examples.md"}
        for name in bundle.namelist():
            assert bundle.read(name) == (other / name).read_bytes()
            assert b"private." not in bundle.read(name)
    summary = orjson.loads((out / "summary.json").read_bytes())
    assert summary["mode"] == "triage" and summary["total"] == 1024
    assert summary["issues"]["join_exact"] == 256
    examples = [orjson.loads(raw) for raw in (out / "examples.jsonl").read_bytes().splitlines()]
    assert len({e["line"] for e in examples}) == len(examples) == summary["sample_rows"]
    for lang, group in summary["by_language"].items():
        for attr in ("issue", "form"):
            for kind, count in group[attr + "s"].items():
                nums = [e for e in examples if e["lang"] == lang and f"{attr}/{kind}" in e["selected_for"]]
                assert len(nums) == min(2, count)
    assert "三百 | 五十元" in (out / "examples.md").read_text(encoding="utf8")
    with pytest.raises(SystemExit):
        main(args)


def test_empty_and_malformed_no_publication(tmp_path):
    root = create_reports(tmp_path, 0)
    main(["--audit-dir", str(root), "--workers", "1"])
    assert (root / "review_numbers/examples.jsonl").read_bytes() == b""
    bad = root / "edge_recheck/report/review.jsonl"
    bad.write_bytes(b"{}\n")
    out = tmp_path / "bad"
    with pytest.raises(SystemExit):
        main(["--audit-dir", str(root), "--workers", "1", "--output-dir", str(out)])
    assert not out.exists()
