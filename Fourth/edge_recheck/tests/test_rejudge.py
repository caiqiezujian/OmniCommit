"""Real examples are reduced to synthetic text pairs. No ASR, CUDA or WAVs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import orjson
import pytest

FOURTH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FOURTH))
from data_studio.sources import sha
from data_studio.tests.sample import dump, sample_row
from edge_recheck import rejudge
from edge_recheck.rejudge_match import compare, tokens
from edge_recheck.rejudge_policy import classify


def head(ref, text, lang="zh", **fields):
    window = {"side": "head", "start_ms": 0, "end_ms": 3200, "lang": lang, "ref": ref, "text": text}
    window.update(fields)
    return {
        "reason": "head_number",
        "action": "review",
        "head": window,
        "itn": {"head": {"kind": "number", "matched": False}},
    }


def ending(*, end=4200, first="我就这", second="我就这", **changes):
    parts = ["我们今天讨论", "我就这么做"]
    short = {
        "side": "tail",
        "ref": parts[-1],
        "text": first,
        "lang": "zh",
        "language": "Chinese",
        "start_ms": 4200,
        "end_ms": 7330,
    }
    win = {
        "blocks": parts,
        "block_count": 2,
        "first_block": 1,
        "has_previous": True,
        "lang": "zh",
        "language": "Chinese",
        "first_start_ms": 100,
        "previous_end_ms": end,
        "last_start_ms": 4300,
        "duration_ms": 7500,
        "text": parts[0] + second,
        "start_ms": 0,
        "end_ms": 7500,
        "overlap": False,
        "partial_ref": False,
        "mixed_last": False,
    }
    win.update(changes)
    return {
        "reason": "disagree",
        "action": "review",
        "tail": short,
        "second": win,
        "itn": {"tail": {"kind": "suspect", "matched": False}},
    }


@pytest.mark.parametrize(
    "lang,ref,hyp",
    [
        ("zh", "SL64W的型号", "S L 六四 W 的型号"),
        ("en", "BMW 320 is in stock", "B M W 320 is in stock"),
        ("zh", "屏幕1920×1080", "屏幕一九二零乘以幺零八零"),
        ("zh", "每秒70-80帧", "每秒七八十帧"),
        ("en", "January 20th, 2009", "January twentieth, two thousand nine"),
        ("en", "100 meters away", "a hundred meters away"),
        ("en", "It is 10:15 AM", "it is ten fifteen a.m."),
        ("ko", "한 3천만 페소", "한 삼천만 페소"),
        ("ko", "1/2씩 잘라", "2분의 1씩 잘라"),
        ("ko", "1시간 전에", "한 시간 전에"),
        ("ja", "二百円です", "200円です"),
        ("de", "fünfunddreißig Komma zwei", "35,2"),
        ("ar", "ثلاثة وعشرون في المئة", "٢٣%"),
    ],
)
def test_keep(lang, ref, hyp):
    result = classify(head(ref, hyp, lang))
    assert result["action"] == "keep", result
    assert result["head"]["ref"] == ref and result["head"]["text"] == hyp


@pytest.mark.parametrize(
    "lang,ref,hyp",
    [
        ("zh", "正八边形周长为8√2−√2", "正八边形周长为八根号二减根号"),
        ("zh", "今天商品是58", "今天商品是五八九"),
        ("zh", "2019年、2020年", "一九年、二零二零年"),
        ("zh", "2023年就准备好了", "年就准备好了"),
        ("zh", "10公斤货物", "10公里货物"),
        ("zh", "体重约±5公斤", "体重约5公斤"),
        ("zh", "5²是正确结果", "52是正确结果"),
        ("zh", "我说他是不是刚才的3号", "我说他不是刚才的3号"),
        ("zh", "GLA 200最新款", "200最新款"),
        ("ru", "цена 30₽", "цена 30"),
        ("en", "BMW 320 is in stock", "320 is in stock"),
        ("en", "it was 20°C", "it was 20C"),
        ("zh", "不应该接收这10个包裹", "应该接收这10个包裹"),
        ("zh", "发货数量有3万5", "发货数量有三万五千"),
        ("zh", "我在说的就是其中5个", "我在说的就是其中6个"),
        ("en", "It's 10:18", "Social graces."),
        ("en", "G3 is the model", "J3 is the model"),
        ("en", "This costs $400,000", "this costs four hundred"),
        ("en", "The code is 669", "the code is sixty-six nine"),
        ("en", "The route is 10 km", "the route is 10 kg"),
        ("en", "The price is -30", "the price is 30"),
        ("en", "25 percent", "25"),
        ("en", "10:15 am", "10:15 pm"),
        ("ko", "90에서 126회 정도입니다", "50에서 126회 정도입니다"),
        ("ko", "7월을 보내다 보니 어느덧 7월이 되었습니다.", "보내다 보니 어느덧 7월이 되었습니다."),
        ("ko", "2019년에만 출시", "9년에만 출시"),
    ],
)
def test_conflicts_do_not_pass(lang, ref, hyp):
    result = classify(head(ref, hyp, lang))
    assert result["action"] == "review", result


def test_interior_and_lexical_numbers():
    assert tokens("正八边形", "zh")[:2] == ["正", "8"]
    assert tokens("这一进程", "zh") == list("这一进程")
    item = head("95%的人都是像你我一样的普通人", "百分之九十五的人都像你我一样的普通人")
    result = classify(item)
    assert result["action"] == "keep" and result["reason"] == "interior"
    assert classify(head("我们这次都不会有意见", "我们这次都会有意见"))["action"] == "review"
    assert classify(head("我明天会去见你", "明天会去见你"))["action"] == "review"
    assert classify(head("Doing 33 hour plus", "Thirty-three hour plus.", "en"))["action"] == "drop"
    assert classify(head("明天明天我们会再见", "明天我们会再见"))["action"] == "review"


def test_partial_window_respects_direction():
    a = head("这个3号站台很远", "这个三号站台", partial_ref=True)
    assert classify(a)["reason"] == "covered_edge"
    a["head"]["text"] = "三号站台很远"
    assert classify(a)["action"] == "review"
    a["head"]["text"] = "这个四号站台"
    assert classify(a)["action"] == "review"
    assert (
        compare({"lang": "en", "ref": "the next address", "text": "next address", "partial_ref": True})[
            "state"
        ]
        == "partial"
    )


def test_head_can_hide_a_tail_decision():
    row = ending()
    h = head("服务时间1小时", "服务时间一小时")
    row.update(head=h["head"], reason="head_number")
    row["itn"].update(h["itn"])
    assert classify(row)["action"] == "trim_tail"
    row["head"]["text"] = "服务时间二小时"
    assert classify(row)["action"] == "review"
    row["head"]["text"] = "服务时间一小时"
    row["second"]["text"] = "我们今天讨论我就这样"
    assert classify(row)["action"] == "review"


def test_confirmed_missing_and_cross_block():
    assert classify(ending())["trim"] == {
        "keep_blocks": 1,
        "remove_block": 2,
        "remove_text": "我就这么做",
        "keep_audio_ms": [0, 4200],
    }
    assert classify(ending(end=3100))["action"] == "trim_tail"
    assert classify(ending(end=3099))["action"] == "drop"
    row = ending(blocks=["我们今天讨论", "我就这么", "做"], block_count=3)
    assert classify(row)["reason"] == "multiple_blocks"
    assert classify(ending(second="我就这么做"))["reason"] == "disagree"
    assert classify(ending(first="我就这么做"))["reason"] == "disagree"
    assert classify(ending(second="我就这么"))["action"] == "review"
    assert classify(ending(start_ms=4200, end_ms=7330))["reason"] == "same_window"
    assert classify(ending(first="我就这样", second="我就这样"))["action"] == "review"


@pytest.mark.parametrize(
    "fields",
    [
        {"mixed_last": True},
        {"partial_ref": True},
        {"overlap": True},
        {"has_previous": False},
        {"language": "French"},
        {"error": "asr_error"},
        {"last_start_ms": 3500},
        {"first_block": 3},
        {"duration_ms": 3600},
        {"blocks": []},
        {"start_ms": -1},
        {"end_ms": 30},
        {"block_count": None},
    ],
)
def test_unsafe_cut(fields):
    record = classify(ending(**fields))
    assert record["action"] == "review" and "trim" not in record


def test_bad_source_cannot_be_released():
    assert classify(dict(ending(), reason="invalid_prefix"))["action"] == "review"
    assert classify(dict(ending(), second={"error": "read_error"}))["reason"] == "failed"
    assert classify(dict(ending(), second=None))["action"] == "review"
    row = ending(first="我就这么做", second="我就这么做")
    assert classify(row)["action"] == "keep"
    assert classify(dict(row, second=dict(row["second"], overlap=True)))["action"] == "review"
    with pytest.raises(ValueError):
        classify(dict(row, action="drop"))


def create(root, repeats=1):
    triage = root / "triage"
    audit = root / "timestamp_audit"
    report = audit / "edge_recheck/report"
    report.mkdir(parents=True)
    triage.mkdir()
    cases = [
        head("1/2씩 잘라", "2분의 1씩 잘라", "ko"),
        head("Doing 33 hour plus", "Thirty-three hour plus.", "en"),
        head("2019年开会", "一九年开会"),
        ending(),
        ending(),
        ending(first="我就这么做", second="我就这么做"),
    ]
    n = 0
    with (report / "review.jsonl").open("wb") as a, (triage / "review.jsonl").open("wb") as b:
        for _ in range(repeats):
            for i, job in enumerate(cases):
                n += 1
                raw = sample_row(
                    "not-present.wav",
                    [("我们今天讨论", 100, 4200, "zh", "spk1"), ("我就这么做", 4300, 7400, "zh", "spk1")],
                )
                if i == 4:
                    raw["timestamps"][-1]["start_ms"] = 4100
                if i < 3:
                    h = job["head"]
                    raw = sample_row("not-present.wav", [(h["ref"], 0, 3200, h["lang"], "spk1")])
                meta = {"action": "review", "reason": job["reason"], "explanation": "待复核"}
                a.write(
                    dump(
                        dict(
                            job,
                            line=n,
                            audio=raw["audios"][0],
                            source_sha256=sha(dump(raw)),
                            explanation="待复核",
                        )
                    )
                )
                b.write(dump(dict(raw, edge_triage=dict(meta, source_line=n, bucket="review"))))
    (triage / "summary.json").write_bytes(
        dump(
            {
                "input": "absent.jsonl",
                "total": n,
                "trimmed": 0,
                "counts": {"usable": 0, "filtered": 0, "review": n},
            }
        )
    )
    (report / "summary.json").write_bytes(
        dump(
            {
                "source": ["absent.jsonl", 1, 2],
                "total": n,
                "untouched": 0,
                "candidates": n,
                "counts": {"keep": 0, "trim_tail": 0, "drop": 0, "review": n},
            }
        )
    )
    return audit


def test_real_cli_multi_and_trim_copy(tmp_path):
    root = create(tmp_path, 20)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    argv = ["--audit-dir", str(root), "--export-timestamps", "--expect-rows", "120"]
    s = rejudge.main([*argv, "--workers", "1"])
    assert s["counts"] == {"keep": 40, "drop": 20, "trim_tail": 20, "review": 40}, s
    assert s["by_reason"]["invalid_prefix"]["review"] == 20
    assert s["itn_resolved"] == 20
    assert all(p.read_bytes() == v for p, v in before.items())
    out = root / "review_rejudge"
    trim = orjson.loads((out / "timestamps/trim_tail.jsonl").read_bytes().splitlines()[0])
    assert trim["edge_triage"]["keep_audio_ms"] == [0, 4200]
    assert len(trim["timestamps"]) == len(trim["output"]["segments"]) == 1
    assert trim["messages"][-1]["content"] == "<zh><spk1>我们今天讨论"
    assert trim["audios"] == ["not-present.wav"]
    assert not any(b"_review_raw" in p.read_bytes() for p in out.glob("*.jsonl"))
    second = tmp_path / "parallel"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(FOURTH / "edge_recheck/rejudge.py"),
            *argv,
            "--workers",
            "2",
            "--output-dir",
            str(second),
        ],
        check=True,
        capture_output=True,
        cwd=tmp_path,
    )
    assert b"report.md" in result.stdout
    for p in out.rglob("*.jsonl"):
        assert p.read_bytes() == (second / p.relative_to(out)).read_bytes()
    with pytest.raises(SystemExit):
        rejudge.main(argv)


def test_wrong_batch_and_no_publication(tmp_path):
    root = create(tmp_path)
    with pytest.raises(SystemExit):
        rejudge.main(["--audit-dir", str(root), "--expect-rows", "105398"])
    assert not (root / "review_rejudge").exists()
