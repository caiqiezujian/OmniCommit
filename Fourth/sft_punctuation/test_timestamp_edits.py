"""Verify that stored punctuation decisions survive the real one-second recast."""

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import artifacts
import switch_rules as rules
from test_audit_reuse import EN, KO, ZH, recording
from test_pipeline import inputs, pipeline, sample
from timestamp_edits import apply_edits


def decisions(row, *marks):
    item = rules.candidate(artifacts.encoded(row), Counter())
    for point, mark in zip(item["boundaries"], marks, strict=True):
        point.update(decision="INCOMPLETE", replacement=mark)
    return item["boundaries"]


@pytest.mark.parametrize("marks", [("，", ""), ("", ",")])
def test_nested_edits_match_original_projection(tmp_path, marks):
    args = pipeline.parse_args(["build", *inputs(tmp_path)])
    row = sample("第一句。接着我们说的。” ")
    row["edge_triage"] = {
        "bucket": "usable",
        "action": "trim_tail",
        "keep_blocks": 2,
        "keep_audio_ms": [0, 2950],
    }
    answer = row["messages"][0]
    answer["content_original"] = answer["content"]
    answer["content"] = "[0ms]" + answer["content"].replace("<ko>", "[1100ms]<ko>")
    stamp = row["timestamps"][0]
    segment = json.loads(row["output"])["segments"][0]
    stamp["source_text"] = stamp["text"] = segment["source_text"]
    stamp["text_plain"] = "".join(s["text_plain"] for s in stamp["spans"])
    for child in stamp["spans"]:
        child["text"] = child["source_text"] = (
            f"<{child['language']}><{child['speaker']}>" + child["text_plain"]
        )
        child["alignment_text"] = child["text_plain"]
    points = decisions(row, *marks)
    raw = artifacts.encoded(row)
    old, *_, error = rules.process_main(
        (
            raw,
            {"source_line": 1, "sha256": artifacts.digest(raw), "boundaries": points},
        ),
        tmp_path,
        args,
    )
    assert error is None
    assert not apply_edits(row, points)
    assert isinstance(row["output"], str)
    assert (
        answer["content"]
        == f"[0ms]<zh><spk1>第一句。接着我们说的{marks[0]}” [1100ms]<ko><spk2>이미 확인했습니다{marks[1]}<de><spk3>Wir sind bereit."
    )
    assert (
        stamp["text"]
        == stamp["source_text"]
        == json.loads(row["output"])["segments"][0]["source_text"]
    )
    assert all(s["alignment_text"] == s["text_plain"] for s in stamp["spans"])
    new, *_, error = rules.recast_1s.process_line(
        artifacts.encoded(row), tmp_path, args
    )
    assert error is None
    assert json.loads(new) == json.loads(old)
    assert len(json.loads(new)["audios"]) == 3


def test_segment_offsets_and_different_pronunciation():
    row = recording("layout", "<zh><spk1>第12次", "<zh><spk1>重复。", KO, EN)
    ans = row["messages"][0]
    ans["content"] = ans["content"].replace("第12次", "第12\n次")
    ts = row["timestamps"]
    ts[1].update(text="重复。", text_plain="重复。", spans=[])
    ts[0]["alignment_text"] = "第十二次"
    for i, stamp in enumerate(ts, 1):
        stamp["index"] = i
    ts.reverse()
    points = decisions(row, "", ",")
    assert not apply_edits(row, points)
    assert (
        ans["content"] == "<zh><spk1>第12\n次<zh><spk1>重复<ko><spk2>바로 갑니다," + EN
    )
    assert ts[-2]["text"] == ts[-2]["text_plain"] == "重复"
    assert ts[-2]["spans"] == []
    assert ts[-1]["alignment_text"] == "第十二次"
    assert [s["index"] for s in ts] == [4, 3, 2, 1]


def test_skip_only_deletion_that_would_empty_timestamp():
    row = recording("orphan", ZH[:-1], "<zh><spk1>。", KO, EN)
    points = decisions(row, "", ",")
    assert apply_edits(row, points) == points[:1]
    assert row == recording("orphan", ZH[:-1], "<zh><spk1>。", KO[:-1] + ",", EN)
