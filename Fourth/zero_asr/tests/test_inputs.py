"""Use the same flattened phrase ids and event numbering as the listening desk."""
from collections import Counter
from pathlib import Path
import sys

import orjson
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_studio import audit
from data_studio.sources import timed
from data_studio.tests.sample import dump, sample_row
from zero_asr.inputs import iter_jobs


def files(root, row):
    # The missing audio is intentional. Input preparation must not depend on WAV access.
    data, _ = audit.inspect(root, row, dict(clean_audio="clean.wav"), timed(row), Counter())
    events = [dict(e, audio="mix.wav", line=3) for e in audit.unpack(data) if "zero" in e["keys"]]
    points = root / "zero_switches.jsonl"
    source = root / "timestamped.jsonl"
    points.write_bytes(b"".join(map(dump, events)))
    source.write_bytes(b"unrelated\n\n" + dump(row))
    return points, source


def test_one_recording_multiple_switches_and_merged_spans(tmp_path):
    row = sample_row("mix.wav", [
        ("예.", 0, 400, "ko", "spk0"),
        ("开头", 500, 1200, "zh", "spk1"),
        ("我们今天", 1200, 2900, "cmn", "spk1"),
        ("去北京。", 3100, 4450.25, "zh-CN", "spk1"),
        ("I think", 4450.25, 5170, "eng", "spk2"),
        (" so.", 5170, 5480, "en", "spk2"),
        ("好。", 5480, 5700, "zh", "spk1"),
        ("可以！", 5700, 5900, "zh", "spk3"),
    ])
    parts = row["timestamps"]
    parts[2]["spans"].extend(parts[3]["spans"] + parts[4]["spans"])
    del parts[3:5]
    parts[-1].pop("spans")
    parts.reverse()
    points, source = files(tmp_path, row)
    # The UI only plays ±2 s. ASR must use the full phrases and preserve literal spaces.
    one, two = list(iter_jobs(points, source))
    assert [one["index"], two["index"]] == [2, 3]
    assert one["offset"] == two["offset"] == len(b"unrelated\n\n")
    assert one["line"] == 3 and one["audio"] == "mix.wav" and one["clean_audio"] == "clean.wav"
    assert one["left"] == dict(first=3, last=4, ref="我们今天去北京。", start_ms=1200,
                               end_ms=4450.25, lang="zh", speaker="spk1")
    assert one["right"] == two["left"] == dict(first=5, last=6, ref="I think so.",
                                               start_ms=4450.25, end_ms=5480, lang="en", speaker="spk2")
    assert two["right"]["ref"] == "好。"
    assert "error" not in one and "error" not in two
    assert one["event"]["play_start_ms"] == 2450.25


def test_reference_preview_is_not_the_reference(tmp_path):
    text = "这是一小段。"*22
    row = sample_row("mix.wav", [
        ("别的内容", 0, 1200, "zh", "spk1"),
        (text, 2700, 3500, "zh", "spk1"),
        ("Next", 3500, 3800, "en", "spk2"),
        (" story", 3900, 10000, "en", "spk2"),
    ])
    points, source = files(tmp_path, row)
    (job,) = iter_jobs(points, source)
    assert job["left"]["ref"] == text and len(job["event"]["left_text"]) == 120
    assert job["right"]["ref"] == "Next"


def pair():
    return sample_row("mix.wav", [("今天", 0, 1600, "zh", "spk1"), ("Today", 1600, 2200, "en", "spk2")])


@pytest.mark.parametrize("edit", [
    dict(index=2), dict(index=True), dict(audio="else.wav"), dict(left=2), dict(from_lang="th"),
    dict(gap_ms=0.00001), dict(end_ms=1600.001), dict(right_text="stale"), dict(line=4),
    dict(left_speaker="spk2"), dict(kind="tail"),
])
def test_stale_event_fails(tmp_path, edit):
    points, source = files(tmp_path, pair())
    points.write_bytes(dump(dict(orjson.loads(points.read_bytes()), **edit)))
    with pytest.raises(ValueError, match="第 1 行"):
        list(iter_jobs(points, source))


def test_no_rounding_and_no_missing_or_repeated_events(tmp_path):
    row = pair()
    points, source = files(tmp_path, row)
    raw = points.read_bytes()
    points.write_bytes(raw + raw)
    with pytest.raises(ValueError, match="重复"):
        list(iter_jobs(points, source))
    points.write_bytes(raw)
    row["timestamps"][1]["spans"][0]["start_ms"] += .00001
    source.write_bytes(b"\n\n" + dump(row))
    with pytest.raises(ValueError, match="间隔"):
        list(iter_jobs(points, source))
    (tmp_path / "summary.json").write_bytes(dump(dict(exports={"zero": points.name}, points={"zero": 1})))
    points.write_bytes(b"")
    with pytest.raises(ValueError, match="应有"):
        list(iter_jobs(points, source))


@pytest.mark.parametrize("parts", [
    [("第一段", 0, 16000, "zh", "spk1"), ("Next", 16000, 16500, "en", "spk2")],
    [("交叠", 0, 3200, "zh", "spk0"), ("第二段", 2000, 3000, "zh", "spk1"),
     ("Next", 3000, 3500, "en", "spk2")],
])
def test_unsuitable_job_preserves_event_and_reference(tmp_path, parts):
    (job,) = iter_jobs(*files(tmp_path, sample_row("mix.wav", parts)))
    assert job["error"] and job["left"]["ref"] == parts[-2][0]
