"""The default builder schedules exact timed spans, without semantic regrouping."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import wave

import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]
from recast_1s import main, recast_record
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.protocol import DIRECT as D, SPK_CHANGE as S, WAIT as W
from fourth_asr.sft_checks import validate_row


def audio(root, ms):
    with wave.open(str(root / "audio.wav"), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(32 * ms))


def record(*segments):
    return dict(audios=["audio.wav"],
                messages=[dict(role="assistant", content="".join(s[2] for s in segments))],
                output=dict(segments=[dict(source_text=s[2]) for s in segments]),
                timestamps=[dict(start_ms=s[0], end_ms=s[1], **(s[3] if len(s) == 4 else {}))
                            for s in segments])


def child(start, end, text, lang="zh", speaker="spk1"):
    return dict(start_ms=start, end_ms=end, text_plain=text, language=lang, speaker=speaker)


def render(root, source, duration, *, tail="keep"):
    audio(root, duration)
    before = json.dumps(source)
    args = SimpleNamespace(tail_policy=tail, number_format="normalized", continuation_gap_ms=None)
    sidecar = {}
    row, stats, _ = recast_record(source, root, args, sidecar=sidecar)
    assert json.dumps(source) == before
    validate_row(row, decode=True)
    replies = [m["content"] for m in row["messages"][2:2+2*len(row["audios"]):2]]
    assert len(sidecar["turn_languages"]) == len(replies)
    return replies, sidecar, stats, row


def test_every_child_end_including_one_child_and_empty_fallback(tmp_path):
    # All five children's own end times count. Parent boundaries and
    # merge_source_units do not change them, even without punctuation.
    source = record(
        (0, 3520, "<zh><spk1>上半场两边都互相无法锁住彼此，", dict(
            merge_source_units=[dict(index=1, start_ms=0, end_ms=3520, span_count=4)],
            spans=[child(0, 920, "上半场"), child(940, 1000, "两边都"),
                   child(1000, 1380, "互相无法"), child(1400, 2640, "锁住彼此，")])),
        (3520, 4700, "<zh><spk1>接着", dict(spans=[child(3580, 3970, "接着")])),
        (4800, 4990, "<zh><spk1>又", dict(spans=[])),
        (5100, 5900, "<zh><spk1>进了", dict(spans=None)),
        (5980, 6940, "<zh><spk1>一球。"),
    )
    replies, sidecar, stats, _ = render(tmp_path, source, 8000)
    assert replies == [D+"上半场两边都", D+"互相无法", D+"锁住彼此，", D+"接着", D+"又",
                       D+"进了", D+"一球。", W]
    assert sidecar == dict(languages=["zh"], turn_languages=["zh"] * 7 + [None])
    assert stats["timed_spans"] == 5 and stats["fallback_segments"] == 3


def test_speaker_change_commits_and_language_change_waits_once(tmp_path):
    source = record((0, 4650, "<zh><spk1>几点？<zh><spk2>九点。<ko><spk2>네, 맞아요.<en><spk3> OK.",
                     dict(spans=[child(0, 800, "几点？"), child(1000, 1550, "九点。", speaker="spk2"),
                                 child(1700, 1980, "네, ", "ko", "spk2"),
                                 child(2010, 2850, "맞아요.", "ko", "spk2"),
                                 child(3200, 3900, " OK.", "en", "spk3")])))
    replies, sidecar, stats, row = render(tmp_path, source, 4700)
    assert replies == [D+"几点？", D+S+"九点。", D+S+"네, 맞아요.", W, D+S+" OK."]
    assert sidecar == dict(languages=["en", "ko", "zh"], turn_languages=["zh", "zh", "ko", None, "en"])
    assert stats["switch_deferred_turns"] == 2
    assert [e["turn"] for e in row["recast"]["events"] if e["kind"] == "switch_deferred"] == [2, 4]


def test_multiple_switches_natural_wait_and_last_turn(tmp_path):
    source = record((0, 430, "<zh><spk1>是。"), (500, 700, "<zh><spk2>对。"),
                    (720, 990, "<en><spk2> Yes."), (1100, 1800, "<ko><spk1>네."),
                    (1960, 2670, "<en><spk1> OK."), (3010, 3100, "<zh><spk1>好。"))
    replies, sidecar, _, _ = render(tmp_path, source, 3200)
    assert replies == [D+"是。"+S+"对。", D+S+" Yes.", D+S+"네."+S+" OK.", D+S+"好。"]
    assert sidecar["turn_languages"] == [None, "en", None, "zh"]


def test_untimed_internal_switch_is_not_assigned_the_parent_onset(tmp_path):
    source = record((10, 840, "<zh><spk1>好。<en><spk1> OK.", dict(spans=[])))
    replies, sidecar, _, _ = render(tmp_path, source, 2000)
    assert replies == [D+"好。"+S+" OK.", W]
    assert sidecar["turn_languages"] == [None, None]


def test_overlap_waits_for_earlier_text_without_changing_order(tmp_path):
    source = record((0, 2300, "<zh><spk1>等下。<ko><spk2>네.", dict(
        spans=[child(0, 1880, "等下。"), child(200, 530, "네.", "ko", "spk2")])))
    replies, sidecar, stats, _ = render(tmp_path, source, 3000)
    assert replies == [W, D+"等下。"+S+"네.", W]
    assert sidecar["turn_languages"] == [None] * 3
    assert stats["overlapping_switches"] == 1


def test_cross_parent_regressing_onset_rejected(tmp_path):
    source = record((0, 1900, "<zh><spk1>你好", dict(spans=[child(1100, 1700, "你好")])),
                    (700, 1400, "<zh><spk2>嗨"))
    with pytest.raises(ValueError, match="out of chronological order"):
        render(tmp_path, source, 3000)


def test_gap_is_based_on_selected_timestamps(tmp_path):
    audio(tmp_path, 7000)
    source = record((0, 7000, "<zh><spk1>开始结束", dict(
        spans=[child(0, 840, "开始"), child(6200, 7000, "结束")])))
    args = SimpleNamespace(tail_policy="keep", number_format="normalized", continuation_gap_ms=None)
    _, _, gap = recast_record(source, tmp_path, args)
    assert gap == (840, 6200)


def test_spaces_preserve_marker_positions_without_blank_direct(tmp_path):
    source = record((0, 4950, "<en><spk1>Hello world <en><spk2>Hi!", dict(spans=[
        child(10, 670, "Hello", "en"), child(1010, 1180, " ", "en"),
        child(2080, 2750, "world", "en"), child(2800, 2900, " ", "en"),
        child(4010, 4700, "Hi!", "en", "spk2")])))
    replies, sidecar, _, _ = render(tmp_path, source, 5500)
    assert replies == [D+"Hello", W, D+" world ", W, D+S+"Hi!", W]
    assert sidecar["turn_languages"] == ["en", None, "en", None, "en", None]


def test_open_tail_crops_to_last_child_without_generating_eos(tmp_path):
    source = record((0, 2800, "<zh><spk1>上半场。", dict(spans=[
        child(0, 720, "上半"), child(1090, 1260, "场。")])))
    replies, sidecar, _, row = render(tmp_path, source, 3000, tail="annotated-prefix")
    assert replies == [D+"上半", D+"场。"]
    assert sidecar["turn_languages"] == ["zh", "zh"]
    assert decode_chunk_ref(row["audios"][-1])["end"] == 1.26
    assert len(row["messages"]) == 5


@pytest.mark.parametrize("invalid", [
    [child(0, 500, "甲")],
    [child(0, 300, "甲"), child(820, 1500, "乙")],
    [child(400, 620, "甲"), child(30, 840, "乙")],
    [child(0, 400, "甲"), child(400, 700, "丙")],
    [child(0, 500, "甲乙", "en")],
    "not-an-array",
])
def test_invalid_nonempty_spans_are_not_silently_replaced_by_parent(tmp_path, invalid):
    with pytest.raises(ValueError):
        render(tmp_path, record((0, 1000, "<zh><spk1>甲乙", dict(spans=invalid))), 2000)


def test_parallel_index_alignment_and_exact_bytes(tmp_path):
    audio(tmp_path, 3000)
    source = tmp_path / "data.jsonl"
    lines = []
    for i in range(20):
        data = record((0, 740, f"<zh><spk1>会议{i}"), (1040, 1920, "<ko><spk2>여보세요."))
        for j, stamp in enumerate(data["timestamps"], 1):
            stamp["index"] = j
        data["timestamps"].reverse()
        lines.append(json.dumps(data, ensure_ascii=False) if i not in (0, 8, 18) else "{")
    source.write_text("\n".join(lines), encoding="utf-8")
    single, parallel = (tmp_path / name for name in ("single", "parallel"))
    for out, workers in [(single, "1"), (parallel, "2")]:
        assert main([str(source), "--output-dir", str(out), "--workers", workers]) == 0
        summary = json.loads((out / "summary.json").read_bytes())
        assert (summary["kept"], summary["rejected"]) == (17, 3)
    for target in ("train.1000ms.jsonl", "turns.jsonl", "summary.json", "rejected.jsonl"):
        assert (single / target).read_bytes() == (parallel / target).read_bytes()
    index = [json.loads(line) for line in (single / "turns.jsonl").read_bytes().splitlines()]
    trained = (single / "train.1000ms.jsonl").read_bytes().splitlines()
    assert len(index) == len(trained) == 17
    assert [entry["timestamp_line"] for entry in index] == [i for i in range(1, 21) if i not in (1, 9, 19)]
    for meta, raw in zip(index, trained):
        assert meta == {"timestamp_line": meta["timestamp_line"], "train_sha256": hashlib.sha256(raw).hexdigest(),
                        "languages": ["ko", "zh"], "turn_languages": ["zh", None, "ko"]}
        assert json.loads(raw)["messages"][2]["content"] == D+"会议"+str(meta["timestamp_line"]-1)
