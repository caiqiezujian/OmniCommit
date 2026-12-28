"""The 1 s builder keeps exact timed spans and applies bounded release decisions."""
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


def render(root, source, duration, *, tail="keep", no_short_wait=False):
    audio(root, duration)
    before = json.dumps(source)
    args = SimpleNamespace(tail_policy=tail, number_format="normalized", continuation_gap_ms=None,
                           no_short_wait=no_short_wait)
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
    replies, sidecar, stats, _ = render(tmp_path, source, 8000, no_short_wait=True)
    assert replies == [D+"上半场两边都", D+"互相无法", D+"锁住彼此，", D+"接着", D+"又",
                       D+"进了", D+"一球。", W]
    assert sidecar == dict(languages=["zh"], turn_languages=["zh"] * 7 + [None])
    assert stats["timed_spans"] == 5 and stats["fallback_segments"] == 3
    replies, sidecar, stats, _ = render(tmp_path, source, 8000)
    assert replies == [D+"上半场两边都", W, D+"互相无法锁住彼此，", D+"接着", D+"又",
                       D+"进了", D+"一球。", W]
    assert sidecar["turn_languages"] == ["zh", None] + ["zh"] * 5 + [None]
    assert stats["short_deferred_turns"] == 1


def test_short_speech_waits_for_continuation_not_a_whole_sentence(tmp_path):
    source = record((0, 2500, "<zh><spk1>我明天上午去北京，你呢？", dict(spans=[
        child(0, 300, "我"), child(320, 1200, "明天上午"),
        child(1210, 1800, "去北京，"), child(1900, 2500, "你呢？")])))
    replies, index, stats, row = render(tmp_path, source, 2500, tail="short-open")
    assert replies == [W, D+"我明天上午去北京，", D+"你呢？"]
    assert index["turn_languages"] == [None, "zh", "zh"]
    assert stats["short_deferred_turns"] == 1 and not stats["switch_deferred_turns"]
    assert row["recast"]["events"] == [{"turn": 1, "kind": "short_deferred"},
                                      {"turn": 3, "kind": "annotation_end"}]
    assert [decode_chunk_ref(ref)["end"] for ref in row["audios"]] == [1, 2, 2.5]


@pytest.mark.parametrize("code,answer,fragment,following", [
    ("zh", "好的", "我", "去开会"), ("en-US", " YeS", " the", " meeting"),
    ("kor", "네", "그리고", " 다음은"), ("ja", "「はい」", "そして", "次は"),
    ("ru", "ДА", "если", " завтра"), ("de", "Nein", "wenn", " du"),
    ("fr", "D’accord", "parce que", " je"), ("es", "SÍ", "si", " vienes"),
    ("pt-BR", "NÃO", "no", " Brasil"), ("it", "sì", "si", " vede"),
    ("ar", "نَـعَمْ", "إذا", " وصل"), ("th", "ใช่ค่ะ", "เพราะ", "วันนี้"),
])
def test_language_specific_replies_are_protected_without_rewriting(tmp_path, code, answer, fragment, following):
    tag = f"<{code}><spk1>"
    for body, expected in ((answer, [D+answer, D+following]), (fragment, [W, D+fragment+following])):
        source = record((450, 800, tag+body), (920, 1300, tag+following))
        assert render(tmp_path, source, 1600)[0] == expected


@pytest.mark.parametrize("body", ["为什么？”", "真的，", "明日。", "等下—", "هل؟", "هنا،", "ต่อฯ", "ไป๚"])
def test_pause_is_a_boundary_even_without_a_known_language(tmp_path, body):
    assert render(tmp_path, record((500, 880, "<und><spk1>"+body),
                                   (920, 1300, "后文")), 1400)[0] == [D+body, D+"后文"]


@pytest.mark.parametrize("begin,end,onset,hold", [
    (200, 600, 900, True), (199, 600, 900, False), (200, 600, 901, False),
    (700, 920, 1000, False), (700, 920, 999, True), (700, 920, 919, False),
])
def test_speech_duration_gap_and_start_limits(tmp_path, begin, end, onset, hold):
    replies, _, stats, _ = render(tmp_path, record((begin, end, "<zh><spk1>我"),
                                                 (onset, 1540, "明天去")), 1600)
    assert replies == ([W, D+"我明天去"] if hold else [D+"我", D+"明天去"])
    assert stats["short_deferred_turns"] == int(hold)


def test_total_speech_excludes_gaps_and_counts_all_completed_spans(tmp_path):
    source = record((150, 350, "<zh><spk1>我"), (580, 780, "今天"), (800, 1500, "去北京"))
    assert render(tmp_path, source, 1500)[0] == [W, D+"我今天去北京"]
    source["timestamps"][0]["start_ms"] = 149
    assert render(tmp_path, source, 1500)[0] == [D+"我今天", D+"去北京"]
    source = record((0, 200, "<zh><spk1>我"), (200, 500, "今天"), (500, 900, "下午"),
                    (920, 1500, "开会"))
    assert render(tmp_path, source, 1500)[0] == [D+"我今天下午", D+"开会"]


def test_no_chain_and_no_early_text_when_following_is_still_incomplete(tmp_path):
    source = record((500, 800, "<zh><spk1>我"), (820, 2200, "明天上午去"))
    assert render(tmp_path, source, 2250)[0] == [W, D+"我", D+"明天上午去"]
    source = record((650, 920, "<zh><spk1>我"), (950, 1150, "们"), (1180, 2350, "一起去"))
    assert render(tmp_path, source, 2350)[0] == [W, D+"我们", D+"一起去"]


def test_switch_has_priority_and_the_carried_prefix_cannot_wait_again(tmp_path):
    source = record((0, 450, "<zh><spk1>开始。"), (550, 840, "<ko><spk2>그리고"),
                    (900, 1200, " 다음"), (1230, 2250, " 소식입니다."))
    replies, sidecar, stats, _ = render(tmp_path, source, 2300)
    assert replies == [D+"开始。", D+S+"그리고 다음", D+" 소식입니다."]
    assert sidecar["turn_languages"] == ["zh", "ko", "ko"]
    assert (stats["switch_deferred_turns"], stats["short_deferred_turns"]) == (1, 0)
    source = record((0, 780, "<zh><spk1>开始。"), (1350, 1550, "<ko><spk2>그리고"),
                    (1580, 2200, " 다음"), (2250, 2630, "<en><spk3>Hi"), (3100, 3570, " there"))
    replies, _, stats, _ = render(tmp_path, source, 3700)
    assert replies == [D+"开始。", W, D+S+"그리고 다음", D+S+"Hi there"]
    assert (stats["switch_deferred_turns"], stats["short_deferred_turns"]) == (2, 0)


def test_short_hold_before_switch_keeps_markers_and_original_order(tmp_path):
    source = record((100, 400, "<zh><spk1>我"), (420, 1150, "知道"),
                    (1200, 1400, "<en><spk2>OK"), (1500, 1740, "<ko><spk3>예"),
                    (1900, 2380, " 맞아요"))
    replies, index, stats, row = render(tmp_path, source, 2400)
    assert replies == [W, D+"我知道"+S+"OK", D+S+"예 맞아요"]
    assert index["turn_languages"] == [None, None, "ko"]
    assert (stats["switch_deferred_turns"], stats["short_deferred_turns"]) == (1, 1)
    assert [(e["turn"], e["kind"]) for e in row["recast"]["events"]] == [
        (1, "short_deferred"), (2, "speaker_change"), (2, "switch_deferred"),
        (3, "speaker_change"), (3, "audio_end")]


@pytest.mark.parametrize("tag", ["<zh><spk2>", "<ko><spk1>"])
def test_no_hold_across_attribution_or_on_a_new_speaker(tmp_path, tag):
    source = record((400, 670, "<zh><spk1>我"), (710, 1150, tag+"A"), (1200, 2350, "B"))
    assert render(tmp_path, source, 2350)[0] == [D+"我", D+S+"A", D+"B"]


def test_respects_clip_boundaries_and_separate_punctuation(tmp_path):
    source = record((200, 550, "<zh><spk1>我"), (700, 1250, "今天"))
    source["synthesis"] = dict(sample_rate=1000, clips=[
        dict(start_frame=0, end_frame=600), dict(start_frame=600, end_frame=1300)])
    assert render(tmp_path, source, 1300)[0] == [D+"我", D+"今天"]
    source = record((200, 550, "<zh><spk1>我"), (700, 1250, "。"))
    assert render(tmp_path, source, 1300)[0] == [D+"我", D+"。"]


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


def test_cli_can_isolate_short_wait_without_changing_switches_or_audio(tmp_path):
    audio(tmp_path, 3000)
    source = tmp_path / "input.jsonl"
    sample = record((200, 550, "<zh><spk1>我"), (600, 1230, "知道"),
                    (1300, 1710, "<ko><spk2>네"), (1910, 2640, " 맞아요"))
    source.write_text(json.dumps(sample)+"\n", encoding="utf-8")
    output = []
    for enabled in (True, False):
        dest = tmp_path / str(enabled)
        flags = [] if enabled else ["--no-short-wait"]
        assert main([str(source), "--output-dir", str(dest), "--workers", "1", *flags]) == 0
        summary = json.loads((dest / "summary.json").read_bytes())
        assert summary["short_wait"]["enabled"] is enabled
        stats = summary["by_chunk_ms"]["1000"]
        assert stats["short_deferred_rows"] == stats["short_deferred_turns"] == int(enabled)
        assert stats["switch_deferred_turns"] == 1
        raw = (dest / "train.1000ms.jsonl").read_bytes().rstrip(b"\r\n")
        index = json.loads((dest / "turns.jsonl").read_bytes())
        assert index["train_sha256"] == hashlib.sha256(raw).hexdigest()
        assert index["turn_languages"] == [None if enabled else "zh", "zh", "ko"]
        row = json.loads(raw)
        validate_row(row, decode=True)
        output.append(row)
        assert row["messages"][6]["content"] == D+S+"네 맞아요"
    assert output[0]["audios"] == output[1]["audios"]
    assert output[0]["messages"][2]["content"] == W
    assert output[1]["messages"][2]["content"] == D+"我"
