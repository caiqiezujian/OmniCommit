"""Deterministic label checks. WAV samples only supply duration, no ASR is run."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]
from fourth_asr.protocol import DIRECT as D, SPK_CHANGE as S, WAIT as W
from fourth_asr.sft_checks import validate_row
from recast_1s import recast_record
from recast_1s_experiment import audio_replies, experiment


def render(root, segments, ms, *, window=1000, early=False, extra=None, tail="keep"):
    with wave.open(str(root / "one.wav"), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", ""))
        file.writeframes(bytes(32 * ms))
    record = dict(audios=["one.wav"],
                  messages=[dict(role="assistant", content="".join(s[2] for s in segments))],
                  output=dict(segments=[dict(source_text=s[2]) for s in segments]),
                  timestamps=[dict(start_ms=s[0], end_ms=s[1], **(s[3] if len(s) == 4 else {}))
                              for s in segments], **(extra or {}))
    before = json.dumps(record)
    args = SimpleNamespace(tail_policy=tail, number_format="normalized", continuation_gap_ms=None,
                           language_window_ms=window, early_clauses=early)
    row, stats, audit = experiment(record, root, args)
    baseline, _, _ = recast_record(record, root, SimpleNamespace(**vars(args), legacy=True))
    assert json.dumps(record) == before
    assert row["audios"] == baseline["audios"]
    validate_row(row, decode=True)
    assert audit["old"] == [m["content"] for m in audio_replies(baseline)]
    assert audit["new"] == [m["content"] for m in audio_replies(row)]
    assert sum(stats[k] for k in ("wait_deliberate", "wait_with_annotation",
                                  "wait_without_annotation")) == stats["new_wait"]
    return audit, stats


def test_speaker_only_language_only_and_rapid_switches(tmp_path):
    audit, stats = render(tmp_path, [
        (0, 940, "<zh><spk1>您几点到？"),
        (1100, 1850, "<zh><spk2>明早九点。"),
        (2600, 2970, "<ko><spk2>네, "),
        (3010, 3500, "<ko><spk2>맞아요."),
        (3560, 3990, "<en><spk3> OK."),
        (4050, 4500, "<zh><spk1>收到。"),
    ], 6000)
    assert audit["old"][1:3] == [W, D + S + "明早九点。"]
    assert audit["new"] == [D+"您几点到？", D+S+"明早九点。", W, D+S+"네, 맞아요.",
                            D+S+" OK.", D+S+"收到。"]
    assert stats["new_deferred"] == 3 and stats["wait_deliberate"] == 1
    assert stats["language_switches"] == 3 and stats["speaker_only"] == 1


@pytest.mark.parametrize("onset,window,wait", [
    (1000, 1000, True), (1000, 400, False), (1600, 400, True),
    (1599, 400, False), (1780, 0, False), (990, 1000, False),
])
def test_only_new_openings_inside_window(tmp_path, onset, window, wait):
    audit, _ = render(tmp_path, [(0, 750, "<zh><spk1>时间？"),
                                 (onset, 1950, "<ko><spk2>내일.")], 3000, window=window)
    phrase = D+S+"내일."
    assert audit["new"][1:] == ([W, phrase] if wait else [phrase, W])


def test_internal_unknown_and_final_tail(tmp_path):
    audit, stats = render(tmp_path, [(100, 950, "<zh><spk1>时间？<ko><spk2>내일."),
                                     (1000, 2480, "<ko><spk2> 네."),
                                     (3010, 3130, "<zh><spk1>谢谢。")],
                          3200, tail="annotated-prefix")
    assert audit["new"] == [D+"时间？"+S+"내일.", W, D+" 네.", D+S+"谢谢"]
    assert stats["unknown_language_onsets"] == stats["wait_with_annotation"] == 1


def test_multiple_changes_keep_completed_prefix(tmp_path):
    audit, stats = render(tmp_path, [
        (0, 250, "<zh><spk1>可以。"), (320, 600, "<en><spk2> OK."),
        (680, 900, "<ko><spk3>네."), (2050, 2900, "<ko><spk4>감사합니다."),
    ], 4000)
    assert audit["new"] == [D+"可以。"+S+" OK.", D+S+"네.", D+S+"감사합니다.", W]
    assert stats["new_deferred"] == 1 and stats["wait_without_annotation"] == 1


def segment(left, right, *, start=1050):
    return (0, 3400, "<zh><spk1>" + left + right, {"spans": [
        dict(start_ms=0, end_ms=980, language="zh", speaker="spk1", text_plain=left),
        dict(start_ms=start, end_ms=2890, language="zh", speaker="spk1", text_plain=right)]})


def test_early_release_preserves_end_and_control(tmp_path):
    seg = segment("先说时间，", "我们明天出发。")
    audit, stats = render(tmp_path, [seg], 4000, early=True)
    assert audit["old"] == [W, W, W, D+"先说时间，我们明天出发。"]
    assert audit["new"] == [D+"先说时间，", W, W, D+"我们明天出发。"]
    assert stats["safe_boundaries"] == 1
    assert stats["old_wait_streaks_ge3"] == 1 and stats["new_wait_streaks_ge3"] == 0
    control, _ = render(tmp_path, [seg], 4000)
    assert control["old"] == control["new"]


@pytest.mark.parametrize("seg,extra", [
    (segment("金额为3.", "14元。"), None),
    (segment("因为", "今天有雨。"), None),
    (segment("收到，", "下午见。", start=740), None),
    (segment("收到，", "下午见。"), dict(synthesis=dict(sample_rate=1000, clips=[
        dict(start_frame=0, end_frame=1000), dict(start_frame=1000, end_frame=4000)]))),
    ((0, 3400, "<zh><spk1>收到，下午见。"), None),
])
def test_no_made_up_boundaries(tmp_path, seg, extra):
    audit, stats = render(tmp_path, [seg], 4000, early=True, extra=extra)
    assert audit["new"] == audit["old"]
    assert stats["long_without_cut"] == 1 and audit["realign"][0]["end_ms"] == 3400


def test_probe_uses_complete_history_units_only(tmp_path):
    audit, stats = render(tmp_path, [(0, 300, "<zh><spk1>收到，"),
                                     (320, 970, "<zh><spk1>会议改到"),
                                     (1100, 1850, "<zh><spk1>周五。"),
                                     (2250, 2900, "<ko><spk2>네.")], 4000)
    probe = audit["probe"]["lab_request"]
    assert probe["first"] == probe["last"] == 3
    assert probe["score_action"] and probe["tail"] == 1
    assert probe["fixed"] == {"1": D+"收到，会议改到", "2": D+"周五。"}
    assert probe["edits"] == {"1": D+"收到，", "2": D+"会议改到周五。"}
    assert audit["probe"]["reference"] == [W, D+S+"네."]
    assert audit["new"] == list(probe["fixed"].values()) + audit["probe"]["reference"]
    assert stats["history_probe_rows"] == 1


def test_do_not_move_words_between_different_source_clips(tmp_path):
    meta = dict(synthesis=dict(sample_rate=1000, clips=[
        dict(start_frame=0, end_frame=1000), dict(start_frame=1000, end_frame=4000)]))
    audit, _ = render(tmp_path, [(0, 300, "<zh><spk1>收到，"), (320, 970, "<zh><spk1>会议改到"),
                                 (1100, 1850, "<zh><spk1>周五。")], 4000, extra=meta)
    assert audit["probe"] is None


def test_long_output_transition_counts_exclude_eos(tmp_path):
    _, stats = render(tmp_path, [(0, 970, "<zh><spk1>" + "长" * 20),
                                 (1100, 2800, "<zh><spk1>终于说完了。")], 3000)
    assert stats["new_after_long_wait"] == stats["new_after_long"] == 1
    assert stats["new_after_short"] == 0


def test_language_onset_inside_an_early_clause(tmp_path):
    spans = [dict(start_ms=0, end_ms=650, language="zh", speaker="spk1", text_plain="几点？"),
             dict(start_ms=1680, end_ms=2450, language="ko", speaker="spk2", text_plain="아홉 시요.")]
    audit, _ = render(tmp_path, [(0, 2450, "<zh><spk1>几点？<ko><spk2>아홉 시요.",
                                  dict(spans=spans))], 4000, early=True)
    assert audit["new"] == [D+"几点？", W, D+S+"아홉 시요.", W]
