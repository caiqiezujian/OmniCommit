"""Test meeting mapping with scripted *local* MOSS labels, without model weights."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.moss_speakers import MossSpeakerGallery


def audio(value, seconds=2):
    return np.full(round(seconds * 16000), value, dtype="float32")


def reply(*intervals):
    return lambda _: [dict(start=start, end=end, speaker=label) for start, end, label in intervals]


def ids(rows):
    return [row["speaker_id"] for row in rows]


def test_reference_replay_with_permuted_labels_recognizes_returning_speaker():
    gallery = MossSpeakerGallery()
    first = audio(.1)
    assert ids(gallery.identify(first, reply((0, 2, "S01")))) == [1]
    first[:] = 0  # Anchor must own its samples.
    assert ids(gallery.identify(audio(.2), reply((0, 2, "S04"), (2.5, 4.5, "S01")))) == [2]

    def returning(joined):
        expected = np.concatenate((audio(.1), audio(0, .5), audio(.2), audio(0, .5), audio(.3)))
        np.testing.assert_array_equal(joined, expected)
        return reply((0, 2, "S02"), (2.5, 4.5, "S01"), (5, 7, "S02"))(joined)

    assert gallery.identify(audio(.3), returning) == [dict(start=0., end=2., speaker_id=1)]


@pytest.mark.parametrize("reference_reports", [
    [],                              # Missing reference.
    [(0, .5, "X")],                  # Weak coverage.
    [(0, .8, "X"), (.8, 2, "Y")],   # Split/mixed reference.
    [(0, 3, "X")],                   # MOSS ran reference speech into the query.
])
def test_ambiguous_references_cannot_enroll(reference_reports):
    gallery = MossSpeakerGallery()
    gallery.identify(audio(.1), reply((0, 2, "X")))
    rows = gallery.identify(audio(.2), reply(*reference_reports, (3, 4.5, "Y")))
    assert rows and all(row["speaker_id"] is None for row in rows)
    # A later clear inference can still create the true second ID.
    assert ids(gallery.identify(audio(.2), reply((0, 2, "B"), (2.5, 4.5, "A")))) == [2]


def test_colliding_local_label_cannot_match_two_known_anchors():
    gallery = MossSpeakerGallery()
    gallery.identify(audio(.1), reply((0, 2, "A")))
    gallery.identify(audio(.2), reply((0, 2, "A"), (2.5, 4.5, "B")))
    assert ids(gallery.identify(audio(.3), reply((0, 2, "X"), (2.5, 4.5, "X"), (5, 7, "X")))) == [None]


def test_overlap_short_speech_and_silence_do_not_register():
    gallery = MossSpeakerGallery()
    # MOSS attributes simultaneous speech to two local speakers.
    assert ids(gallery.identify(audio(.1), reply((0, 1.8, "A"), (.25, 2, "B")))) == [None, None]
    assert ids(gallery.identify(audio(.1), reply((.1, .3, "A")))) == [None]
    assert gallery.identify(audio(0), lambda _: pytest.fail("silence was submitted")) == []
    assert ids(gallery.identify(audio(.2), reply((0, 2, "B")))) == [1]


def test_cap_keeps_unmatched_turns_and_preserves_known_ids():
    gallery = MossSpeakerGallery(max_speakers=1)
    gallery.identify(audio(.1), reply((0, 2, "X")))
    result = gallery.identify(audio(.2), reply((0, 2, "B"), (2.5, 4.5, "A")))
    assert result == [dict(start=0., end=2., speaker_id=None)]
    assert ids(gallery.identify(audio(.1), reply((0, 2, "B"), (2.5, 4.5, "B")))) == [1]


def test_duplicate_reports_are_collapsed_and_two_clear_voices_can_enroll_in_one_call():
    gallery = MossSpeakerGallery()
    assert gallery.identify(audio(.2, 4), reply((0, 2, "A"), (0, 2, "A"), (2, 4, "B"))) == [
        dict(start=0., end=2., speaker_id=1), dict(start=2., end=4., speaker_id=2)]


@pytest.mark.parametrize(("target_label", "expected_id"), [("B", 1), ("C", 3)])
def test_web_second_switch_compares_actual_replayed_references(target_label, expected_id):
    gallery = MossSpeakerGallery()
    first = gallery.identify_turn(audio(.1), reply((0, 2, "C")), start_sample=16000)
    assert (first["decision"], first["speaker_id"]) == ("new", 1)
    second = gallery.identify_turn(audio(.2), reply((0, 2, "B"), (2.5, 4.5, "A")), start_sample=64000)
    assert second["speaker_id"] == 2

    class Inference:
        def with_diagnostics(self, joined):
            np.testing.assert_array_equal(joined, np.concatenate([
                audio(.1), audio(0, .5), audio(.2), audio(0, .5), audio(.3)]))
            rows = reply((0, 2, "B"), (2.5, 4.5, "A"), (5, 7, target_label))(joined)
            return {"segments": rows, "raw_text": "raw model reply"}

    outcome = gallery.identify_turn(audio(.3), Inference(), start_sample=160000)
    assert outcome["speaker_id"] == expected_id
    assert outcome["decision"] == ("known" if expected_id == 1 else "new")
    assert outcome["segments"] == [dict(start_sample=160000, end_sample=192000, speaker_id=expected_id)]
    audit = outcome["diagnostics"]
    assert audit["MOSS原始输出"] == "raw model reply"
    assert [(ref["会议编号"], ref["原音频_s"], ref["拼接输入_s"], ref["命中局部标签"], ref["结果"])
            for ref in audit["参考音频"]] == [(1, [1, 3], [0, 2], ["B"], "已匹配"),
                                         (2, [4, 6], [2.5, 4.5], ["A"], "已匹配")]
    assert audit["本轮原音频_s"] == [10, 12]
    assert audit["本轮拼接输入_s"] == [5, 7]


def test_web_incomplete_reference_or_overlap_does_not_consume_an_id():
    gallery = MossSpeakerGallery()
    gallery.identify_turn(audio(.1), reply((0, 2, "A")), start_sample=0)
    for rows in [((2.5, 4.5, "B"),), ((0, 2, "A"), (2.5, 4.5, "B"), (2.5, 4.5, "C"))]:
        outcome = gallery.identify_turn(audio(.2), reply(*rows), start_sample=48000)
        assert outcome["decision"] == "pending" and not outcome["segments"]
        assert outcome["reason"]
    assert gallery.identify_turn(audio(.2), reply((0, 2, "A"), (2.5, 4.5, "B")),
                                 start_sample=96000)["speaker_id"] == 2


@pytest.mark.parametrize(("reference_end", "query_start", "query_label", "expected"), [
    (2., 2.5 - 1 / 16000, "B", 2),    # One sample early in our half-second silence.
    (2.4, 2.5, "B", 2),               # Extra trailing silence belongs to neither voice.
    (2.4, 2.1, "A", 1),               # Same local label, overlap wholly in the silence.
])
def test_web_ignores_only_synthetic_silence_on_timestamp_edges(reference_end, query_start, query_label, expected):
    gallery = MossSpeakerGallery()
    gallery.identify_turn(audio(.1), reply((0, 2, "first")), start_sample=0, segment_number=1)
    rows = reply((0, reference_end, "A"), (2.05, 2.30, "noise"), (query_start, 4.5, query_label))
    out = gallery.identify_turn(audio(.2), rows, start_sample=160000, segment_number=2)
    assert out["speaker_id"] == expected
    assert out["segments"] == [dict(start_sample=160000, end_sample=192000, speaker_id=expected)]
    assert out["diagnostics"]["MOSS返回分段"] == rows(None)
    assert out["diagnostics"]["人工静音边界校正"]


@pytest.mark.parametrize("intervals", [
    ((0, 2.5 + 1 / 16000, "A"), (2.6, 4.5, "B")),  # 1 real query sample inside the reference report.
    ((0, 2, "A"), (2 - 1 / 16000, 4.5, "B")),      # 1 real reference sample inside query report.
    ((0, 2, "A"), (2.4, 4.5, "B"), (2.5, 4.5, "C")),  # Two labels in actual query speech.
    ((0, 2, "A"), (2.4, 4.65, "B")),               # Outside the concatenated audio's valid time.
    ((0, 2, "A"), (2.4, 4.5, None)),                # No speaker label.
])
def test_web_padding_correction_keeps_unsafe_acoustic_matches_pending(intervals):
    gallery = MossSpeakerGallery()
    gallery.identify_turn(audio(.1), reply((0, 2, "A")), start_sample=0, segment_number=1)
    out = gallery.identify_turn(audio(.2), reply(*intervals), start_sample=160000, segment_number=2)
    assert (out["decision"], out["speaker_id"]) == ("pending", None)


def _two_references_from_meeting():
    gallery = MossSpeakerGallery()
    gallery.identify_turn(audio(.1, 1.64), reply((0, 1.64, "S01")), start_sample=0, segment_number=1)
    enrolled = gallery.identify_turn(audio(.2, 1.64), reply((0, 1.62, "S01"), (2.14, 3.78, "S02")),
                                     start_sample=5 * 16000, segment_number=2)
    assert enrolled["speaker_id"] == 2
    return gallery


def test_first_change_needs_more_than_one_unbroken_label_over_the_entire_recording():
    gallery = MossSpeakerGallery()
    gallery.identify_turn(audio(.1), reply((0, 2, "A")), start_sample=0, segment_number=1)
    uncertain = gallery.identify_turn(audio(.2), reply((0, 4.5, "A")), start_sample=32000, segment_number=2)
    assert (uncertain["decision"], uncertain["speaker_id"]) == ("pending", None)
    retry = gallery.identify_turn(audio(.2), reply((0, 2, "A"), (2.5, 4.5, "B")),
                                  start_sample=64000, segment_number=2)
    assert (retry["decision"], retry["speaker_id"]) == ("new", 2)


def test_real_web_report_keeps_returning_speaker_when_one_label_covers_reference_and_query():
    gallery = _two_references_from_meeting()
    result = gallery.identify_turn(audio(.2), reply((0, 1.62, "S01"), (2.14, 6.22, "S02")),
                                   start_sample=27 * 16000, segment_number=5)
    assert (result["decision"], result["speaker_id"]) == ("known", 2)
    assert result["diagnostics"]["跨间隔同声核对"]["查询有效_s"] == [4.28, 6.22]
    assert result["segments"] == [dict(start_sample=27 * 16000, end_sample=round(28.94 * 16000), speaker_id=2)]


def test_new_third_reference_participates_when_all_three_speakers_return():
    gallery = _two_references_from_meeting()
    third = gallery.identify_turn(audio(.3), reply((.06, 1.64, "A"), (2.15, 3.71, "B"), (4.25, 6.13, "C")),
                                  start_sample=13 * 16000, segment_number=3)
    assert (third["decision"], third["speaker_id"]) == ("new", 3)
    # With a third reference in the joint recording the next query starts
    # at 6.63 s. MOSS may rename every local label on each call.
    for segment, voice, labels in [
        (4, 1, ("C", "B", "A")),
        (5, 2, ("A", "C", "B")),
        (6, 3, ("B", "A", "C")),
    ]:
        first, second, last = labels
        rows = [(0, 1.64, first), (2.14, 3.78, second)]
        if voice == 3:
            rows.append((4.28, 8.60, last))
        else:
            rows.extend([(4.28, 6.13, last), (6.60, 8.60, labels[voice - 1])])
        out = gallery.identify_turn(audio(voice / 10), reply(*rows), start_sample=segment * 10 * 16000,
                                    segment_number=segment)
        assert (out["decision"], out["speaker_id"]) == ("known", voice)
        assert len(out["diagnostics"]["参考音频"]) == 3


@pytest.mark.parametrize("rows", [
    ((0, 1.62, "A"), (2.14, 5.30, "B")),    # Only half of this query is covered by the bridge.
    ((0, 1.62, "A"), (3.1, 6.22, "B")),     # Only part of the reference supports the link.
    ((0, 1.62, "B"), (2.14, 6.22, "B")),    # Same label also attached to speaker 1.
    ((2.14, 6.22, "B"),),                   # Earlier reference unaccounted for.
    ((0, 1.62, "A"), (2.14, 6.22, "B"), (5.03, 5.15, "C")),
    ((0, 1.62, "A"), (2.14, 6.22, "B"), (2.5, 2.6, None)),
])
def test_last_reference_bridge_requires_unambiguous_evidence_on_both_sides(rows):
    gallery = _two_references_from_meeting()
    result = gallery.identify_turn(audio(.2), reply(*rows), start_sample=27 * 16000)
    assert (result["decision"], result["speaker_id"]) == ("pending", None)


def test_web_mid_turn_boundary_requires_evidence_and_uses_only_clean_tail():
    gallery = MossSpeakerGallery()
    gallery.identify_turn(audio(.1), reply((0, 2, "A")), start_sample=0)
    short = gallery.identify_turn(audio(.2, 1), reply((0, 2, "A"), (2.5, 3.5, "A")),
                                  start_sample=64000, target="tail")
    assert short["decision"] == "pending"  # Can't time a boundary from a single MOSS label.
    result = gallery.identify_turn(audio(.2, 3), reply((0, 2, "A"), (2.5, 3.75, "A"), (3.75, 5.5, "B")),
                                   start_sample=64000, target="tail")
    assert result["speaker_id"] == 2 and result["diagnostics"]["新增参考原音频_s"] == [5.25, 7]
    assert result["segments"] == [dict(start_sample=84000, end_sample=112000, speaker_id=2)]
    # A known returning voice can be recognized from a shorter sample.
    known = gallery.identify_turn(audio(.1, 1), reply((0, 2, "X"), (2.5, 4.25, "Y"), (4.75, 5.5, "X")),
                                  start_sample=112000)
    assert known["speaker_id"] == 1


def test_short_clean_opening_can_anchor_one_and_must_be_heard_on_reference_replay():
    gallery = MossSpeakerGallery()
    first = gallery.identify_turn(audio(.1, .8), reply((0, .8, "A")), start_sample=0, segment_number=1)
    assert first["speaker_id"] == 1
    # 0.53 out of 0.8 s exceeds 65%, but doesn't supply the needed 0.6 s.
    weak = gallery.identify_turn(audio(.2), reply((0, .53, "X"), (1.3, 3.3, "Y")),
                                 start_sample=16000, segment_number=2)
    assert weak["speaker_id"] is None and weak["diagnostics"]["参考音频"][0]["结果"] == "参考覆盖不足"
    second = gallery.identify_turn(audio(.2), reply((0, .7, "X"), (1.3, 3.3, "Y")),
                                   start_sample=16000, segment_number=2)
    assert (second["decision"], second["speaker_id"]) == ("new", 2)


def test_unusable_opening_reserves_one_and_known_second_remains_identifiable():
    gallery = MossSpeakerGallery()
    first = gallery.identify_turn(audio(.1, .3), reply((0, .3, "A")), start_sample=0, segment_number=1)
    assert first["speaker_id"] is None
    # First probe of the second speaker is short. Retry still uses Omni's
    # SECOND segment index, so the first acoustic reference can safely be #2.
    short = gallery.identify_turn(audio(.2), reply((.1, 1.3, "A")), start_sample=16000, segment_number=2)
    assert short["speaker_id"] is None
    second = gallery.identify_turn(audio(.2, 3), reply((.1, 2.1, "A")), start_sample=16000, segment_number=2)
    assert (second["decision"], second["speaker_id"]) == ("opening_order", 2)
    third = gallery.identify_turn(audio(.3), reply((0, 2, "X"), (2.5, 4.5, "Y")),
                                  start_sample=64000, segment_number=3)
    assert third["speaker_id"] is None and "1号或新人" in third["reason"]
    returning = gallery.identify_turn(audio(.2), reply((0, 2, "Z"), (2.5, 4.5, "Z")),
                                      start_sample=96000, segment_number=4)
    assert (returning["decision"], returning["speaker_id"]) == ("known", 2)
    assert returning["diagnostics"]["参考音频"][0]["会议编号"] == 2
    skipped = MossSpeakerGallery().identify_turn(audio(.3), reply((0, 2, "Y")), start_sample=32000,
                                                 segment_number=3)
    assert skipped["speaker_id"] is None
