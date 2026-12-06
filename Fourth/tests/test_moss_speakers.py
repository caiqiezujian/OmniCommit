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
