"""Check which PCM, model history and visible words a delayed speaker actually uses."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.http_service import create_app
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.runtime.streaming import GenerationTruncated
from fourth_asr.service_session import FourthStreamOptions


URL = "/v1/meetings/speakers"
STEP = 16000


class AudioReplay:
    """Select replies by the actual audio of this decode; record every prior message."""

    def __init__(self, primary, merged):
        self.primary = primary
        self.merged = merged
        self.calls = []

    def generate(self, messages, audios):
        def signature(pcm):
            turns = tuple(round(float(sample) * 32768) for sample in pcm[::STEP])
            np.testing.assert_array_equal(pcm, np.repeat(np.array(turns), STEP) / 32768)
            return turns

        clips = tuple(signature(pcm) for pcm in audios)
        history = tuple(m["content"] for m in messages if m["role"] == "assistant")
        self.calls.append((clips, history))
        keys = clips[-1]
        reply = self.primary[keys[0] - 1] if len(keys) == 1 else self.merged[keys]
        if isinstance(reply, Exception):
            raise reply
        return {"text": reply}

    def redecodes(self):
        return [(clips, history) for clips, history in self.calls if len(clips[-1]) > 1]


def client_for(backend, *, enabled=True, wait_review=False, delay=2, debug_dir=None, **options):
    settings = FourthStreamOptions(protocol="speaker", enable_recovery=wait_review,
                                   recovery_mode="merged_audio", **options)
    return TestClient(create_app(lambda: backend, settings, speaker_delay_enabled=enabled,
                                 speaker_delay_turns=delay, debug_dir=debug_dir))


def packet(client, *ids):
    pcm = np.repeat(np.array(ids, dtype="<i2"), STEP)
    response = client.post(URL + "/chunks", content=pcm.tobytes(), headers={"Content-Type": "audio/pcm"})
    assert response.status_code == 200, response.text
    text = response.json()["src"]
    assert SPK_CHANGE not in text and DIRECT not in text and WAIT not in text
    return text


@pytest.mark.parametrize("at_deadline", [WAIT, DIRECT + " now"])
def test_deadline_redecodes_whole_audio_with_pre_switch_prefix_and_preserves_primary(at_deadline, tmp_path):
    primary = [DIRECT + "Intro.", DIRECT + SPK_CHANGE + "I'll", DIRECT + " go", at_deadline, DIRECT + " Bye."]
    aggregate = DIRECT + SPK_CHANGE + "I'll go now."
    model = AudioReplay(primary, {(2, 3, 4): aggregate})
    with client_for(model, debug_dir=tmp_path) as client:
        assert packet(client, 1, 2) == "Intro."
        assert packet(client, 3) == ""
        assert packet(client, 4) == "I'll go now."
        assert client.get(URL + "/result").json()["turns"][-1]["text"] == at_deadline
        assert packet(client, 5) == " Bye."
    assert model.redecodes() == [(((1,), (2, 3, 4)), (primary[0],))]
    assert model.calls[-1] == (tuple((i,) for i in range(1, 6)), tuple(primary[:4]))
    journal, = tmp_path.rglob("events.jsonl")
    rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    review, = [r for r in rows if r["事件"] == "说话人合并复核"]
    assert review["原逐轮正文"] == "I'll go" + (" now" if at_deadline != WAIT else "")
    assert review["采用正文"] == "I'll go now."
    assert review["复核音频_s"] == [1., 4.]


def test_immediate_next_speaker_reuses_single_round_and_starts_the_next_clock():
    primary = [DIRECT + SPK_CHANGE + "A", DIRECT + SPK_CHANGE + "B",
               DIRECT + SPK_CHANGE + "C", DIRECT + " continues", WAIT]
    model = AudioReplay(primary, {(3, 4, 5): DIRECT + SPK_CHANGE + "C continues."})
    with client_for(model) as client:
        assert [packet(client, i) for i in range(1, 6)] == ["", "A", "B", "", "C continues."]
    assert model.redecodes() == [(((1,), (2,), (3, 4, 5)), tuple(primary[:2]))]


def test_switch_mid_start_and_mid_end_includes_both_shared_seconds_and_only_releases_middle_words():
    primary = [DIRECT + "Intro.", DIRECT + "A ends." + SPK_CHANGE + "I",
               DIRECT + " agree." + SPK_CHANGE + "C starts", WAIT, DIRECT + " now"]
    model = AudioReplay(primary, {
        (2, 3): DIRECT + "A ends." + SPK_CHANGE + "I agree!" + SPK_CHANGE + "C starts",
        (3, 4, 5): DIRECT + " agree." + SPK_CHANGE + "C starts now.",
    })
    with client_for(model) as client:
        assert [packet(client, i) for i in range(1, 6)] == ["Intro.", "A ends.", "I agree!", "", "C starts now."]
    assert model.redecodes() == [
        (((1,), (2, 3)), (primary[0],)),
        (((1,), (2,), (3, 4, 5)), tuple(primary[:2])),
    ]


@pytest.mark.parametrize("unsuitable", [
    WAIT, DIRECT + "Old and new voices.", DIRECT + "Different old text." + SPK_CHANGE + "New.",
    DIRECT + "Old." + SPK_CHANGE + "New." + SPK_CHANGE + "Extra voice.",
    RuntimeError("secondary decode failed"), GenerationTruncated("test", 64, 90, 64, 4352),
])
def test_uncertain_boundary_or_review_failure_releases_only_original_speaker_once(unsuitable):
    primary = [DIRECT + "Old." + SPK_CHANGE + "New", DIRECT + " text", WAIT, DIRECT + " Next."]
    model = AudioReplay(primary, {(1, 2, 3): unsuitable})
    with client_for(model) as client:
        assert [packet(client, i) for i in range(1, 5)] == ["Old.", "", "New text", " Next."]
        assert client.post(URL + "/end").json() == {"src": ""}
    assert model.redecodes() == [(((1, 2, 3),), ())]
    assert model.calls[-1][1] == tuple(primary[:3])


@pytest.mark.parametrize("old, reviewed_old, expected", [
    ("Old.", "OLD!", "New!"),
    ("ปี", "ปู", "New"),
])
def test_review_anchor_ignores_case_and_punctuation_but_preserves_thai_vowels(old, reviewed_old, expected):
    model = AudioReplay([DIRECT + old + SPK_CHANGE + "New", WAIT, WAIT],
                        {(1, 2, 3): DIRECT + reviewed_old + SPK_CHANGE + "New!"})
    with client_for(model) as client:
        assert packet(client, 1) == old
        assert packet(client, 2, 3) == expected
    assert model.redecodes() == [(((1, 2, 3),), ())]


@pytest.mark.parametrize("final", [False, True])
def test_midturn_speaker_flush_reviews_heard_audio_once_on_pause_or_end(final):
    primary = [DIRECT + "A." + SPK_CHANGE + "B", DIRECT + " continues"]
    model = AudioReplay(primary, {(1, 2): DIRECT + "A." + SPK_CHANGE + "B continues."})
    with client_for(model) as client:
        assert packet(client, 1, 2) == "A."
        for expected in ("B continues.", ""):
            assert client.post(URL + "/end", json={"post_msg_end_msg": final}).json() == {"src": expected}
    assert model.redecodes() == [(((1, 2),), ())]


def test_closed_speaker_does_not_include_later_audio_from_the_same_http_packet():
    primary = [DIRECT + SPK_CHANGE + "A", DIRECT + " continues",
               DIRECT + SPK_CHANGE + "B", DIRECT + " speaks", WAIT]
    model = AudioReplay(primary, {(1, 2): DIRECT + SPK_CHANGE + "A continues.",
                                  (3, 4, 5): DIRECT + SPK_CHANGE + "B speaks."})
    with client_for(model) as client:
        assert packet(client, 1, 2, 3, 4) == "A continues."
        assert packet(client, 5) == "B speaks."
    assert [clips[-1] for clips, _ in model.redecodes()] == [(1, 2), (3, 4, 5)]


def test_merged_five_second_wait_review_supplies_each_original_sample_once():
    primary = [DIRECT + "Intro.", *([WAIT] * 7), DIRECT + " Next."]
    reviewed = DIRECT + "Old ends." + SPK_CHANGE + "New"
    model = AudioReplay(primary, {
        (2, 3, 4, 5, 6): reviewed,
        (2, 3, 4, 5, 6, 7, 8): DIRECT + "Old ends." + SPK_CHANGE + "New.",
    })
    with client_for(model, wait_review=True) as client:
        assert packet(client, 1, 2, 3, 4, 5) == "Intro."
        assert packet(client, 6) == "Old ends."
        assert packet(client, 7) == ""
        assert packet(client, 8) == "New."
        assert packet(client, 9) == " Next."
    assert model.redecodes() == [(((2, 3, 4, 5, 6),), ()), (((2, 3, 4, 5, 6, 7, 8),), ())]
    assert model.calls[-1] == (((2, 3, 4, 5, 6), (7,), (8,), (9,)), (reviewed, WAIT, WAIT))


def test_disabled_returns_plain_text_immediately_and_does_not_run_a_review():
    primary = [DIRECT + "A." + SPK_CHANGE + "B", DIRECT + " continues", WAIT]
    model = AudioReplay(primary, {})
    with client_for(model, enabled=False) as client:
        assert [packet(client, i) for i in range(1, 4)] == ["A.B", " continues", ""]
    assert model.redecodes() == []
    assert model.calls[-1][1] == tuple(primary[:2])


def test_wait_review_places_entire_five_second_source_after_previous_speaker():
    primary = [DIRECT + SPK_CHANGE + "A", DIRECT + " speaks", *([WAIT] * 6)]
    reviewed = DIRECT + SPK_CHANGE + "B"
    model = AudioReplay(primary, {
        (3, 4, 5, 6, 7): reviewed,
        (1, 2): DIRECT + SPK_CHANGE + "A speaks.",
        (3, 4, 5, 6, 7, 8): DIRECT + SPK_CHANGE + "B.",
    })
    with client_for(model, wait_review=True, delay=9) as client:
        assert packet(client, 1, 2, 3, 4, 5, 6) == ""
        assert packet(client, 7) == "A speaks."
        assert packet(client, 8) == ""
        assert client.post(URL + "/end").json() == {"src": "B."}
    assert model.redecodes() == [(((3, 4, 5, 6, 7),), ()), (((1, 2),), ()), (((3, 4, 5, 6, 7, 8),), ())]


def test_later_continuation_in_packet_is_added_after_review_exactly_once():
    primary = [DIRECT + SPK_CHANGE + "Ready", WAIT, WAIT, DIRECT + " Okay.", WAIT]
    model = AudioReplay(primary, {(1, 2, 3): DIRECT + SPK_CHANGE + "Ready?"})
    with client_for(model) as client:
        assert packet(client, 1, 2, 3, 4) == "Ready? Okay."
        assert packet(client, 5) == ""
    assert model.redecodes() == [(((1, 2, 3),), ())]
