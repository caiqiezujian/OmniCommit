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
def test_deadline_replaces_reviewed_turns_with_merged_audio_and_accepted_reply(at_deadline, tmp_path):
    primary = [DIRECT + "Intro.", DIRECT + SPK_CHANGE + "I'll", DIRECT + " go", at_deadline, DIRECT + " Bye."]
    aggregate = DIRECT + SPK_CHANGE + "I'll go now."
    model = AudioReplay(primary, {(2, 3, 4): aggregate})
    with client_for(model, debug_dir=tmp_path) as client:
        assert packet(client, 1, 2) == "Intro."
        assert packet(client, 3) == ""
        assert packet(client, 4) == "I'll go now."
        assert client.get(URL + "/result").json()["turns"][-1]["text"] == aggregate
        assert packet(client, 5) == " Bye."
    assert model.redecodes() == [(((1,), (2, 3, 4)), (primary[0],))]
    assert all(clips[-1] != (4,) for clips, _ in model.calls)
    assert model.calls[-1] == (((1,), (2, 3, 4), (5,)), (primary[0], aggregate))
    journal, = tmp_path.rglob("events.jsonl")
    rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    review, = [r for r in rows if r["事件"] == "说话人合并复核"]
    assert review["原逐轮正文"] == "I'll go"
    assert review["采用正文"] == "I'll go now."
    assert review["复核音频_s"] == [1., 4.]


@pytest.mark.parametrize("candidate, next_words", [
    ("Hello, ", "ich bin Anna Schneider und komme aus Deutschland."),
    ("HELLO! Ich bin Anna Schneider.", " Und ich komme aus Deutschland."),
])
def test_accepted_german_review_is_the_history_seen_by_the_following_audio(tmp_path, candidate, next_words):
    opening = DIRECT + SPK_CHANGE + "Hello, "
    name = DIRECT + "ich bin Anna Schneider"
    primary = [DIRECT + "Intro.", opening, WAIT, name, WAIT, DIRECT + next_words]
    review_reply = DIRECT + SPK_CHANGE + candidate
    model = AudioReplay(primary, {(2, 3, 4): review_reply})
    with client_for(model, debug_dir=tmp_path) as client:
        assert [packet(client, i) for i in (1, 2, 3)] == ["Intro.", "", ""]
        delivered = packet(client, 4)
        assert delivered == candidate
        result = client.get(URL + "/result").json()
        assert result["text"] == delivered
        assert packet(client, 5) == ""
        continuation = packet(client, 6)
        assert continuation == next_words
        assert (delivered + continuation).count("Anna Schneider") == 1
        assert client.post(URL + "/end").json() == {"src": ""}
    assert model.calls[-2] == (((1,), (2, 3, 4), (5,)), (primary[0], review_reply))
    assert model.calls[-1] == (((1,), (2, 3, 4), (5,), (6,)), (primary[0], review_reply, WAIT))
    journal, = tmp_path.rglob("events.jsonl")
    events = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    review, = [event for event in events if event["事件"] == "说话人合并复核"]
    assert review["复核候选"] == review_reply
    assert review["原逐轮正文"] == "Hello, "
    assert (review["状态"], review["采用正文"]) == ("采用复核正文", candidate)


def test_wait_from_clean_merged_speaker_is_committed_and_skips_the_extra_single_second():
    intro, opening = DIRECT + "Intro.", DIRECT + SPK_CHANGE + "Hello, "
    model = AudioReplay([intro, opening, WAIT, DIRECT + "Unwanted.", DIRECT + "Next."], {(2, 3, 4): WAIT})
    with client_for(model) as client:
        assert [packet(client, i) for i in range(1, 6)] == ["Intro.", "", "", "", "Next."]
        assert client.post(URL + "/end").json() == {"src": ""}
    assert model.redecodes() == [(((1,), (2, 3, 4)), (intro,))]
    assert all(clips[-1] != (4,) for clips, _ in model.calls)
    assert model.calls[-1] == (((1,), (2, 3, 4), (5,)), (intro, WAIT))


def test_next_packet_decodes_against_the_german_sentence_actually_delivered():
    intro = DIRECT + "Please introduce yourself."
    opening = DIRECT + SPK_CHANGE + "Hallo zusammen, "
    name = DIRECT + "ich bin Anna Schneider"
    suffix = " und komme aus Deutschland. "
    sentence = "Hallo zusammen, ich bin Anna Schneider" + suffix
    merged_reply = DIRECT + SPK_CHANGE + sentence
    following = "Ich bin Optik-Ingenieurin."
    prefix_clips, prefix_replies = ((1,), (2,)), (intro, WAIT)
    merged_clip = (3, 4, 5)

    class HistoryReplay(AudioReplay):
        def generate(self, messages, audios):
            reply = super().generate(messages, audios)
            clips, history = self.calls[-1]
            if clips[-1] == (6,):
                if clips[:-1] == prefix_clips + (merged_clip,) and history == prefix_replies + (merged_reply,):
                    return {"text": WAIT}
                if clips[:-1] == prefix_clips + ((3,), (4,), (5,)) and history == prefix_replies + (opening, name, WAIT):
                    return {"text": DIRECT + suffix}
                pytest.fail(f"Unexpected prompt after German introduction: {clips!r} {history!r}")
            return reply

    model = HistoryReplay([intro, WAIT, opening, name, WAIT, WAIT, DIRECT + following], {merged_clip: merged_reply})
    with client_for(model) as client:
        assert packet(client, 1, 2) == "Please introduce yourself."
        assert packet(client, 3) == ""
        assert packet(client, 4) == ""
        accepted = packet(client, 5)
        assert accepted == sentence
        next_packet = packet(client, 6, 7)
        assert next_packet == following
        assert (accepted + next_packet).count("und komme aus Deutschland.") == 1
    assert model.calls[-3:] == [
        (prefix_clips + (merged_clip,), prefix_replies),
        (prefix_clips + (merged_clip, (6,)), prefix_replies + (merged_reply,)),
        (prefix_clips + (merged_clip, (6,), (7,)), prefix_replies + (merged_reply, WAIT)),
    ]
    assert [clips[-1] for clips, _ in model.calls] == [(1,), (2,), (3,), (4,), merged_clip, (6,), (7,)]


def test_unexpected_review_boundary_runs_single_second_once_without_repeating_same_merge():
    primary = [DIRECT + "Intro.", DIRECT + SPK_CHANGE + "B", DIRECT + " says",
               DIRECT + " hello.", DIRECT + " Next."]
    candidate = DIRECT + SPK_CHANGE + "B says" + SPK_CHANGE + "Other voice."
    model = AudioReplay(primary, {(2, 3, 4): candidate})
    with client_for(model) as client:
        assert [packet(client, i) for i in range(1, 6)] == ["Intro.", "", "", "B says hello.", " Next."]
    assert [clips[-1] for clips, _ in model.calls] == [(1,), (2,), (3,), (2, 3, 4), (4,), (5,)]
    assert model.calls[-1][1] == tuple(primary[:4])


def test_immediate_next_speaker_reuses_single_round_and_starts_the_next_clock():
    primary = [DIRECT + SPK_CHANGE + "A", DIRECT + SPK_CHANGE + "B",
               DIRECT + SPK_CHANGE + "C", DIRECT + " continues", WAIT]
    model = AudioReplay(primary, {(3, 4, 5): DIRECT + SPK_CHANGE + "C continues."})
    with client_for(model) as client:
        assert [packet(client, i) for i in range(1, 6)] == ["", "A", "B", "", "C continues."]
    assert model.redecodes() == [(((1,), (2,), (3, 4, 5)), tuple(primary[:2]))]


def test_switch_mid_start_and_mid_end_includes_both_shared_seconds_and_only_releases_middle_words():
    primary = [DIRECT + "Intro.", DIRECT + "A ends." + SPK_CHANGE + "I",
               DIRECT + " agree." + SPK_CHANGE + "C starts", WAIT, DIRECT + " now", DIRECT + " Next."]
    b_review = DIRECT + "A ends." + SPK_CHANGE + "I agree!" + SPK_CHANGE + "C starts"
    c_review = b_review + " now."
    model = AudioReplay(primary, {
        (2, 3): b_review,
        (2, 3, 4, 5): c_review,
    })
    with client_for(model) as client:
        assert [packet(client, i) for i in range(1, 6)] == ["Intro.", "A ends.", "I agree!", "", "C starts now."]
        assert packet(client, 6) == " Next."
    assert model.redecodes() == [
        (((1,), (2, 3)), (primary[0],)),
        (((1,), (2, 3, 4, 5)), (primary[0],)),
    ]
    assert model.calls[-1] == (((1,), (2, 3, 4, 5), (6,)), (primary[0], c_review))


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
    finished_a = DIRECT + SPK_CHANGE + "A continues."
    model = AudioReplay(primary, {
        (1, 2, 3): finished_a + SPK_CHANGE + "B",
        (1, 2): finished_a, (3, 4, 5): DIRECT + SPK_CHANGE + "B speaks.",
    })
    with client_for(model) as client:
        assert packet(client, 1, 2, 3, 4) == "A continues."
        assert packet(client, 5) == "B speaks."
    assert [clips[-1] for clips, _ in model.redecodes()] == [(1, 2, 3), (1, 2), (3, 4, 5)]
    assert model.calls[-1] == (((1, 2), (3, 4, 5)), (finished_a,))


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
    assert model.calls[-1] == (((2, 3, 4, 5, 6, 7, 8), (9,)), (DIRECT + "Old ends." + SPK_CHANGE + "New.",))


def test_disabled_returns_plain_text_immediately_and_does_not_run_a_review():
    primary = [DIRECT + "A." + SPK_CHANGE + "B", DIRECT + " continues", WAIT]
    model = AudioReplay(primary, {})
    with client_for(model, enabled=False) as client:
        assert [packet(client, i) for i in range(1, 4)] == ["A.B", " continues", ""]
    assert model.redecodes() == []
    assert model.calls[-1][1] == tuple(primary[:2])


def test_speaker_review_larger_than_window_falls_back_to_single_turn_decoding():
    primary = [DIRECT + SPK_CHANGE + "First", WAIT, DIRECT + " speaker.", DIRECT + " Next."]
    model = AudioReplay(primary, {})
    with client_for(model, window_seconds=2, discard_seconds=1) as client:
        assert [packet(client, i) for i in range(1, 5)] == ["", "", "First speaker.", " Next."]
        assert client.post(URL + "/end").json() == {"src": ""}
    assert [clips[-1] for clips, _ in model.calls] == [(1,), (2,), (3,), (4,)]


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
    assert model.calls[-2] == (((1, 2, 3), (4,)), (DIRECT + SPK_CHANGE + "Ready?",))
