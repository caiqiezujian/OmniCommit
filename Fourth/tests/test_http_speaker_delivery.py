"""Exercise delayed speaker delivery through the public meeting endpoints."""
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.http_service import HTTPStreamSession, create_app
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.runtime.streaming import ReplayBackend
from fourth_asr.service_session import FourthStreamOptions


STEP = 8000
BASE = "/v1/meetings/"


def client_for(replies, debug_dir=None, **options):
    stream = FourthStreamOptions(protocol="speaker", chunk_seconds=.5, enable_recovery=False)
    return TestClient(create_app(lambda: ReplayBackend(replies), stream,
                                 debug_dir=debug_dir, event_log_mode="detailed", **options))


def packet(client, key, samples=STEP):
    return client.post(BASE + key + "/chunks", content=bytes(2 * samples),
                       headers={"Content-Type": "audio/pcm"})


def assert_src(response, expected):
    assert response.status_code == 200, response.text
    assert response.json() == {"src": expected}


def journal(root, name):
    path, = root.rglob(name)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def script_reviews(monkeypatch):
    """Keep independent model scripts for normal chunks and speaker-window decodes."""
    def install(*answers):
        scripted = iter(answers)
        calls = []

        def review(self, history, audio):
            calls.append(len(audio))
            answer = next(scripted)
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(HTTPStreamSession, "review_speaker_audio", review)
        return calls

    return install


@pytest.mark.parametrize("delay", [1, 2, 4])
@pytest.mark.parametrize("merged", [WAIT, DIRECT + SPK_CHANGE + "Final."])
def test_leading_marker_waits_configured_audio_turns_then_emits_merge_once(delay, merged, script_reviews):
    calls = script_reviews(merged)
    ordinary = [DIRECT + "First.", DIRECT + SPK_CHANGE + "Draft.", *[DIRECT + f" probe {i}" for i in range(delay - 1)],
                DIRECT + " Next.", WAIT]
    with client_for(ordinary, speaker_delay_turns=delay) as client:
        assert_src(packet(client, "deadline"), "First.")
        for _ in range(delay):
            assert_src(packet(client, "deadline"), "")
        assert_src(packet(client, "deadline"), "" if merged == WAIT else SPK_CHANGE + "Final.")
        assert_src(packet(client, "deadline"), (SPK_CHANGE if merged == WAIT else "") + " Next.")
        assert_src(client.post(BASE + "deadline/end"), "")
    assert calls == [(delay + 1) * STEP]


def test_spaces_on_both_sides_of_a_leading_marker_travel_with_the_final_text(script_reviews):
    script_reviews(DIRECT + SPK_CHANGE + " revised")
    with client_for([DIRECT + "  " + SPK_CHANGE + " draft", WAIT]) as client:
        assert_src(packet(client, "leading-space"), "")
        assert_src(packet(client, "leading-space"), "")
        assert_src(packet(client, "leading-space"), "  " + SPK_CHANGE + " revised")
        assert_src(client.post(BASE + "leading-space/end"), "")


def test_quick_speaker_switch_closes_the_previous_audio_without_shipping_probe_words(script_reviews):
    calls = script_reviews(DIRECT + SPK_CHANGE + "First.", DIRECT + SPK_CHANGE + "Second.",
                           DIRECT + SPK_CHANGE + "Third.")
    ordinary = [DIRECT + SPK_CHANGE + "probe A", DIRECT + SPK_CHANGE + "probe B",
                DIRECT + SPK_CHANGE + "probe C", WAIT]
    with client_for(ordinary) as client:
        for expected in ("", SPK_CHANGE + "First.", SPK_CHANGE + "Second.", "", SPK_CHANGE + "Third."):
            assert_src(packet(client, "short-speakers"), expected)
        assert_src(client.post(BASE + "short-speakers/end"), "")
    assert calls == [STEP, STEP, 3 * STEP]


def test_disabled_delay_returns_markers_immediately_and_keeps_model_history(tmp_path):
    opening = DIRECT + SPK_CHANGE + "A."
    mixed = DIRECT + " More." + SPK_CHANGE + " B."
    replies = [opening, mixed, DIRECT + SPK_CHANGE + " C.", WAIT]
    with client_for(replies, tmp_path, speaker_delay_enabled=False) as client:
        assert_src(packet(client, "disabled"), SPK_CHANGE + "A.")
        assert_src(packet(client, "disabled", 2 * STEP), " More." + SPK_CHANGE + " B." + SPK_CHANGE + " C.")
        assert_src(packet(client, "disabled"), "")
        assert_src(client.post(BASE + "disabled/end"), "")
    calls = [row for row in journal(tmp_path, "trace.jsonl") if row["event"] == "model_call"]
    assert [[msg["content"] for msg in call["messages"] if msg["role"] == "assistant"]
            for call in calls] == [replies[:i] for i in range(len(replies))]


@pytest.mark.parametrize("first_turns,wait_packets", [
    (1, [STEP, STEP]),
    (1, [2 * STEP]),
    (2, [STEP]),
    (3, [STEP // 2]),
])
def test_ready_text_crosses_packet_boundaries_without_double_emission(first_turns, wait_packets, script_reviews):
    split = DIRECT + "Question?" + SPK_CHANGE + " draft"
    review = DIRECT + "Question?" + SPK_CHANGE + " Answer."
    calls = script_reviews(review)
    with client_for([split, WAIT, DIRECT + " More."]) as client:
        assert_src(packet(client, "counts", first_turns * STEP), "Question?")
        for samples in wait_packets[:-1]:
            assert_src(packet(client, "counts", samples), "")
        assert_src(packet(client, "counts", wait_packets[-1]), SPK_CHANGE + " Answer.")
        buffered = sum(wait_packets) % STEP
        assert_src(packet(client, "counts", STEP - buffered), " More.")
        assert_src(client.post(BASE + "counts/end"), "")
    assert calls == [3 * STEP]


@pytest.mark.parametrize("final", [False, True])
def test_review_failure_at_end_never_flushes_the_probe(final, script_reviews):
    calls = script_reviews(RuntimeError("review failed"))
    with client_for([DIRECT + "before" + SPK_CHANGE + " draft", DIRECT + " draft tail"]) as client:
        assert_src(packet(client, "failed-close", 2 * STEP), "before")
        assert_src(client.post(BASE + "failed-close/end", json={"post_msg_end_msg": final}), "")
        assert_src(client.post(BASE + "failed-close/end"), "")
    assert calls == [2 * STEP]


@pytest.mark.parametrize("final", [False, True])
def test_end_reviews_available_audio_once_without_waiting_for_missing_chunks(script_reviews, final):
    calls = script_reviews(DIRECT + SPK_CHANGE + "Final.")
    with client_for([DIRECT + SPK_CHANGE + "draft", DIRECT + " discarded"]) as client:
        assert_src(packet(client, "flush", 2 * STEP), "")
        assert_src(client.post(BASE + "flush/end", json={"post_msg_end_msg": final}), SPK_CHANGE + "Final.")
        assert_src(client.post(BASE + "flush/end", json={"post_msg_end_msg": final}), "")
    assert calls == [2 * STEP]


def test_meetings_do_not_share_pending_speaker_audio(script_reviews):
    calls = script_reviews(DIRECT + SPK_CHANGE + "A final.")
    with client_for([DIRECT + SPK_CHANGE + "A draft", DIRECT + "B now.", WAIT]) as client:
        assert_src(packet(client, "A"), "")
        assert_src(packet(client, "B"), "B now.")
        assert_src(client.post(BASE + "B/end"), "")
        assert_src(packet(client, "A"), "")
        assert_src(packet(client, "A"), SPK_CHANGE + "A final.")
    assert calls == [3 * STEP]


@pytest.mark.parametrize("end_meeting", [False, True])
def test_multiple_speakers_in_one_chunk_are_reviewed_and_delivered_in_order(script_reviews, end_meeting):
    before = "A."
    first = DIRECT + before + SPK_CHANGE + "B draft." + SPK_CHANGE + "C draft."
    b_review = DIRECT + before + SPK_CHANGE + "B final." + SPK_CHANGE + "C revised."
    c_review = DIRECT + before + SPK_CHANGE + "B final." + SPK_CHANGE + "C final."
    calls = script_reviews(b_review, c_review)
    with client_for([first]) as client:
        assert_src(packet(client, "three"), before)
        if end_meeting:
            assert_src(client.post(BASE + "three/end"), SPK_CHANGE + "B final." + SPK_CHANGE + "C final.")
        else:
            # Buffered audio has not reached a complete chunk, but the ready B result can go out.
            assert_src(packet(client, "three", STEP // 2), SPK_CHANGE + "B final.")
        assert calls[:1] == [STEP]
        if end_meeting:
            assert calls == [STEP, STEP]
            assert_src(client.post(BASE + "three/end"), "")


@pytest.mark.parametrize("end_meeting", [False, True])
def test_end_reviews_a_partial_chunk_at_its_real_sample_count(script_reviews, end_meeting):
    calls = script_reviews(DIRECT + SPK_CHANGE + "Review including tail.")
    with client_for([DIRECT + SPK_CHANGE + "Draft.", DIRECT + " tail probe."]) as client:
        assert_src(packet(client, "partial"), "")
        assert_src(packet(client, "partial", STEP // 2), "")
        assert_src(client.post(BASE + "partial/end", json={"post_msg_end_msg": end_meeting}),
                   SPK_CHANGE + "Review including tail.")
        assert_src(client.post(BASE + "partial/end"), "")
    assert calls == [STEP + STEP // 2]
