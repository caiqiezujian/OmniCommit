"""Exercise speaker-boundary delivery through the public meeting endpoints."""
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.http_service import create_app
from fourth_asr.http_service import HTTPStreamSession, Meeting, PacketRequest
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.runtime.streaming import GenerationTruncated, ReplayBackend
from fourth_asr.service_session import FourthStreamOptions


STEP = 8000
BASE = "/v1/meetings/"
pytestmark = pytest.mark.usefixtures("unavailable_speaker_review")


@pytest.mark.parametrize("delay", [False, True])
def test_delivered_text_keeps_its_audio_range_across_wait_switch_and_flush(delay):
    import numpy as np
    stream = FourthStreamOptions(protocol="speaker", chunk_seconds=.5, enable_recovery=False)
    session = HTTPStreamSession(ReplayBackend([WAIT, DIRECT + "我来说。" + SPK_CHANGE + " Yes.", WAIT]), stream)
    meeting = Meeting("case", session, 0, speaker_delay_enabled=delay)
    transcript = []
    trace = PacketRequest("case", "chunks", None)
    try:
        for length, ending in [(STEP, False), (STEP, False), (STEP, False), (0, True)]:
            status, body = meeting.process(np.zeros(length, dtype=np.float32), ending, trace)
            assert status == 200
            assert "".join(p["text"] for p in meeting.delivered_segments) == body["text"]
            transcript.extend(meeting.delivered_segments)
    finally:
        session.close()
    assert [(p["text"], p["speaker_change"]) for p in transcript] == [("我来说。", False), (" Yes.", True)]
    assert all((p["start_seconds"], p["end_seconds"], p["ambiguous"]) == (0., 1., True) for p in transcript)


def client_for(replies, debug_dir=None, backend_class=ReplayBackend, **options):
    stream = FourthStreamOptions(protocol="speaker", chunk_seconds=.5, enable_recovery=False)
    return TestClient(create_app(lambda: backend_class(replies), stream,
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


def delayed_releases(root):
    return [row for row in journal(root, "events.jsonl")
            if row["事件"] == "换人延迟回包" and row.get("上次暂存来源包") is not None and row["本次返回正文"]]


@pytest.mark.parametrize("delay", [1, 2, 4])
@pytest.mark.parametrize("deadline_reply", [WAIT, DIRECT + " done"])
def test_leading_marker_waits_configured_audio_turns_then_emits_exactly_once(delay, deadline_reply):
    middle = [DIRECT + " more"] * (delay - 1)
    replies = [DIRECT + "First.", DIRECT + SPK_CHANGE + "Now", *middle, deadline_reply, DIRECT + " after"]
    with client_for(replies, speaker_delay_turns=delay, repetition_turns=10) as client:
        assert_src(packet(client, "deadline"), "First.")
        for _ in range(delay):
            assert_src(packet(client, "deadline"), "")
        continuation = " done" if deadline_reply != WAIT else ""
        assert_src(packet(client, "deadline"), "Now" + " more" * len(middle) + continuation)
        assert_src(packet(client, "deadline"), " after")
        assert_src(client.post(BASE + "deadline/end"), "")


def test_first_marked_turn_is_held_and_a_quick_third_speaker_releases_second_early():
    replies = [DIRECT + SPK_CHANGE + "a1", DIRECT + "a2",
               DIRECT + SPK_CHANGE + "b1", DIRECT + SPK_CHANGE + "c1", WAIT, WAIT]
    with client_for(replies) as client:
        for expected in ("", "", "a1a2", "b1", "", "c1"):
            assert_src(packet(client, "short-speakers"), expected)
        assert_src(client.post(BASE + "short-speakers/end"), "")


def test_disabled_delay_returns_plaintext_immediately_and_keeps_model_markers(tmp_path):
    opening = DIRECT + SPK_CHANGE + "A."
    mixed = DIRECT + " More." + SPK_CHANGE + " B."
    replies = [opening, mixed, DIRECT + SPK_CHANGE + " C.", WAIT]
    with client_for(replies, tmp_path, speaker_delay_enabled=False) as client:
        assert_src(packet(client, "disabled"), "A.")
        assert_src(packet(client, "disabled", 2 * STEP), " More. B. C.")
        assert_src(packet(client, "disabled"), "")
        assert_src(client.post(BASE + "disabled/end"), "")
    calls = [row for row in journal(tmp_path, "trace.jsonl") if row["event"] == "model_call"]
    assert [[msg["content"] for msg in call["messages"] if msg["role"] == "assistant"]
            for call in calls] == [replies[:i] for i in range(len(replies))]


def test_normalized_wait_counts_toward_deadline_and_keeps_exact_history(tmp_path):
    first = DIRECT + " Left  " + SPK_CHANGE + " right"
    following = DIRECT + SPK_CHANGE + " again " + SPK_CHANGE + " last"
    replies = [first, WAIT, DIRECT + SPK_CHANGE, following, DIRECT + " word.", WAIT]
    with client_for(replies, tmp_path) as client:
        assert_src(packet(client, "spaces"), " Left  ")
        assert_src(packet(client, "spaces"), "")
        # The empty marked DIRECT commits as the second WAIT.
        assert_src(packet(client, "spaces"), " right")
        result = client.get(BASE + "spaces/result").json()
        turn, = result["turns"]
        assert (turn["action"], turn["display_text"]) == ("WAIT", "")
        # The second switch ends the first marked span early in this same model reply.
        assert_src(packet(client, "spaces"), " again ")
        assert_src(packet(client, "spaces"), "")
        assert_src(packet(client, "spaces"), " last word.")
        assert_src(client.post(BASE + "spaces/end"), "")

    trace = journal(tmp_path, "trace.jsonl")
    calls = [row for row in trace if row["event"] == "model_call"]
    committed = [first, WAIT, WAIT, following, replies[4], WAIT]
    assert [[message["content"] for message in call["messages"] if message["role"] == "assistant"]
            for call in calls] == [committed[:i] for i in range(len(replies))]
    assert [row["raw_text"] for row in trace if row["event"] == "model_reply"] == replies
    delivery = {row["包"]: row for row in journal(tmp_path, "events.jsonl")
                if row["事件"] == "换人延迟回包"}
    assert delivery[1]["本次返回正文"] == " Left  "
    assert delivery[1]["本包结束后暂存"] == " right"
    assert delivery[3]["本次返回正文"] == " right"
    assert delivery[6]["本次返回正文"] == " last word."


@pytest.mark.parametrize("first_turns,wait_packets", [
    (1, [STEP, STEP]),          # Each WAIT arrives in a separate packet.
    (1, [2 * STEP]),            # Both WAITs arrive in one later packet.
    (2, [STEP]),                # The first WAIT shares the split packet.
    (3, [STEP // 2]),           # Both WAITs share the split packet. Release on the next response.
])
def test_two_audio_waits_release_held_text_across_packet_boundaries(tmp_path, first_turns, wait_packets):
    split = DIRECT + "Question?" + SPK_CHANGE + " Answer."
    replies = [split, WAIT, WAIT, DIRECT + " More."]
    with client_for(replies, tmp_path) as client:
        assert_src(packet(client, "counts", first_turns * STEP), "Question?")
        for samples in wait_packets[:-1]:
            assert_src(packet(client, "counts", samples), "")
        assert_src(packet(client, "counts", wait_packets[-1]), " Answer.")
        # Complete any partial turn buffered in the response that released the text.
        buffered = sum(wait_packets) % STEP
        assert_src(packet(client, "counts", STEP - buffered), " More.")
        assert_src(client.post(BASE + "counts/end"), "")

    calls = [row for row in journal(tmp_path, "trace.jsonl") if row["event"] == "model_call"]
    assert len(calls) == 4
    assert [message["content"] for message in calls[-1]["messages"]
            if message["role"] == "assistant"] == [split, WAIT, WAIT]
    released, = delayed_releases(tmp_path)
    assert released["触发释放轮"] == 3


def test_one_wait_then_direct_delivers_held_text_with_the_new_direct(tmp_path):
    split = DIRECT + "First." + SPK_CHANGE + " Second"
    next_split = DIRECT + " speaker." + SPK_CHANGE + " Third."
    with client_for([WAIT, split, WAIT, next_split, WAIT], tmp_path) as client:
        assert_src(packet(client, "one-wait", 2 * STEP), "First.")
        assert_src(packet(client, "one-wait"), "")
        # A sub-turn packet contributes no WAIT.
        assert_src(packet(client, "one-wait", STEP // 2), "")
        assert_src(packet(client, "one-wait", STEP // 2), " Second speaker.")
        # The newly held speaker starts its own WAIT count.
        assert_src(packet(client, "one-wait"), "")
        assert_src(client.post(BASE + "one-wait/end"), " Third.")

    released, ended = delayed_releases(tmp_path)
    assert released["触发释放轮"] == 4
    assert ended["释放原因"] == "收尾"


def test_processed_gap_turn_advances_the_delivery_clock(tmp_path):
    class CappedReplay(ReplayBackend):
        def generate(self, messages, audios):
            reply = super().generate(messages, audios)
            if reply["text"] is None:
                raise GenerationTruncated("vLLM", 8, 60, 8, 4096)
            return reply

    split = DIRECT + "Question?" + SPK_CHANGE + " Answer."
    # The initial decode and its retry both hit the cap in turn 3.
    with client_for([split, WAIT, None, None, WAIT], tmp_path, CappedReplay) as client:
        assert_src(packet(client, "gap"), "Question?")
        assert_src(packet(client, "gap", 2 * STEP), " Answer.")
        partial = client.get(BASE + "gap/result").json()
        assert partial["status"] == "partial"
        assert [turn["action"] for turn in partial["turns"]] == ["WAIT", None]
        assert_src(packet(client, "gap"), "")
        assert_src(client.post(BASE + "gap/end"), "")

    released, = delayed_releases(tmp_path)
    assert released["触发释放轮"] == 3


def test_leading_change_releases_previous_text_and_counts_two_new_waits(tmp_path):
    first = DIRECT + "A." + SPK_CHANGE + " B."
    next_person = DIRECT + SPK_CHANGE + " C."
    replies = [first, WAIT, next_person, WAIT, WAIT]
    with client_for(replies, tmp_path) as client:
        assert_src(packet(client, "boundary"), "A.")
        assert_src(packet(client, "boundary"), "")
        assert_src(packet(client, "boundary"), " B.")
        assert_src(packet(client, "boundary"), "")
        assert_src(packet(client, "boundary"), " C.")
        assert_src(client.post(BASE + "boundary/end"), "")

    calls = [row for row in journal(tmp_path, "trace.jsonl") if row["event"] == "model_call"]
    assert len(calls) == len(replies)
    assert [msg["content"] for msg in calls[-1]["messages"] if msg["role"] == "assistant"] == replies[:-1]
    releases = delayed_releases(tmp_path)
    assert [(row["包"], row["本次返回正文"]) for row in releases] == [
        (3, " B."), (5, " C.")]


def test_multiple_switches_remain_in_order_across_packets_and_meetings():
    replies = [DIRECT + SPK_CHANGE + "Hello.", WAIT,
               DIRECT + SPK_CHANGE + " One." + SPK_CHANGE + " Two.", DIRECT + " Three.",
               DIRECT + "Other.", DIRECT + SPK_CHANGE + " Four.", WAIT, WAIT]
    with client_for(replies) as client:
        assert_src(packet(client, "A", 4 * STEP), "Hello.")
        assert_src(packet(client, "B"), "Other.")
        assert_src(client.post(BASE + "B/end"), "")
        assert_src(packet(client, "A"), " One.")
        assert_src(packet(client, "A"), " Two. Three.")
        assert_src(packet(client, "A"), " Four.")
        assert_src(client.post(BASE + "A/end"), "")


@pytest.mark.parametrize("final", [False, True])
def test_end_drains_several_pending_speaker_spans_once(final):
    signal = {"post_msg_end_msg": final}
    with client_for([DIRECT + "A" + SPK_CHANGE + " B" + SPK_CHANGE + " C"]) as client:
        assert_src(packet(client, "end-many"), "A")
        assert_src(client.post(BASE + "end-many/end", json=signal), " B C")
        assert_src(client.post(BASE + "end-many/end", json=signal), "")


def test_buffer_only_packet_can_deliver_a_completed_speaker_without_creating_a_wait():
    first = DIRECT + "A" + SPK_CHANGE + " B" + SPK_CHANGE + " C"
    with client_for([first, WAIT, DIRECT + " continued"]) as client:
        assert_src(packet(client, "buffered"), "A")
        assert_src(packet(client, "buffered", STEP // 2), " B")
        assert_src(packet(client, "buffered", STEP // 2), "")
        assert_src(packet(client, "buffered"), " C continued")
        assert_src(client.post(BASE + "buffered/end"), "")


def test_two_turn_packets_release_russian_opening_with_next_direct(tmp_path):
    question = DIRECT + "有怎样的意义？"
    opening = DIRECT + SPK_CHANGE + "Вы знаете, "
    with client_for([question, opening, DIRECT + "если говорить ", WAIT], tmp_path) as client:
        assert_src(packet(client, "meeting", 2 * STEP), "有怎样的意义？")
        result = client.get(BASE + "meeting/result").json()
        assert result["text"] == "有怎样的意义？"
        assert result["turns"][1]["text"] == opening
        assert_src(packet(client, "meeting", 2 * STEP), "Вы знаете, если говорить ")
    calls = [row for row in journal(tmp_path, "trace.jsonl") if row["event"] == "model_call"]
    assert len(calls) == 4
    assert [msg["content"] for msg in calls[2]["messages"] if msg["role"] == "assistant"] == [question, opening]


@pytest.mark.parametrize("with_tail", [False, True])
def test_end_drains_deferred_body_and_final_audio_once(tmp_path, with_tail):
    replies = [DIRECT + SPK_CHANGE + "Opening.", DIRECT + " Next." + SPK_CHANGE + " Held."]
    if with_tail:
        replies.append(DIRECT + " Tail." + SPK_CHANGE + " End.")
    with client_for(replies, tmp_path) as client:
        assert_src(packet(client, "flush"), "")
        assert_src(packet(client, "flush"), "Opening. Next.")
        if with_tail:
            assert_src(packet(client, "flush", STEP // 2), "")
        expected = " Held."
        if with_tail:
            expected += " Tail. End."
        assert_src(client.post(BASE + "flush/end"), expected)
        assert_src(client.post(BASE + "flush/end"), "")

    trace = journal(tmp_path, "trace.jsonl")
    assert sum(row["event"] == "model_call" for row in trace) == len(replies)
