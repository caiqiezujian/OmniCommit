"""Exercise the HTTP WAIT review through real packet, result and end requests."""
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.http_service import HTTPStreamSession, create_app
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.runtime.streaming import GenerationTruncated
from fourth_asr.service_session import FourthStreamOptions


URL = "/v1/meetings/review"
pytestmark = pytest.mark.usefixtures("unavailable_speaker_review")


class Backend:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []
        self.audio_calls = []

    def generate(self, messages, audios):
        ids = [round(float(audio[0]) * 32768) for audio in audios]
        self.calls.append((ids, [(m["role"], m["content"]) for m in messages]))
        self.audio_calls.append(tuple(audios))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return {"text": reply}

    def generate_with_prefix(self, messages, audios, prefix):
        pytest.fail(f"WAIT review sent a forced prefix {prefix!r}")


def client_for(backend, threshold=5, *, speaker_delay_enabled=True, **window):
    options = FourthStreamOptions(enable_recovery=True, recovery_wait_turns=threshold, **window)
    return TestClient(create_app(lambda: backend, options, speaker_delay_enabled=speaker_delay_enabled))


def packet(client, *turns):
    pcm = np.repeat(np.array(turns, dtype="<i2"), 16000)
    response = client.post(URL + "/chunks", content=pcm.tobytes(), headers={"Content-Type": "audio/pcm"})
    assert response.status_code == 200, response.text
    return response.json()["src"]


def latest(client):
    return client.get(URL + "/result").json()["turns"][-1]


def assert_context(call, turns, prior_replies, system):
    messages = [system]
    for reply in prior_replies:
        messages.extend([("user", "<audio>"), ("assistant", reply)])
    messages.append(("user", "<audio>"))
    assert call == (list(turns), messages)


@pytest.mark.parametrize("following, expected", [
    ([DIRECT + " on."], [" on."]),
    ([WAIT, WAIT], ["", ""]),
    ([], []),
])
def test_accepted_fifth_wait_commits_to_full_history_and_returns_immediately(following, expected):
    first = DIRECT + "First."
    reviewed = DIRECT + " Reviewed."
    backend = Backend([first, *([WAIT] * 5), reviewed, *following, DIRECT + " Next."])
    with client_for(backend) as client:
        assert packet(client, 1, 2, 3, 4, 5, 6) == "First. Reviewed."
        turn = latest(client)
        assert (turn["turn"], turn["action"], turn["text"]) == (6, "DIRECT", reviewed)
        assert (turn["recovery"]["mode"], turn["recovery"]["status"]) == ("wait_review", "accepted")
        for i, src in enumerate(expected, 7):
            assert packet(client, i) == src
        assert client.post(URL + "/end").json() == {"src": ""}
        assert packet(client, 7 + len(following)) == " Next."

    assert len(backend.calls) == 8 + len(following)
    system = backend.calls[0][1][0]
    assert system[0] == "system"
    assert_context(backend.calls[5], range(1, 7), [first] + [WAIT] * 4, system)
    assert_context(backend.calls[6], range(2, 7), [WAIT] * 4, system)
    assert_context(backend.calls[7], range(1, 8), [first] + [WAIT] * 4 + [reviewed], system)


@pytest.mark.parametrize("candidate,status", [
    (WAIT, "wait"),
    (DIRECT, "rejected"),
    (DIRECT + "First.", "rejected"),
    ("<malformed>", "rejected"),
    (GenerationTruncated("test", 8, 12, 8, 20), "truncated"),
])
def test_unsuccessful_review_runs_once_until_a_new_commit(candidate, status):
    first = DIRECT + "First."
    next_text = DIRECT + "Next."
    # Corrected empty DIRECT and five more natural WAITs cannot rearm a used episode.
    backend = Backend([first, WAIT, WAIT, candidate, DIRECT, *([WAIT] * 5), next_text, WAIT, WAIT, WAIT])
    with client_for(backend, threshold=2) as client:
        assert packet(client, 1, 2, 3) == "First."
        row = latest(client)
        assert row["text"] == WAIT and row["recovery"]["status"] == status
        assert packet(client, 4, 5, 6, 7, 8, 9) == ""
        assert all("recovery" not in row for row in client.get(URL + "/result").json()["turns"])
        assert packet(client, 10) == "Next."
        assert packet(client, 11, 12) == ""
        assert latest(client)["recovery"]["status"] == "wait"
    system = backend.calls[0][1][0]
    assert_context(backend.calls[3], [2, 3], [WAIT], system)
    assert_context(backend.calls[4], [1, 2, 3, 4], [first, WAIT, WAIT], system)
    assert_context(backend.calls[-1], [11, 12], [WAIT], system)
    assert len(backend.calls) == 14


@pytest.mark.parametrize("mode,error", [
    ("merged_audio", RuntimeError("temporary engine failure")),
    ("per_turn", TimeoutError("temporary engine timeout")),
])
def test_review_engine_failure_retries_after_five_new_waits(mode, error):
    reviewed = DIRECT + "Recovered."
    backend = Backend([DIRECT + "Start.", *([WAIT] * 5), error, *([WAIT] * 5), reviewed, WAIT])
    with client_for(backend, recovery_mode=mode) as client:
        assert packet(client, 1, 2, 3, 4, 5, 6) == "Start."
        failed_review = latest(client)["recovery"]
        assert (failed_review["status"], failed_review["recount_from_turn"]) == ("error", 7)
        assert packet(client, 7, 8, 9, 10) == ""
        assert len(backend.calls) == 11
        assert packet(client, 11) == "Recovered."
        retry = latest(client)["recovery"]
        assert (retry["status"], retry["start_turn"], retry["end_turn"]) == ("accepted", 7, 11)
        assert packet(client, 12) == ""
    assert len(backend.calls) == 14
    for call, first in [(6, 2), (12, 7)]:
        pcm = np.concatenate(backend.audio_calls[call])
        np.testing.assert_array_equal(pcm, np.repeat(np.arange(first, first + 5), 16000) / 32768)


def test_identical_initial_window_consumes_the_episode_without_a_second_decode():
    backend = Backend([WAIT] * 7 + [DIRECT + "Ready.", WAIT, WAIT, WAIT])
    with client_for(backend, threshold=2) as client:
        assert packet(client, 1, 2) == ""
        assert latest(client)["recovery"]["status"] == "skipped_identical"
        assert packet(client, 3, 4, 5, 6, 7) == ""
        assert all("recovery" not in row for row in client.get(URL + "/result").json()["turns"])
        assert packet(client, 8, 9, 10) == "Ready."
        assert latest(client)["recovery"]["status"] == "wait"
    assert [ids[-1] for ids, _ in backend.calls] == [*range(1, 11), 10]
    assert_context(backend.calls[-1], [9, 10], [WAIT], backend.calls[0][1][0])


def test_review_and_later_direct_in_same_packet_return_in_order():
    first, review, after, next_text = (DIRECT + text for text in ("A", " B", " C", " D"))
    backend = Backend([first, WAIT, WAIT, review, after, WAIT, next_text])
    with client_for(backend, threshold=2) as client:
        assert packet(client, 1, 2, 3, 4) == "A B C"
        assert packet(client, 5) == ""
        assert packet(client, 6) == " D"
        assert client.post(URL + "/end").json() == {"src": ""}
    assert_context(backend.calls[-1], range(1, 7), [first, WAIT, review, after, WAIT], backend.calls[0][1][0])


def test_review_then_wait_then_packet_leading_speaker_change_deliver_separately():
    reviewed = DIRECT + "请核对记录。"
    changed = DIRECT + SPK_CHANGE + "我来核对。"
    backend = Backend([DIRECT + "开始。", *([WAIT] * 5), reviewed, WAIT, changed, WAIT, WAIT])
    with client_for(backend, recovery_mode="merged_audio") as client:
        assert packet(client, 482) == "开始。"
        for number in range(483, 487):
            assert packet(client, number) == ""
        assert packet(client, 487) == "请核对记录。"
        assert packet(client, 488) == ""
        assert packet(client, 489) == ""
        assert latest(client)["transcript_parts"] == [{"text": "我来核对。", "speaker_change": True}]
        assert packet(client, 490) == ""
        assert packet(client, 491) == SPK_CHANGE + "我来核对。"
        assert client.post(URL + "/end").json() == {"src": ""}
    assert_context(backend.calls[-1], [483, 488, 489, 490, 491],
                   [reviewed, WAIT, changed, WAIT], backend.calls[0][1][0])


@pytest.mark.parametrize("following, expected", [
    ([DIRECT + " 继续。", WAIT], ["", SPK_CHANGE + "换我。 继续。"]),
    ([WAIT, DIRECT + "结束。"], ["", SPK_CHANGE + "换我。结束。"]),
    ([WAIT, WAIT], ["", SPK_CHANGE + "换我。"]),
    ([DIRECT + SPK_CHANGE + "第三人", WAIT, WAIT], [SPK_CHANGE + "换我。", "", SPK_CHANGE + "第三人"]),
])
def test_speaker_switch_inside_accepted_review_splits_src_and_preserves_model_history(following, expected):
    reviewed = DIRECT + "说完了。" + SPK_CHANGE + "换我。"
    backend = Backend([DIRECT + "开始。", *([WAIT] * 5), reviewed, *following])
    with client_for(backend, recovery_mode="merged_audio") as client:
        assert packet(client, 1, 2, 3, 4, 5) == "开始。"
        assert packet(client, 6) == "说完了。"
        assert latest(client)["text"] == reviewed
        for number, src in enumerate(expected, 7):
            assert packet(client, number) == src
        assert client.post(URL + "/end").json() == {"src": ""}
    assert_context(backend.calls[7], [2, 7], [reviewed], backend.calls[0][1][0])


@pytest.mark.parametrize("enabled", [True, False])
def test_first_commit_with_leading_marker_in_merged_review(enabled):
    reviewed = DIRECT + SPK_CHANGE + "One."
    backend = Backend([*([WAIT] * 5), reviewed, WAIT, DIRECT + " More."])
    with client_for(backend, recovery_mode="merged_audio", speaker_delay_enabled=enabled) as client:
        assert packet(client, 1, 2, 3, 4) == ""
        assert packet(client, 5) == ("" if enabled else SPK_CHANGE + "One.")
        assert latest(client)["text"] == reviewed
        assert packet(client, 6) == ""
        assert packet(client, 7) == (SPK_CHANGE + "One. More." if enabled else " More.")
        assert client.post(URL + "/end").json() == {"src": ""}
    assert_context(backend.calls[5], [1], [], backend.calls[0][1][0])
    assert_context(backend.calls[6], [1, 6], [reviewed], backend.calls[0][1][0])


def test_review_spans_window_cut_without_extending_the_next_primary_window():
    heard = DIRECT + "Heard."
    backend = Backend([DIRECT + "Old.", WAIT, WAIT, WAIT, heard, DIRECT + " More."])
    with client_for(backend, threshold=3, window_seconds=3, discard_seconds=3) as client:
        assert packet(client, 1, 2, 3, 4) == "Old.Heard."
        assert latest(client)["recovery"]["status"] == "accepted"
        assert packet(client, 5) == " More."
    system = backend.calls[0][1][0]
    assert_context(backend.calls[3], [4], [], system)
    assert_context(backend.calls[4], [2, 3, 4], [WAIT, WAIT], system)
    assert_context(backend.calls[5], [4, 5], [heard], system)


def test_merged_review_uses_five_original_chunks_and_extends_that_prompt_on_next_request():
    first, reviewed, following = (DIRECT + text for text in ("First.", " Found", " it."))
    backend = Backend([first, *([WAIT] * 5), reviewed, following])
    with client_for(backend, recovery_mode="merged_audio") as client:
        assert packet(client, 1, 2, 3, 4, 5, 6) == "First. Found"
        row = latest(client)
        assert row["turn"] == 6 and row["text"] == reviewed
        assert (row["start_seconds"], row["end_seconds"]) == (5, 6)
        assert (row["window_start_seconds"], row["retained_audio_seconds"]) == (1, 5)
        assert row["recovery"]["input_mode"] == "merged_audio"
        assert row["recovery"]["status"] == "accepted"
        assert packet(client, 7) == " it."
    system = backend.calls[0][1][0]
    assert_context(backend.calls[6], [2], [], system)
    assert_context(backend.calls[7], [2, 7], [reviewed], system)
    (review_pcm,) = backend.audio_calls[6]
    original = np.concatenate([call[-1] for call in backend.audio_calls[1:6]])
    np.testing.assert_array_equal(review_pcm, original)
    np.testing.assert_array_equal(backend.audio_calls[7][0], review_pcm)


def test_merged_wait_at_session_start_is_reviewed_once_until_real_direct():
    direct = DIRECT + "Hello"
    backend = Backend([WAIT, WAIT, WAIT, WAIT, WAIT, WAIT, direct, WAIT, WAIT, WAIT])
    with client_for(backend, threshold=2, recovery_mode="merged_audio") as client:
        assert packet(client, 1, 2) == ""
        assert latest(client)["recovery"]["status"] == "wait"
        assert packet(client, 3, 4, 5) == ""
        assert all("recovery" not in row for row in client.get(URL + "/result").json()["turns"])
        assert packet(client, 6) == "Hello"
        assert packet(client, 7, 8) == ""
        assert latest(client)["recovery"]["status"] == "wait"
    system = backend.calls[0][1][0]
    assert len(backend.calls) == 10
    assert_context(backend.calls[2], [1], [], system)
    assert_context(backend.calls[3], [1, 3], [WAIT], system)
    assert_context(backend.calls[-1], [7], [], system)
    np.testing.assert_array_equal(backend.audio_calls[3][0], np.concatenate([
        backend.audio_calls[0][-1], backend.audio_calls[1][-1]]))


@pytest.mark.parametrize("candidate,status", [
    (DIRECT + "Old.", "rejected"),
    (GenerationTruncated("test", 8, 12, 8, 20), "truncated"),
])
def test_failed_merged_review_keeps_primary_prompt(candidate, status):
    first = DIRECT + "Old."
    backend = Backend([first, WAIT, WAIT, candidate, WAIT])
    with client_for(backend, threshold=2, recovery_mode="merged_audio") as client:
        assert packet(client, 1, 2, 3) == "Old."
        assert latest(client)["recovery"]["status"] == status
        assert packet(client, 4) == ""
    assert_context(backend.calls[-1], range(1, 5), [first, WAIT, WAIT], backend.calls[0][1][0])


def test_merged_review_crosses_a_window_cut_and_later_expires_as_one_audio_item():
    heard = DIRECT + " Heard"
    backend = Backend([DIRECT + "Old", DIRECT + " text", WAIT, WAIT, WAIT, heard, WAIT, WAIT])
    with client_for(backend, threshold=3, recovery_mode="merged_audio",
                    window_seconds=4, discard_seconds=4) as client:
        assert packet(client, 1, 2, 3, 4, 5) == "Old text Heard"
        reviewed = latest(client)
        assert (reviewed["window_start_seconds"], reviewed["end_seconds"]) == (2, 5)
        assert packet(client, 6) == ""
        assert packet(client, 7) == ""
        assert latest(client)["window_start_seconds"] == 6
    system = backend.calls[0][1][0]
    assert_context(backend.calls[4], [5], [], system)
    assert_context(backend.calls[5], [3], [], system)
    np.testing.assert_array_equal(backend.audio_calls[5][0],
                                  np.concatenate([call[-1] for call in backend.audio_calls[2:5]]))
    assert_context(backend.calls[6], [3, 6], [heard], system)
    assert_context(backend.calls[7], [7], [], system)


def test_merged_review_omits_pause_padding_from_middle_and_end_of_source_audio():
    # A pause can flush a sub-500 ms PCM turn. The streaming prompt pads it for
    # decoding, but the real recording and its serving clock have no such gap.
    source = [np.full(size, value, np.float32)
              for size, value in [(16000, .1), (3200, .2), (16000, .3), (4800, .4)]]
    backend = Backend([DIRECT + "Start", WAIT, WAIT, WAIT, WAIT, DIRECT + "Next"])
    options = FourthStreamOptions(enable_recovery=True, recovery_wait_turns=3, recovery_mode="merged_audio")
    session = HTTPStreamSession(backend, options)
    for wave in source:
        result = session.step(wave, final_chunk=len(wave) < 16000)
    assert result["turn"] == 4 and result["recovery"]["status"] == "wait"
    assert (result["start_seconds"], result["end_seconds"]) == pytest.approx((2.2, 2.5))
    assert (result["window_start_seconds"], result["retained_audio_seconds"]) == pytest.approx((1, 1.5))
    session.step(source[0])
    for call in (backend.audio_calls[4], backend.audio_calls[5]):
        np.testing.assert_array_equal(call[0], np.concatenate(source[1:]))
