"""HTTP regressions for speaker re-decoding from the last delivered DIRECT."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from omnicommit_asr.http_service import create_app
from omnicommit_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from omnicommit_asr.runtime.streaming import SAMPLE_RATE
from omnicommit_asr.service_session import ASRStreamOptions


DRAFT = SPK_CHANGE + "你好。"
FINAL = SPK_CHANGE + "안녕하세요. 저는 김민수입니다."


class Recorder:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def generate(self, messages, audios):
        history = [m["content"] for m in messages if m["role"] == "assistant"]
        self.calls.append((history, tuple(audios)))
        return {"text": next(self.replies)}


def replay(replies, expected, durations=None):
    backend = Recorder(replies)
    options = ASRStreamOptions(protocol="speaker", enable_recovery=True)
    durations = durations or [1] * len(expected)
    assert len(durations) == len(expected)
    waves = []
    with TestClient(create_app(lambda: backend, options)) as client:
        for number, (seconds, src) in enumerate(zip(durations, expected), 1):
            # Distinct, nonconstant samples catch reordering, overlap and padding.
            samples = (100 * number + np.arange(round(seconds * SAMPLE_RATE)) % 97).astype("<i2")
            response = client.post("/v1/meetings/short/chunks", content=samples.tobytes(),
                                   headers={"Content-Type": "audio/pcm"})
            assert response.status_code == 200, response.text
            assert response.json()["src"] == src
            waves.append(samples.astype(np.float32) / 32768.)
    assert len(backend.calls) == len(replies)
    return backend.calls, waves


def check_call(call, replies, *expected_waves):
    history, waves = call
    assert history == replies
    assert len(waves) == len(expected_waves)
    for actual, expected in zip(waves, expected_waves):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("waits", [[], [.25], [1] * 4], ids=["none", "short", "four"])
@pytest.mark.parametrize("probe", [DIRECT + "我是金民秀。", WAIT], ids=["immediate", "deferred"])
def test_leading_switch_keeps_one_direct_and_merges_uncommitted_audio(waits, probe):
    # The probe WAIT belongs to the speaker flow, even after four earlier WAITs.
    replies = [DIRECT + "之前的话。", DIRECT + "请介绍一下。"] + [WAIT] * len(waits)
    replies += [DIRECT + DRAFT, probe, DIRECT + FINAL, WAIT]
    pending = waits + ([1, 1] if probe == WAIT else [1])
    expected = ["之前的话。", "请介绍一下。"] + [""] * len(pending) + [FINAL, ""]
    calls, waves = replay(replies, expected, [1, 1, *pending, 1, 1])
    merged = np.concatenate(waves[2:-1])
    check_call(calls[-2], [replies[1]], waves[1], merged)
    check_call(calls[-1], [replies[1], DIRECT + FINAL], waves[1], merged, waves[-1])


@pytest.mark.parametrize("wait_count", [0, 2])
def test_no_previous_direct_uses_all_unsent_audio_without_wait_replies(wait_count):
    replies = [WAIT] * wait_count + [DIRECT + DRAFT, WAIT, DIRECT + FINAL, WAIT]
    calls, waves = replay(replies, [""] * (wait_count + 2) + [FINAL, ""])
    merged = np.concatenate(waves[:-1])
    check_call(calls[-2], [], merged)
    check_call(calls[-1], [DIRECT + FINAL], merged, waves[-1])


def test_mid_packet_switch_keeps_only_sent_opening_as_last_direct():
    opening = "您怎么看？" + SPK_CHANGE + "请介绍一下。"
    replies = [DIRECT + "旧话题。", WAIT, DIRECT + opening + DRAFT, WAIT, DIRECT + FINAL, WAIT]
    calls, waves = replay(replies, ["旧话题。", "", opening, "", FINAL, ""])
    merged = np.concatenate(waves[3:5])
    check_call(calls[-2], [DIRECT + opening], waves[2], merged)
    check_call(calls[-1], [DIRECT + opening, DIRECT + FINAL], waves[2], merged, waves[5])


@pytest.mark.parametrize("durations", [
    [8] * 5 + [4, 5, 4, 8, 1, 1],  # Rotation on the 53-61s speaker draft discards the 49-53s WAIT.
    [8] * 5 + [8, 1, 8, 4, 1, 1, 1],  # Rotation on the 57-61s WAIT discards the 49-57s DIRECT.
])
def test_rotation_before_or_on_switch_keeps_pending_audio_and_last_direct(durations):
    old = [str(i) for i in range(len(durations) - 5)]
    anchor = DIRECT + "请说。"
    replies = [DIRECT + word for word in old] + [anchor, WAIT, DIRECT + DRAFT, DIRECT + "继续。", DIRECT + FINAL, WAIT]
    calls, waves = replay(replies, [*old, "请说。", "", "", FINAL, ""], durations)
    merged = np.concatenate(waves[-4:-1])
    check_call(calls[-2], [anchor], waves[-5], merged)
    check_call(calls[-1], [anchor, DIRECT + FINAL], waves[-5], merged, waves[-1])


@pytest.mark.parametrize("waits,probe_seconds", [([4], 8), ([2, 2], 6)])
def test_preceding_wait_outside_the_24s_audio_item_is_preserved_once(waits, probe_seconds):
    replies = [DIRECT + "旧话题。", DIRECT + "请说。"] + [WAIT] * len(waits)
    replies += [DIRECT + DRAFT, WAIT, DIRECT + FINAL, WAIT]
    expected = ["旧话题。", "请说。"] + [""] * (len(waits) + 2) + [FINAL, ""]
    calls, waves = replay(replies, expected, [1, 1, *waits, 8, probe_seconds, 8, 1])
    # Only the earliest WAIT must stay separate. A later WAIT fits the merge.
    merged = np.concatenate(waves[3:-1])
    check_call(calls[-2], [replies[1], WAIT], waves[1], waves[2], merged)
    check_call(calls[-1], [replies[1], WAIT, DIRECT + FINAL], waves[1], waves[2], merged, waves[-1])


def test_failed_redecode_keeps_original_context_and_delivers_probe_once():
    replies = [DIRECT + "旧话题。", DIRECT + "请说。", WAIT, DIRECT + DRAFT, DIRECT + "我是金民秀。", WAIT, WAIT]
    calls, waves = replay(replies, ["旧话题。", "请说。", "", "", DRAFT + "我是金民秀。", ""])
    check_call(calls[-2], [replies[1]], waves[1], np.concatenate(waves[2:5]))
    check_call(calls[-1], replies[:5], *waves)


@pytest.mark.parametrize("sliding", [False, True], ids=["initial", "sliding"])
def test_five_second_review_that_finds_a_speaker_uses_its_window_once(sliding):
    # A successful independent WAIT review has already replaced the older history.
    replies = [DIRECT + "前文。"] + [WAIT] * 5 + ([WAIT] if sliding else [])
    replies += [DIRECT + DRAFT, DIRECT + "我是金民秀。", DIRECT + FINAL, WAIT]
    calls, waves = replay(replies, ["前文。"] + [""] * (5 + int(sliding)) + [FINAL, ""])
    check_call(calls[6], [], np.concatenate(waves[1:6]))
    reviewed = np.concatenate(waves[-7:-2])
    check_call(calls[-4], [], reviewed)
    check_call(calls[-3], [DIRECT + DRAFT], reviewed, waves[-2])
    merged = np.concatenate([reviewed, waves[-2]])
    check_call(calls[-2], [], merged)
    check_call(calls[-1], [DIRECT + FINAL], merged, waves[-1])
