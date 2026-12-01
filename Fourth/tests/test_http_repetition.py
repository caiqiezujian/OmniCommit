"""Verify the public transcript and the next model prompt after a repetition retry."""
import base64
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


MEETING = "/v1/meetings/repetition"
KNOWN = DIRECT + "我知道"
NOVEL = DIRECT + "明天再说"


class RecordingBackend:
    def __init__(self, primary, forced=()):
        self.primary = iter(primary)
        self.forced = iter(forced)
        self.calls = []

    def record(self, messages, audios, prefix, replies):
        # Each waveform's first sample identifies its original second even after a window cut.
        audio_ids = tuple(round(float(a[0]) * 32768) for a in audios)
        context = tuple(m["content"] for m in messages[1:])
        self.calls.append((prefix, audio_ids, context))
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return {"text": reply}

    def generate(self, messages, audios):
        return self.record(messages, audios, "", self.primary)

    def generate_with_prefix(self, messages, audios, prefix):
        return self.record(messages, audios, prefix, self.forced)


def prompt(*replies):
    return tuple(item for reply in replies for item in ("<audio>", reply)) + ("<audio>",)


def client_for(model, **options):
    return TestClient(create_app(lambda: model, FourthStreamOptions(**options)))


def packet(client, *audio_ids, silence=None):
    pcm = np.repeat(np.array(audio_ids, dtype="<i2"), 16000)
    if silence is None:
        response = client.post(MEETING + "/chunks", content=pcm.tobytes(), headers={"Content-Type": "audio/pcm"})
    else:
        floated = pcm.astype("<f4") / 32768
        response = client.post(MEETING + "/chunks", json={
            "data": base64.b64encode(floated.tobytes()).decode("ascii"), "tail_silence": silence})
    assert response.status_code == 200, response.text
    return response.json()["src"]


@pytest.mark.parametrize("protocol", ["speaker", "explicit"])
def test_third_identical_turn_redecodes_same_audio_and_commits_rewritten_history(protocol):
    opening = DIRECT + "首先"
    model = RecordingBackend([opening, KNOWN, KNOWN, KNOWN, WAIT], [NOVEL])
    with client_for(model, protocol=protocol) as client:
        assert [packet(client, i) for i in range(1, 5)] == ["首先", "我知道", "我知道", "明天再说"]
        result = client.get(MEETING + "/result").json()
        assert result["heard_seconds"] == 4 and result["turns"][0]["turn"] == 4
        assert result["turns"][0]["repetition"]["rewritten_turns"] == [2, 3]
        assert packet(client, 5) == ""

    assert len(model.calls) == 6
    assert model.calls[-3:] == [
        ("", (1, 2, 3, 4), prompt(opening, KNOWN, KNOWN)),
        (DIRECT, (1, 2, 3, 4), prompt(opening, WAIT, WAIT)),
        ("", (1, 2, 3, 4, 5), prompt(opening, WAIT, WAIT, NOVEL)),
    ]


@pytest.mark.parametrize("retry,expected,history", [
    (NOVEL, "明天再说", NOVEL),
    (KNOWN, "", WAIT),
    (DIRECT + "我知道，我知道。", "", WAIT),
    (DIRECT + SPK_CHANGE + "我知道。", "", WAIT),
    (DIRECT, "", WAIT),
    (GenerationTruncated("vLLM", 64, 80, 64, 512), "", WAIT),
])
def test_second_turn_internal_echo_is_hidden_until_one_retry_completes(retry, expected, history):
    model = RecordingBackend([KNOWN, DIRECT + "我知道，我知道，我知道。", WAIT], [retry])
    with client_for(model) as client:
        assert packet(client, 1) == "我知道"
        assert packet(client, 2) == expected
        result = client.get(MEETING + "/result").json()
        assert result["heard_seconds"] == 2
        assert result["turns"][0]["repetition"]["rewritten_turns"] == [1]
        assert packet(client, 3) == ""
    assert model.calls == [
        ("", (1,), prompt()),
        ("", (1, 2), prompt(KNOWN)),
        (DIRECT, (1, 2), prompt(WAIT)),
        ("", (1, 2, 3), prompt(WAIT, history)),
    ]


def test_different_speaker_wait_and_novel_words_break_a_repeat_streak():
    raw = [KNOWN, KNOWN, DIRECT + SPK_CHANGE + "我知道", WAIT, KNOWN,
           DIRECT + "我知道，我知道，但是时间变了。"]
    model = RecordingBackend(raw)
    with client_for(model) as client:
        assert packet(client, 1, 2, 3, 4, 5, 6) == "我知道我知道我知道我知道我知道，我知道，但是时间变了。"
    assert len(model.calls) == 6
    assert all(not prefix for prefix, _, _ in model.calls)


def test_cropped_turns_are_never_reintroduced_as_retry_audio():
    model = RecordingBackend([KNOWN, KNOWN, KNOWN, WAIT])
    with client_for(model, window_seconds=2, discard_seconds=2) as client:
        for i in range(1, 5):
            packet(client, i)
    assert [ids for _, ids, _ in model.calls] == [(1,), (1, 2), (3,), (3, 4)]


def test_regular_wait_recovery_still_performs_only_one_decode_on_its_trigger_turn():
    model = RecordingBackend([KNOWN, WAIT, WAIT, WAIT], [NOVEL])
    with client_for(model, enable_recovery=True, recovery_wait_turns=2) as client:
        assert [packet(client, i) for i in range(1, 6)] == ["我知道", "", "", "明天再说", ""]
    assert len(model.calls) == 5
    assert model.calls[3] == (DIRECT, (1, 2, 3, 4), ("<audio>", KNOWN, "<audio>", "<audio>", "<audio>"))


def test_suppressed_echo_does_not_leak_on_next_turn_or_activate_wait_recovery():
    again = DIRECT + "我知道，我知道，我知道。"
    model = RecordingBackend([KNOWN, again, KNOWN, NOVEL], [KNOWN, KNOWN])
    with client_for(model, enable_recovery=True, recovery_wait_turns=1) as client:
        assert [packet(client, i) for i in range(1, 5)] == ["我知道", "", "", "明天再说"]
    assert model.calls[-3:] == [
        ("", (1, 2, 3), prompt(WAIT, WAIT)),
        (DIRECT, (1, 2, 3), prompt(WAIT, WAIT)),
        ("", (1, 2, 3, 4), prompt(WAIT, WAIT, WAIT)),
    ]


def test_truncation_retry_returning_an_echo_does_not_trigger_a_third_decode():
    truncated = GenerationTruncated("vLLM", 64, 80, 64, 512)
    again = DIRECT + "我知道，我知道，我知道。"
    opening = DIRECT + "首先"
    model = RecordingBackend([opening, KNOWN, truncated, again, NOVEL])
    with client_for(model) as client:
        assert [packet(client, i) for i in range(1, 5)] == ["首先", "我知道", "", "明天再说"]
    assert model.calls[-3:] == [
        ("", (1, 2, 3), prompt(opening, KNOWN)),
        ("", (2, 3), prompt(KNOWN)),
        ("", (2, 3, 4), prompt(WAIT, WAIT)),
    ]


def test_packet_final_punctuation_edit_keeps_rewritten_model_replies_as_wait():
    old = KNOWN + "。"
    model = RecordingBackend([old, old, old, WAIT], [KNOWN])
    app = create_app(lambda: model, FourthStreamOptions(), packet_period_to_comma=True,
                     packet_period_remove_threshold_ms=100, packet_period_threshold_ms=150)
    with TestClient(app) as client:
        assert packet(client, 1, 2, 3, silence=.13) == "我知道。我知道，"
        assert packet(client, 4) == ""
    assert model.calls[-1] == ("", (1, 2, 3, 4), prompt(WAIT, WAIT, WAIT))
