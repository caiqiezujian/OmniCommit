"""Verify the public transcript and the next model prompt after a repetition retry."""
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


def client_for(model, *, repetition_turns=None, **options):
    kwargs = {"repetition_turns": repetition_turns} if repetition_turns is not None else {}
    return TestClient(create_app(lambda: model, FourthStreamOptions(**options), **kwargs))


def packet(client, *audio_ids, meeting=MEETING):
    pcm = np.repeat(np.array(audio_ids, dtype="<i2"), 16000)
    response = client.post(meeting + "/chunks", content=pcm.tobytes(), headers={"Content-Type": "audio/pcm"})
    assert response.status_code == 200, response.text
    return response.json()["src"]


def last_turn(client):
    return client.get(MEETING + "/result").json()["turns"][-1]


DOUBLE = DIRECT + "我知道，我知道。"
TRIPLE = DIRECT + "我知道，我知道，我知道。"


def test_new_speaker_words_break_old_repeat_chain_even_when_review_returns_old_phrase():
    marked = DIRECT + SPK_CHANGE + "是的。"
    merged = DIRECT + SPK_CHANGE + "我知道。"
    model = RecordingBackend([KNOWN, KNOWN, marked, WAIT, merged, KNOWN, KNOWN, WAIT], [NOVEL])
    with client_for(model, protocol="speaker") as client:
        assert [packet(client, i) for i in range(1, 5)] == ["我知道", "我知道", "", ""]
        assert packet(client, 5) == SPK_CHANGE + "我知道。"
        assert "repetition" not in last_turn(client)
        assert packet(client, 6) == "我知道"
        assert model.calls[-1] == ("", (1, 2, 3, 6), prompt(KNOWN, KNOWN, merged))
        assert packet(client, 7) == "明天再说"
        assert [t["turn"] for t in last_turn(client)["repetition"]["matched_turns"]] == [5, 6, 7]
        assert packet(client, 8) == ""
    assert model.calls[-2:] == [(DIRECT, (7,), prompt()), ("", (7, 8), prompt(NOVEL))]


@pytest.mark.parametrize("trigger", ["new_speaker", "pause", "end"])
def test_early_speaker_release_does_not_restore_the_streak_broken_by_new_words(trigger):
    opening = DIRECT + SPK_CHANGE + "我有个问题。"
    next_speaker = DIRECT + SPK_CHANGE + "请说。"
    merged = DIRECT + SPK_CHANGE + "我知道。"
    replies = [KNOWN, KNOWN, opening, WAIT]
    if trigger == "new_speaker":
        replies.append(next_speaker)
    model = RecordingBackend([*replies, merged, KNOWN, KNOWN], [NOVEL])
    app = create_app(lambda: model, FourthStreamOptions(protocol="speaker"), speaker_delay_turns=3)
    with TestClient(app) as client:
        assert [packet(client, i) for i in range(1, 5)] == ["我知道", "我知道", "", ""]
        if trigger == "new_speaker":
            assert packet(client, 5) == SPK_CHANGE + "我知道。"
            assert client.post(MEETING + "/end").json() == {"src": SPK_CHANGE + "请说。"}
        else:
            response = client.post(MEETING + "/end", json={"post_msg_end_msg": trigger == "end"})
            assert response.json() == {"src": SPK_CHANGE + "我知道。"}
            if trigger == "pause":
                assert packet(client, 5) == "我知道"
                assert model.calls[-1] == ("", (1, 2, 3, 5), prompt(KNOWN, KNOWN, merged))
                assert packet(client, 6) == "明天再说"
                assert [t["turn"] for t in last_turn(client)["repetition"]["matched_turns"]] == [4, 5, 6]


@pytest.mark.parametrize("retry, src", [(KNOWN, ""), (NOVEL, "明天再说")])
def test_same_words_at_speaker_change_still_trigger_third_round_retry(retry, src):
    tagged = DIRECT + SPK_CHANGE + "我知道。"
    model = RecordingBackend([KNOWN, KNOWN, tagged, WAIT], [retry])
    with client_for(model, protocol="speaker") as client:
        assert [packet(client, i) for i in range(1, 4)] == ["我知道", "我知道", src]
        assert [t["turn"] for t in last_turn(client)["repetition"]["matched_turns"]] == [1, 2, 3]
        assert packet(client, 4) == ""
    committed = retry if src else WAIT
    assert model.calls[-2:] == [(DIRECT, (3,), prompt()), ("", (3, 4), prompt(committed))]


def test_speaker_review_counts_provisional_phrase_only_once():
    tagged = DIRECT + SPK_CHANGE + "我知道。"
    model = RecordingBackend([KNOWN, tagged, WAIT, tagged, KNOWN], [NOVEL])
    with client_for(model, protocol="speaker") as client:
        assert [packet(client, i) for i in range(1, 6)] == ["我知道", "", "", SPK_CHANGE + "我知道。", "明天再说"]
        assert [t["turn"] for t in last_turn(client)["repetition"]["matched_turns"]] == [1, 4, 5]
    assert model.calls[-2] == ("", (1, 2, 5), prompt(KNOWN, tagged))


@pytest.mark.parametrize("intervening, matches", [
    (NOVEL, [4, 5, 6]),
    (DIRECT + "。", [1, 4, 5]),
])
def test_only_new_words_in_a_delayed_span_interrupt_the_pre_switch_repeat_chain(intervening, matches):
    tagged = DIRECT + SPK_CHANGE + "我知道。"
    model = RecordingBackend([KNOWN, tagged, intervening, tagged, KNOWN, KNOWN], [NOVEL])
    with client_for(model, protocol="speaker") as client:
        assert [packet(client, i) for i in range(1, 5)] == ["我知道", "", "", SPK_CHANGE + "我知道。"]
        assert "repetition" not in last_turn(client)
        if matches[-1] == 6:
            assert packet(client, 5) == "我知道"
            assert "repetition" not in last_turn(client)
        assert packet(client, matches[-1]) == "明天再说"
        assert [r["turn"] for r in last_turn(client)["repetition"]["matched_turns"]] == matches


@pytest.mark.parametrize("protocol", ["explicit", "speaker"])
@pytest.mark.parametrize("retry, committed, status", [
    (NOVEL, NOVEL, "accepted"),
    (KNOWN, WAIT, "suppressed"),
])
@pytest.mark.parametrize("turns, matches, kept", [
    ([KNOWN, KNOWN, KNOWN], [1, 2, 3], [3]),
    ([KNOWN, WAIT, KNOWN, WAIT, WAIT, KNOWN], [1, 3, 6], [4, 5, 6]),
    ([KNOWN, DOUBLE, WAIT, KNOWN], [1, 2, 4], [3, 4]),
    ([KNOWN, WAIT, WAIT, WAIT, KNOWN, WAIT, KNOWN], [1, 5, 7], [6, 7]),
    ([KNOWN, DOUBLE, TRIPLE], [1, 2, 3], [3]),
    ([KNOWN, DOUBLE, WAIT, TRIPLE], [1, 2, 4], [3, 4]),
])
def test_repeat_counts_spoken_turns_and_commits_only_the_fresh_suffix(protocol, retry, committed, status,
                                                                    turns, matches, kept):
    model = RecordingBackend([*turns, WAIT], [retry])
    with client_for(model, protocol=protocol) as client:
        for i, raw in enumerate(turns[:-1], 1):
            assert packet(client, i) == ("" if raw == WAIT else raw.removeprefix(DIRECT))
        assert packet(client, len(turns)) == ("" if committed == WAIT else committed.removeprefix(DIRECT))
        info = last_turn(client)["repetition"]
        assert info["threshold"] == 3
        assert [item["turn"] for item in info["matched_turns"]] == matches
        assert info["retry_wait_turns"] == kept[:-1]
        assert info["current_turn"] == kept[-1]
        assert info["history_start_turn"] == kept[0]
        assert info["candidate"] == turns[-1].removeprefix(DIRECT)
        assert info["retry_text"] == retry.removeprefix(DIRECT) and info["status"] == status
        assert packet(client, len(turns) + 1) == ""
    waiting = [WAIT] * (len(kept) - 1)
    assert [prefix for prefix, _, _ in model.calls].count(DIRECT) == 1
    assert model.calls[-2:] == [
        (DIRECT, tuple(kept), prompt(*waiting)),
        ("", (*kept, len(turns) + 1), prompt(*waiting, committed)),
    ]


@pytest.mark.parametrize("retry", [
    KNOWN, DOUBLE, DIRECT + SPK_CHANGE + "我知道。", DIRECT,
    GenerationTruncated("vLLM", 64, 80, 64, 512),
])
def test_failed_or_still_repeating_retry_never_leaks_into_src_or_next_prompt(retry):
    model = RecordingBackend([KNOWN, DOUBLE, TRIPLE, WAIT], [retry])
    with client_for(model) as client:
        assert packet(client, 1, 2, 3) == "我知道我知道，我知道。"
        assert last_turn(client)["repetition"]["status"] != "accepted"
        assert packet(client, 4) == ""
    assert model.calls[-2:] == [(DIRECT, (3,), prompt()), ("", (3, 4), prompt(WAIT))]


def test_blocked_echo_survives_another_wait_and_new_transcript_starts_a_new_streak():
    model = RecordingBackend([KNOWN, DOUBLE, TRIPLE, WAIT, KNOWN, KNOWN], [KNOWN, NOVEL])
    with client_for(model) as client:
        assert packet(client, 1) == "我知道"
        assert packet(client, 2) == "我知道，我知道。"
        assert packet(client, 3, 4) == ""
        assert packet(client, 5) == "明天再说"
        assert last_turn(client)["repetition"]["kind"] == "continued_repeat"
        assert packet(client, 6) == "我知道"
    assert sum(prefix == DIRECT for prefix, _, _ in model.calls) == 2


@pytest.mark.usefixtures("unavailable_speaker_review")
def test_new_words_in_a_speaker_change_turn_restart_the_count():
    novel = DIRECT + "我知道，我知道，" + SPK_CHANGE + "但是时间变了。"
    retry = DIRECT + SPK_CHANGE + "明天再说"
    model = RecordingBackend([KNOWN, DOUBLE, novel, KNOWN, DOUBLE, KNOWN, WAIT], [retry])
    with client_for(model) as client:
        assert packet(client, 1, 2, 3) == "我知道我知道，我知道。我知道，我知道，"
        assert packet(client, 4, 5, 6) == SPK_CHANGE + "但是时间变了。我知道我知道，我知道。"
        assert [item["turn"] for item in last_turn(client)["repetition"]["matched_turns"]] == [4, 5, 6]
        assert packet(client, 7) == ""
        assert client.post(MEETING + "/end").json() == {"src": SPK_CHANGE + "明天再说"}
    assert [call for call in model.calls if call[0]] == [(DIRECT, (6,), prompt())]
    assert model.calls[-1] == ("", (6, 7), prompt(retry))


def test_punctuation_only_direct_is_returned_without_counting_or_breaking_matches():
    model = RecordingBackend([KNOWN, DOUBLE, DIRECT + "。", WAIT, TRIPLE], [NOVEL])
    with client_for(model) as client:
        assert [packet(client, i) for i in range(1, 6)] == [
            "我知道", "我知道，我知道。", "。", "", "明天再说",
        ]
        assert [item["turn"] for item in last_turn(client)["repetition"]["matched_turns"]] == [1, 2, 5]
    assert model.calls[-1] == (DIRECT, (4, 5), prompt(WAIT))


@pytest.mark.parametrize("text,midturn", [
    ("我知道", "我" + SPK_CHANGE + "知道"),
    ("Budget", "Bud" + SPK_CHANGE + "get"),
])
@pytest.mark.usefixtures("unavailable_speaker_review")
def test_leading_or_midturn_speaker_marker_preserves_visible_phrase_key_on_primary_and_retry(text, midturn):
    model = RecordingBackend([DIRECT + text, DIRECT + SPK_CHANGE + text, DIRECT + midturn, WAIT],
                             [DIRECT + midturn])
    with client_for(model, protocol="speaker") as client:
        assert [packet(client, i) for i in range(1, 4)] == [text, "", ""]
        info = last_turn(client)["repetition"]
        assert info["matched_turns"] == [
            {"turn": 1, "text": text}, {"turn": 2, "text": text}, {"turn": 3, "text": text},
        ]
        assert info["status"] == "suppressed" and info["reason"] == "still_repeated"
        assert packet(client, 4) == SPK_CHANGE + text
    assert model.calls[-2:] == [(DIRECT, (3,), prompt()), ("", (3, 4), prompt(WAIT))]


def test_unpunctuated_echo_counts_once_and_an_intervening_word_restarts_count():
    twice = DIRECT + "我知道我知道"
    thrice = DIRECT + "我知道我知道我知道"
    model = RecordingBackend([KNOWN, twice, DIRECT + "预算", KNOWN, twice, thrice], [NOVEL])
    with client_for(model) as client:
        assert [packet(client, i) for i in range(1, 7)] == [
            "我知道", "我知道我知道", "预算", "我知道", "我知道我知道", "明天再说",
        ]
        assert last_turn(client)["repetition"]["matched_turns"] == [
            {"turn": 4, "text": "我知道"}, {"turn": 5, "text": "我知道我知道"},
            {"turn": 6, "text": "我知道我知道我知道"},
        ]
    assert [call for call in model.calls if call[0]] == [(DIRECT, (6,), prompt())]


def test_english_repetition_ignores_lexical_case_and_punctuation_but_preserves_new_sentence():
    model = RecordingBackend(
        [DIRECT + "I know.", DIRECT + "I KNOW! I know.", WAIT, DIRECT + "I know, I KNOW."],
        [DIRECT + "I know the answer."],
    )
    with client_for(model) as client:
        assert packet(client, 1, 2, 3) == "I know.I KNOW! I know."
        assert packet(client, 4) == "I know the answer."
        assert last_turn(client)["repetition"]["matched_turns"] == [
            {"turn": 1, "text": "I know."}, {"turn": 2, "text": "I KNOW! I know."},
            {"turn": 4, "text": "I know, I KNOW."},
        ]
    assert model.calls[-1] == (DIRECT, (3, 4), prompt(WAIT))


@pytest.mark.parametrize("threshold", [2, 4])
def test_configurable_threshold_counts_each_nonempty_turn_once(threshold):
    model = RecordingBackend([KNOWN] + [TRIPLE] * (threshold - 1), [NOVEL])
    with client_for(model, repetition_turns=threshold) as client:
        for turn in range(1, threshold):
            assert packet(client, turn) == ("我知道" if turn == 1 else "我知道，我知道，我知道。")
        assert packet(client, threshold) == "明天再说"
        assert last_turn(client)["repetition"]["threshold"] == threshold


def test_cropped_turns_count_as_evidence_but_evicted_audio_is_never_reintroduced():
    model = RecordingBackend([KNOWN, KNOWN, KNOWN, WAIT], [NOVEL])
    with client_for(model, window_seconds=2, discard_seconds=2) as client:
        assert [packet(client, i) for i in range(1, 5)] == ["我知道", "我知道", "明天再说", ""]
    assert [ids for _, ids, _ in model.calls] == [(1,), (1, 2), (3,), (3,), (3, 4)]


def test_repeat_evidence_is_local_to_each_meeting():
    other = "/v1/meetings/other"
    model = RecordingBackend([KNOWN] * 4, [NOVEL])
    with client_for(model) as client:
        assert packet(client, 1) == "我知道"
        assert packet(client, 1, meeting=other) == "我知道"
        assert packet(client, 2) == "我知道"
        assert packet(client, 3) == "明天再说"


@pytest.mark.parametrize("word, reason", [("我知道", "already_committed"), ("Yes", "cross_turn_repetition")])
def test_repeated_wait_review_does_not_trigger_a_third_decode(word, reason):
    repeated = DIRECT + word
    model = RecordingBackend([repeated, repeated, WAIT, WAIT, repeated, NOVEL])
    with client_for(model, enable_recovery=True, recovery_wait_turns=2) as client:
        assert [packet(client, i) for i in range(1, 5)] == [word, word, "", ""]
        info = last_turn(client)["recovery"]
        assert (info["status"], info["reason"]) == ("rejected", reason)
        assert packet(client, 5) == "明天再说"
    assert [call[0] for call in model.calls] == [""] * 6
    assert model.calls[-2:] == [
        ("", (3, 4), prompt(WAIT)),
        ("", (1, 2, 3, 4, 5), prompt(repeated, repeated, WAIT, WAIT)),
    ]


def test_truncation_retry_returning_an_echo_does_not_trigger_a_third_decode():
    truncated = GenerationTruncated("vLLM", 64, 80, 64, 512)
    model = RecordingBackend([KNOWN, DOUBLE, truncated, TRIPLE, NOVEL])
    with client_for(model) as client:
        assert [packet(client, i) for i in range(1, 4)] == ["我知道", "我知道，我知道。", ""]
        assert last_turn(client)["repetition"]["retry_attempted"] is False
        assert packet(client, 4) == "明天再说"
    assert model.calls[-3:] == [
        ("", (1, 2, 3), prompt(KNOWN, DOUBLE)),
        ("", (2, 3), prompt(DOUBLE)),
        ("", (3, 4), prompt(WAIT)),
    ]
