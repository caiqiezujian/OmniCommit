"""Exercise the HTTP handoff after the engine discards an unfinished repeating candidate."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnicommit_asr.http_service import create_app
from omnicommit_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from omnicommit_asr.runtime.streaming import GenerationTruncated
from omnicommit_asr.service_session import ASRStreamOptions


URL = "/v1/meetings/guard"
CONTINUATION = "对，现在好了吗？"


def stopped(max_new_tokens):
    return {"text": WAIT, "early_stop": {
        "unit": "对，", "repeats": 10, "threshold": 10, "generated_tokens": 20,
        "max_new_tokens": max_new_tokens, "candidate_text": "对，" * 10, "engine_finish_reason": None,
    }}


class ScriptedBackend:
    def __init__(self, primary, forced=()):
        self.primary = iter(primary)
        self.forced = iter(forced)
        self.calls = []

    def record(self, messages, audios, prefix, reply):
        seconds = [round(float(wave[0]) * 32768) for wave in audios]
        history = [message["content"] for message in messages if message["role"] == "assistant"]
        self.calls.append((prefix, seconds, history))
        if isinstance(reply, Exception):
            raise reply
        return {"text": reply} if isinstance(reply, str) else reply

    def generate(self, messages, audios):
        return self.record(messages, audios, "", next(self.primary))

    def generate_with_prefix(self, messages, audios, prefix):
        return self.record(messages, audios, prefix, next(self.forced))


def send(client, *seconds, url=URL):
    pcm = np.repeat(np.array(seconds, dtype="<i2"), 16000)
    reply = client.post(url + "/chunks", content=pcm.tobytes(), headers={"content-type": "audio/pcm"})
    assert reply.status_code == 200, reply.text
    return reply.json()


def journal_turns(directory):
    path, = directory.rglob("events.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [row for row in rows if row["事件"] == "逐轮"]


def last_turn(client):
    return client.get(URL + "/result").json()["turns"][-1]


def test_stopped_primary_keeps_audio_and_does_not_count_as_a_model_wait(tmp_path):
    model = ScriptedBackend([stopped(128), DIRECT + CONTINUATION, WAIT, WAIT])
    options = ASRStreamOptions(enable_recovery=True, recovery_wait_seconds=1)
    with TestClient(create_app(lambda: model, options, debug_dir=tmp_path)) as client:
        assert send(client, 1) == {"src": ""}
        assert send(client, 2) == {"src": CONTINUATION}
        assert send(client, 3) == {"src": ""}
    assert model.calls == [
        ("", [1], []), ("", [1, 2], [WAIT]), ("", [1, 2, 3], [WAIT, DIRECT + CONTINUATION]),
        ("", [3], []),
    ]
    stopped_turn, continuation, normal_wait = journal_turns(tmp_path)
    assert stopped_turn["动作"] == "WAIT"
    logged = stopped_turn["本轮输出拦截"]
    assert logged["修改前"] == "对，" * 10 and logged["修改后"] == WAIT
    assert logged["本轮提交正文"] == "" and logged["生成中提前停止"]
    assert (logged["连续次数"], logged["触发阈值"], logged["已生成token"], logged["上限token"]) == (10, 10, 20, 128)
    assert "本轮输出拦截" not in continuation
    assert normal_wait["连续WAIT轮数"] == 1 and "本轮输出拦截" not in normal_wait
    assert "连续WAIT复核" not in stopped_turn and normal_wait["连续WAIT复核"]["状态"] == "wait"


@pytest.mark.parametrize("candidate,reason", [
    (stopped(128), "generation_loop"),
    (DIRECT + "我们说" + "，".join(["对的把"] * 10), "generation_loop"),
    (DIRECT + "Thank you.", "exact_thank_you"),
])
def test_fifth_wait_review_suppression_preserves_full_history(tmp_path, candidate, reason):
    first = DIRECT + "我知道，OK。"
    model = ScriptedBackend([first, *([WAIT] * 5), candidate, DIRECT + CONTINUATION])
    with TestClient(create_app(lambda: model, ASRStreamOptions(enable_recovery=True),
                               debug_dir=tmp_path)) as client:
        assert send(client, 1) == {"src": "我知道，OK。"}
        for packet in range(2, 6):
            assert send(client, packet) == {"src": ""}
        assert send(client, 6) == {"src": ""}
        result = client.get(URL + "/result").json()
        turn, = result["turns"]
        assert (turn["turn"], turn["action"], turn["display_text"], result["heard_seconds"]) == (6, "WAIT", "", 6)
        assert turn["recovery"]["reason"] == turn["output_guard"]["reason"] == reason
        assert send(client, 7) == {"src": CONTINUATION}
    assert len(model.calls) == 8
    assert model.calls[-2:] == [
        ("", [2], []),
        ("", list(range(1, 8)), [first] + [WAIT] * 5),
    ]
    rows = journal_turns(tmp_path)
    assert rows[5]["连续WAIT轮数"] == 5 and rows[5]["连续WAIT复核"]["复核音频_s"] == [1., 6.]
    assert rows[5]["新增音频_s"] == [5., 6.]
    decision = rows[5]["本轮输出拦截"]
    assert decision["修改前"] and decision["修改后"] == WAIT and decision["本轮提交正文"] == ""


def test_guard_inside_cross_turn_retry_never_leaks_or_decodes_a_third_time(tmp_path):
    old = DIRECT + "我知道"
    four_copies = "，".join(["我知道"] * 4)
    model = ScriptedBackend([old, DIRECT + four_copies, old, DIRECT + "接下来"], [stopped(64)])
    with TestClient(create_app(lambda: model, ASRStreamOptions(), debug_dir=tmp_path)) as client:
        assert send(client, 1) == {"src": "我知道"}
        assert send(client, 2) == {"src": four_copies}
        assert send(client, 3) == {"src": ""}
        assert send(client, 4) == {"src": "接下来"}
    assert len(model.calls) == 5
    assert model.calls[-2] == (DIRECT, [3], [])
    assert model.calls[-1] == ("", [1, 2, 3, 4], [old, DIRECT + four_copies, WAIT])
    third = journal_turns(tmp_path)[2]
    assert third["动作"] == "WAIT" and "本轮输出拦截" in third
    assert third["重复处理"]["阈值_正文轮数"] == 3
    assert third["重复处理"]["本轮提交正文"] == ""


@pytest.mark.parametrize("candidate,reason", [
    ("我说过" + "，".join(["对的把"] * 10), "generation_loop"),
    ("我说过" + "对的把" * 10, "generation_loop"),
    ("我先可能" + "先" * 10, "generation_loop"),
    ("a different preamble." + " We agree." * 10, "generation_loop"),
    ("  Thank you.  ", "exact_thank_you"),
    (SPK_CHANGE + "Thank you.", "exact_thank_you"),
])
def test_completed_candidate_is_intercepted_once_before_public_commit(tmp_path, candidate, reason):
    first = DIRECT + "已经确认。"
    model = ScriptedBackend([first, DIRECT + candidate, DIRECT + "下一项"])
    with TestClient(create_app(lambda: model, ASRStreamOptions(), debug_dir=tmp_path)) as client:
        assert send(client, 1) == {"src": "已经确认。"}
        assert send(client, 2) == {"src": ""}
        turn = last_turn(client)
        assert turn["action"] == "WAIT" and turn["text"] == WAIT
        assert turn["output_guard"]["reason"] == reason
        assert send(client, 3) == {"src": "下一项"}
    assert model.calls == [
        ("", [1], []), ("", [1, 2], [first]), ("", [1, 2, 3], [first, WAIT]),
    ]
    logged = journal_turns(tmp_path)[1]["本轮输出拦截"]
    assert candidate.strip().removeprefix(SPK_CHANGE) in logged["修改前"]
    assert logged["修改后"] == WAIT and logged["本轮提交正文"] == ""
    assert logged["生成中提前停止"] is False


@pytest.mark.parametrize("text", [
    "Thank you for coming.", "Thank you!", "thank you.", "Thank you", "非常感谢。",
    "I said Thank you.", "对，对，现在继续。", "我知道，我知道。", "对，" * 9, "我知道，" * 9,
])
def test_completed_nonmatching_text_passes_unchanged(text):
    model = ScriptedBackend([DIRECT + text, WAIT])
    with TestClient(create_app(lambda: model, ASRStreamOptions())) as client:
        assert send(client, 1) == {"src": text}
        assert "output_guard" not in last_turn(client)
        assert send(client, 2) == {"src": ""}
    assert model.calls[-1] == ("", [1, 2], [DIRECT + text])


def test_guard_in_short_context_retry_restores_the_complete_live_history():
    first, second, third = (DIRECT + value for value in ("第一项", "第二项", "稍后安排"))
    length = GenerationTruncated("vLLM", 128, 330, 128, 4352)
    model = ScriptedBackend([first, second, length, DIRECT + "，".join(["好的"] * 10) + "。", third])
    with TestClient(create_app(lambda: model, ASRStreamOptions())) as client:
        assert send(client, 1) == {"src": "第一项"}
        assert send(client, 2) == {"src": "第二项"}
        assert send(client, 3) == {"src": ""}
        assert last_turn(client)["output_guard"]["reason"] == "generation_loop"
        assert send(client, 4) == {"src": "稍后安排"}
    assert model.calls[-3:] == [
        ("", [1, 2, 3], [first, second]), ("", [2, 3], [second]), ("", [1, 2, 3, 4], [first, second, WAIT]),
    ]


def test_exact_thank_you_rearms_after_each_confirmed_pair_and_keeps_canonical_history(tmp_path):
    phrase = DIRECT + "Thank you."
    model = ScriptedBackend([phrase] * 4 + [WAIT])
    with TestClient(create_app(lambda: model, ASRStreamOptions(), debug_dir=tmp_path)) as client:
        assert send(client, 1) == {"src": ""}
        assert send(client, 2) == {"src": "Thank you."}
        assert send(client, 3) == {"src": ""}
        assert send(client, 4) == {"src": "Thank you."}
        assert send(client, 5) == {"src": ""}
    assert model.calls[-1] == ("", [1, 2, 3, 4, 5], [WAIT, phrase, WAIT, phrase])
    turns = journal_turns(tmp_path)
    for first, second in [(turns[0], turns[1]), (turns[2], turns[3])]:
        assert first["本轮输出拦截"]["修改后"] == WAIT
        assert second["固定短句放行"]["上次拦截轮"] == first["轮"]
        assert second["固定短句放行"]["本轮提交正文"] == "Thank you."
        assert "本轮输出拦截" not in second


@pytest.mark.parametrize("intervening", [WAIT, DIRECT + "Thank you. Next slide."])
def test_confirmation_expires_after_an_intervening_audio_turn(intervening):
    phrase = DIRECT + "Thank you."
    model = ScriptedBackend([phrase, intervening, phrase, phrase])
    with TestClient(create_app(lambda: model, ASRStreamOptions())) as client:
        assert send(client, 1) == {"src": ""}
        assert send(client, 2) == {"src": "" if intervening == WAIT else "Thank you. Next slide."}
        assert send(client, 3) == {"src": ""}
        assert send(client, 4) == {"src": "Thank you."}
        assert last_turn(client)["thank_you_confirmed_after"] == 3
    assert model.calls[-1] == ("", [1, 2, 3, 4], [WAIT, intervening, WAIT])


def test_confirmation_is_independent_for_each_meeting():
    phrase = DIRECT + "Thank you."
    model = ScriptedBackend([phrase] * 4)
    with TestClient(create_app(lambda: model, ASRStreamOptions())) as client:
        assert send(client, 1) == {"src": ""}
        assert send(client, 11, url="/v1/meetings/other") == {"src": ""}
        assert send(client, 2) == {"src": "Thank you."}
        assert send(client, 12, url="/v1/meetings/other") == {"src": "Thank you."}
    assert model.calls[-2:] == [("", [1, 2], [WAIT]), ("", [11, 12], [WAIT])]


def test_confirmed_exact_phrase_is_released_even_after_two_similar_successful_commits():
    variant = DIRECT + "thank you!"
    phrase = DIRECT + "Thank you."
    model = ScriptedBackend([variant, variant, phrase, phrase, WAIT])
    with TestClient(create_app(lambda: model, ASRStreamOptions())) as client:
        assert [send(client, i)["src"] for i in range(1, 5)] == ["thank you!", "thank you!", "", "Thank you."]
        assert send(client, 5) == {"src": ""}
    assert len(model.calls) == 5
    assert model.calls[-1] == ("", [1, 2, 3, 4, 5], [variant, variant, WAIT, phrase])
