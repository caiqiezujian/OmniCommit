"""Exercise switch ownership and actual gallery decisions on tagged PCM."""
from pathlib import Path
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.moss_shadow import RATE
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.web_moss import WebMossShadow


class Voices:
    """Distinct PCM values are test voices; MOSS-local labels change on every call."""
    def __init__(self):
        self.calls = 0

    def __call__(self, pcm):
        self.calls += 1
        boundaries = [0, *(np.flatnonzero(np.diff(pcm)) + 1), len(pcm)]
        return [dict(speaker=f"{self.calls}-{pcm[lo]}", start=lo / RATE, end=hi / RATE)
                for lo, hi in zip(boundaries, boundaries[1:]) if pcm[lo]]

    def close(self):
        pass


def frame(shadow, key, turn, voice, text="", *, origin=None, index=0, merged=False, pcm=None):
    part = dict(text=text or "deferred", source_turn=origin or turn, source_index=index)
    result = dict(turn=turn, action="DIRECT" if text else "WAIT",
                  text=DIRECT + text if text else WAIT, delivered_segments=[part])
    if merged:
        result["speaker_merge"] = {"start_turn": origin}
    shadow.observe(key, np.full(RATE, voice, dtype=np.float32) if pcm is None else pcm, result)
    return part


def events(shadow, key, count):
    end = time.monotonic() + 3
    while time.monotonic() < end:
        got = shadow.snapshot(key)["events"]
        if len(got) >= count:
            return got
        time.sleep(.005)
    raise AssertionError(shadow.snapshot(key))


def test_second_switch_and_returning_speaker_with_asr_reread():
    journal = []
    journal_ready = threading.Event()

    def record(event):
        journal.append(event)
        if len(journal) == 4:
            journal_ready.set()

    shadow = WebMossShadow(Voices(), detailed=True)
    try:
        key = shadow.start_session(record)
        frame(shadow, key, 1, 1, "Wow.")
        frame(shadow, key, 2, 1, "Look.")
        assert events(shadow, key, 1)[0]["speaker_number"] == 1
        frame(shadow, key, 3, 2, SPK_CHANGE + "是啊", index=1)
        frame(shadow, key, 4, 2, "我刚试了")
        assert events(shadow, key, 2)[1]["speaker_number"] == 2
        delayed = frame(shadow, key, 5, 2, SPK_CHANGE + "是啊，我刚试了", origin=3, index=1, merged=True)
        assert (delayed["speaker_segment_id"], delayed["speaker_number"]) == (2, 2)
        frame(shadow, key, 6, 3, SPK_CHANGE + "すごい", index=1)
        frame(shadow, key, 7, 3)
        assert events(shadow, key, 3)[2]["speaker_number"] == 3
        frame(shadow, key, 8, 1, SPK_CHANGE + "I noticed", index=1)
        frame(shadow, key, 9, 1)
        decision = events(shadow, key, 4)[3]
        assert (decision["source_turn"], decision["speaker_segment_id"], decision["speaker_number"]) == (8, 4, 1)
        assert decision["decision"] == "known"
        assert decision["start_sample"] == 7 * RATE and decision["end_sample"] == 9 * RATE
        assert journal_ready.wait(2)
        assert "diagnostics" not in decision and "diagnostics" in journal[3]
    finally:
        shadow.close()


def test_midturn_pending_retries_with_only_post_boundary_sound():
    shadow = WebMossShadow(Voices())
    try:
        key = shadow.start_session()
        frame(shadow, key, 1, 1, "结束")
        frame(shadow, key, 2, 1)
        events(shadow, key, 1)
        frame(shadow, key, 3, 2, "好的" + SPK_CHANGE + "请问", index=1)
        frame(shadow, key, 4, 2)
        first = events(shadow, key, 2)[1]
        assert (first["target"], first["speaker_status"]) == ("tail", "pending")
        frame(shadow, key, 5, 2, "怎么走")
        retry = events(shadow, key, 3)[2]
        assert (retry["target"], retry["start_sample"], retry["end_sample"]) == ("whole", 3 * RATE, 5 * RATE)
        assert retry["speaker_number"] == 2 and first["speaker_segment_id"] == retry["speaker_segment_id"]
    finally:
        shadow.close()


def test_eof_delivers_deferred_text_and_processes_short_final_probe():
    shadow = WebMossShadow(Voices())
    try:
        key = shadow.start_session()
        frame(shadow, key, 1, 1, "早")
        frame(shadow, key, 2, 1)
        events(shadow, key, 1)
        frame(shadow, key, 3, 2, SPK_CHANGE + "嗨", index=1)
        part = frame(shadow, key, 4, 0, origin=3, index=1, pcm=np.zeros(0, dtype=np.float32))
        assert part["speaker_segment_id"] == 2
        shadow.finish(key)
        tail = events(shadow, key, 2)[1]
        assert (tail["speaker_segment_id"], tail["speaker_status"], tail["end_sample"]) == (2, "pending", 3 * RATE)
        assert shadow.snapshot(key)["status"] == "finished"
    finally:
        shadow.close()


def test_pending_later_tries_fresh_direct_but_all_wait_stays_idle():
    shadow = WebMossShadow(Voices(), detailed=True)
    try:
        key = shadow.start_session()
        frame(shadow, key, 1, 0, "听不清")
        frame(shadow, key, 2, 0)
        events(shadow, key, 1)
        frame(shadow, key, 3, 0)
        assert events(shadow, key, 2)[1]["speaker_status"] == "pending"
        for turn in range(4, 20):
            frame(shadow, key, turn, 0)
        assert len(shadow.snapshot(key)["events"]) == 2
        frame(shadow, key, 20, 1)
        frame(shadow, key, 21, 1, "现在清楚了")
        decision = events(shadow, key, 3)[2]
        assert (decision["attempt"], decision["start_sample"], decision["end_sample"]) == (3, 19 * RATE, 21 * RATE)
        assert decision["speaker_number"] == 1 and decision["speaker_segment_id"] == 1
        for turn in range(22, 32):
            frame(shadow, key, turn, 1, "继续")
        assert len(shadow.snapshot(key)["events"]) == 3
    finally:
        shadow.close()


def test_first_direct_can_use_previous_wait_audio():
    shadow = WebMossShadow(Voices())
    try:
        key = shadow.start_session()
        frame(shadow, key, 1, 1)
        assert shadow.snapshot(key)["events"] == []
        frame(shadow, key, 2, 1, "Hello.")
        decision = events(shadow, key, 1)[0]
        assert (decision["source_turn"], decision["start_sample"], decision["speaker_number"]) == (2, 0, 1)
    finally:
        shadow.close()


@pytest.mark.parametrize("next_speaker", [False, True])
def test_late_clean_direct_remains_available_while_pending_probe_finishes(next_speaker):
    class SlowOpening(Voices):
        def __init__(self):
            super().__init__()
            self.second_probe = threading.Event()
            self.resume = threading.Event()

        def __call__(self, pcm):
            if np.all(pcm == 1):
                if len(pcm) == 3 * RATE:
                    self.second_probe.set()
                    assert self.resume.wait(4)
                return []
            return super().__call__(pcm)

    model = SlowOpening()
    shadow = WebMossShadow(model)
    try:
        key = shadow.start_session()
        frame(shadow, key, 1, 1, "すごい")
        frame(shadow, key, 2, 1)
        events(shadow, key, 1)
        frame(shadow, key, 3, 1, "ですね")
        assert model.second_probe.wait(2)
        frame(shadow, key, 4, 2, "背景の")
        frame(shadow, key, 5, 2, "ボケ")
        frame(shadow, key, 6, 0)
        frame(shadow, key, 7, 0)
        if next_speaker:
            frame(shadow, key, 8, 3, SPK_CHANGE + "Hello", index=1)
            frame(shadow, key, 9, 3, "again")
        shadow.finish(key)
        model.resume.set()
        got = events(shadow, key, 4 if next_speaker else 3)
        assert [(e["speaker_segment_id"], e["start_sample"] / RATE, e["end_sample"] / RATE, e["speaker_number"])
                for e in got[:3]] == [(1, 0, 2, None), (1, 0, 3, None), (1, 3, 5, 1)]
        if next_speaker:
            assert got[3]["speaker_number"] == 2 and got[3]["speaker_segment_id"] == 2
    finally:
        model.resume.set()
        shadow.close()


@pytest.mark.parametrize("last_commit,expected", [(False, 2), (True, 3)])
def test_span_closes_before_normal_retry_cooldown(last_commit, expected):
    shadow = WebMossShadow(Voices())
    try:
        key = shadow.start_session()
        frame(shadow, key, 1, 0, "听不清")
        frame(shadow, key, 2, 0)
        events(shadow, key, 1)
        frame(shadow, key, 3, 0)
        events(shadow, key, 2)
        frame(shadow, key, 4, 1)
        frame(shadow, key, 5, 1, "最后两秒说话" if last_commit else "")
        shadow.finish(key)
        got = events(shadow, key, expected)
        assert shadow.snapshot(key)["status"] == "finished"
        assert len(got) == expected
        if last_commit:
            assert (got[-1]["start_sample"], got[-1]["end_sample"], got[-1]["speaker_number"]) == (3*RATE, 5*RATE, 1)
    finally:
        shadow.close()


def test_wait_recovery_uses_real_prior_audio_and_exact_delivery_origin():
    shadow = WebMossShadow(Voices())
    try:
        key = shadow.start_session()
        frame(shadow, key, 1, 1, "早")
        frame(shadow, key, 2, 1)
        events(shadow, key, 1)
        for turn in range(3, 7):
            frame(shadow, key, turn, 2)
        part = dict(text="Hello", source_turn=7, source_index=1)
        result = dict(turn=7, action="DIRECT", text=DIRECT + SPK_CHANGE + "Hello",
                      delivered_segments=[part], recovery={"status": "accepted", "start_seconds": 2.})
        shadow.observe(key, np.full(RATE, 2, dtype=np.float32), result)
        decision = events(shadow, key, 2)[1]
        assert (decision["start_sample"], decision["end_sample"], decision["speaker_number"]) == (5 * RATE, 7 * RATE, 2)
        assert decision["speaker_segment_id"] == part["speaker_segment_id"]
    finally:
        shadow.close()


def test_slow_worker_drops_only_saturated_segments_and_serves_other_meeting():
    class Blocked(Voices):
        def __init__(self):
            super().__init__()
            self.entered = threading.Event()
            self.resume = threading.Event()

        def __call__(self, pcm):
            self.entered.set()
            assert self.resume.wait(5)
            return super().__call__(pcm)

    runner = Blocked()
    shadow = WebMossShadow(runner, max_pending=1)
    try:
        one = shadow.start_session()
        two = shadow.start_session()
        frame(shadow, one, 1, 1, "一")
        frame(shadow, one, 2, 1)
        assert runner.entered.wait(2)
        for turn in range(3, 8):
            frame(shadow, one, turn, turn, SPK_CHANGE + "下一个", index=1)
        frame(shadow, two, 1, 1, "另一个会议")
        frame(shadow, two, 2, 1)
        assert any("队列已满" in e["reason"] for e in shadow.snapshot(one)["events"])
        runner.resume.set()
        assert events(shadow, two, 1)[0]["speaker_number"] == 1
    finally:
        runner.resume.set()
        shadow.close()
