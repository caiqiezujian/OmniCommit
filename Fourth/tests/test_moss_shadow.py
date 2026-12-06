"""Exercise the MOSS sidecar with deterministic CPU-only windows and a blocked worker."""
from pathlib import Path
import sys
import threading
import time

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.moss_shadow import MossShadow, RATE
from fourth_asr.moss_speakers import MossSpeakerGallery


WINDOW = 160


def pcm(tag, samples=WINDOW):
    return np.full(samples, tag, dtype=np.float32)


class Runner:
    def __init__(self):
        self.calls = []
        self.entered = threading.Event()
        self.resume = threading.Event()
        self.resume.set()
        self.closed = False

    def __call__(self, samples):
        self.calls.append(samples.tolist())
        self.entered.set()
        assert self.resume.wait(3)
        if samples[0] < 0:
            raise ValueError("bad window")
        return [{"start": 0, "end": len(samples) / RATE, "speaker_id": 1}]

    def close(self):
        self.closed = True
        self.resume.set()


@pytest.fixture
def sidecar(monkeypatch):
    # The real gallery's cross-window identity contract has its own tests.
    monkeypatch.setattr(MossSpeakerGallery, "identify", lambda self, samples, runner: runner(samples))
    runner = Runner()
    service = MossShadow(runner, WINDOW / RATE, max_pending=1, max_events=3, max_finished=1, max_sessions=2)
    try:
        yield service, runner
    finally:
        service.close()


def until(service, key, predicate):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        result = service.snapshot(key)
        if predicate(result):
            return result
        time.sleep(.005)
    pytest.fail(f"Timed out waiting for shadow result: {service.snapshot(key)}")


def test_packets_soft_flush_and_final_tail_count_real_samples_once(sidecar):
    service, runner = sidecar
    key = service.start_session()
    data = pcm(1, 40)
    service.feed(key, data)
    data[:] = 2
    service.feed(key, pcm(3, 20))
    assert runner.calls == []
    service.flush(key)
    service.flush(key)
    pause = until(service, key, lambda row: row["processed_samples"] == 60)
    assert pause["status"] == "active"
    service.feed(key, pcm(4, 160))
    until(service, key, lambda row: row["processed_samples"] == 220)
    service.feed(key, pcm(5, 7))
    service.finish(key)
    service.finish(key)
    service.feed(key, pcm(6))
    final = until(service, key, lambda row: row["status"] == "finished")
    assert final["received_samples"] == final["processed_samples"] == 227
    assert [(e["start_sample"], e["end_sample"]) for e in final["events"]] == [(0, 60), (60, 220), (220, 227)]
    assert final["events"][-1]["segments"] == [{"start_sample": 220, "end_sample": 227, "speaker_id": 1}]
    assert runner.calls == [[1] * 40 + [3] * 20, [4] * 160, [5] * 7]


def test_slow_consumer_is_fair_bounded_and_records_lost_intervals(sidecar):
    service, runner = sidecar
    runner.resume.clear()
    a, b = service.start_session(), service.start_session()
    assert service.start_session() is None
    service.feed(a, pcm(1))
    assert runner.entered.wait(2)
    service.feed(a, pcm(2))
    service.feed(a, pcm(3, WINDOW * 2))
    service.feed(b, pcm(4))
    service.finish(a)
    service.finish(b)
    assert service.snapshot(a)["processed_samples"] == 0
    runner.resume.set()
    final = until(service, a, lambda row: row["status"] == "finished")
    assert [c[0] for c in runner.calls] == [1, 4, 2]
    assert [(e["event_id"], e["kind"], e["start_sample"], e["end_sample"]) for e in final["events"]] == [
        (0, "window", 0, 160), (1, "window", 160, 320), (2, "gap", 320, 640)]
    assert final["events"][-1]["reason"] == "queue_full"
    assert service.snapshot(b) is None


def test_errors_and_event_retention_do_not_reset_sample_clock(sidecar):
    service, runner = sidecar
    key = service.start_session()
    for n, value in enumerate([1, -1, 2, 3], 1):
        service.feed(key, pcm(value))
        until(service, key, lambda row: row["processed_samples"] == n * WINDOW)
    final = service.snapshot(key)
    assert (final["first_event"], final["next_event"]) == (1, 4)
    failed, second, third = final["events"]
    assert (failed["kind"], failed["reason"], failed["error_type"]) == ("gap", "inference_error", "ValueError")
    assert (second["start_sample"], third["end_sample"]) == (2 * WINDOW, 4 * WINDOW)
    failed["segments"].append("changed")
    assert service.snapshot(key)["events"][0]["segments"] == []


def test_background_checkpoint_load_fails_once_and_reports_reason():
    runner = Runner()
    entered, release = threading.Event(), threading.Event()
    def prepare():
        entered.set()
        assert release.wait(3)
        raise RuntimeError("wrong interpreter")
    runner.prepare = prepare
    service = MossShadow(runner, WINDOW / RATE)
    try:
        assert entered.wait(3)
        assert service.model_status() == {"state": "loading"}
        key = service.start_session()
        service.feed(key, pcm(1))
        service.finish(key)
        release.set()
        final = until(service, key, lambda row: row["status"] == "finished")
        assert final["events"][0]["reason"] == "model_unavailable"
        assert service.model_status() == {"state": "failed", "error": "RuntimeError: wrong interpreter"}
        assert not runner.calls
    finally:
        release.set()
        service.close()


def test_close_interrupts_active_inference_and_ignores_late_results(sidecar):
    service, runner = sidecar
    events = []
    runner.resume.clear()
    key = service.start_session(events.append)
    service.feed(key, pcm(1))
    assert runner.entered.wait(2)
    service.close()
    assert runner.closed and not events
    assert service.start_session() is None and service.snapshot(key) is None
