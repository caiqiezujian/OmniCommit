"""Exercise per-meeting speaker state, lagged frame delivery and overload without weights."""
import base64
from pathlib import Path
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr import nemotron_runner
from fourth_asr.nemotron_shadow import NemotronShadow, RATE


class LaggedRunner:
    def __init__(self):
        self.positions = {}
        self.calls = []
        self.reported = {}
        self.opened = threading.Event()
        self.release = threading.Event()

    def prepare(self):
        return {}

    def _reply(self, key, end):
        start = self.reported.get(key, 0)
        self.reported[key] = end
        return {"start_sample": start, "end_sample": end, "segments": [
            {"start_sample": start, "end_sample": end, "speaker_id": 3}]}

    def feed(self, key, pos, pcm):
        self.calls.append((key, pos, len(pcm), pcm[0]))
        assert self.positions.get(key, 0) == pos
        self.opened.set()
        assert self.release.wait(3)
        self.positions[key] = pos + len(pcm)
        return self._reply(key, max(0, self.positions[key] - 5))

    def finish(self, key):
        return self._reply(key, self.positions[key])

    def close(self):
        self.release.set()


def wait_for(shadow, sid, predicate):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        value = shadow.snapshot(sid)
        if predicate(value):
            return value
        time.sleep(.005)
    raise AssertionError(shadow.snapshot(sid))


def test_zero_pcm_tail_is_classified_and_gap_preserves_clock_and_ids():
    model = LaggedRunner()
    shadow = NemotronShadow(model, max_pending_seconds=1)
    try:
        a, b = shadow.start_session(), shadow.start_session()
        shadow.feed(a, np.zeros(RATE))
        assert model.opened.wait(2)
        shadow.feed(a, np.zeros(2 * RATE))
        samples = np.ones(80, dtype=np.float32)
        shadow.feed(b, samples)
        samples[:] = 12
        shadow.finish(b)
        model.release.set()
        wait_for(shadow, b, lambda v: v["status"] == "finished")
        wait_for(shadow, a, lambda v: v["processed_samples"] == 2 * RATE - 5)
        assert [call[0] for call in model.calls] == [a, b, a]
        assert model.calls[1][-1] == 1
        shadow.feed(a, np.zeros(40))
        shadow.finish(a)
        shadow.finish(a)
        shadow.feed(a, np.zeros(3))
        done = wait_for(shadow, a, lambda v: v["status"] == "finished")
        assert done["received_samples"] == done["processed_samples"] == 3 * RATE + 40
        assert done["provider"] == "nemotron"
        events = done["events"]
        assert [(e["start_sample"], e["end_sample"]) for e in events if e["kind"] == "gap"] == [(2 * RATE, 3 * RATE)]
        assert all(left["end_sample"] == right["start_sample"] for left, right in zip(events, events[1:]))
        assert all(e["segments"] == [dict(speaker_id=3, start_sample=e["start_sample"], end_sample=e["end_sample"])]
                   for e in events if e["kind"] == "window")
    finally:
        shadow.close()


def test_inference_failure_is_local_and_never_reassigns_existing_ids():
    class Failing(LaggedRunner):
        def __init__(self):
            super().__init__()
            self.failed = []
        def feed(self, key, pos, pcm):
            if key == a:
                raise ValueError("lost cache")
            return super().feed(key, pos, pcm)
        def drop(self, key):
            self.failed.append(key)
    model = Failing()
    model.release.set()
    shadow = NemotronShadow(model)
    try:
        a, b = shadow.start_session(), shadow.start_session()
        for key in (a, b):
            shadow.feed(key, np.ones(25))
            shadow.finish(key)
        events = wait_for(shadow, a, lambda v: v["status"] == "finished")["events"]
        assert len(events) == 1 and events[0]["reason"] == "inference_error"
        assert model.failed == [a]
        assert wait_for(shadow, b, lambda v: v["status"] == "finished")["events"][-1]["kind"] == "window"
    finally:
        shadow.close()


def test_jsonl_transport_shares_one_worker_across_sessions(tmp_path, monkeypatch):
    fake = tmp_path / "fake.py"
    fake.write_text("""
import sys, os, json
for line in sys.stdin:
    row = json.loads(line)
    result = row
    if row["op"] == "prepare":
        result = {"runtime":{"device":sys.argv[2], "visible":os.environ["CUDA_VISIBLE_DEVICES"]}}
    print(json.dumps(result), flush=True)
""", encoding="utf-8")
    monkeypatch.setattr(nemotron_runner, "WORKER", fake)
    runner = nemotron_runner.NemotronRunner(tmp_path, device="cuda:0", cuda_visible_devices="4")
    try:
        assert runner.prepare() == dict(device="cuda:0", visible="4")
        pcm = np.array([0.2, -0.5], dtype=np.float32)
        msg = runner.feed("a", 0, pcm)
        assert msg["start_sample"] == 0 and msg["session_id"] == "a"
        assert base64.b64decode(msg["pcm"]) == pcm.astype("<f4").tobytes()
        assert runner.finish("a") == dict(op="finish", session_id="a")
    finally:
        runner.close()
