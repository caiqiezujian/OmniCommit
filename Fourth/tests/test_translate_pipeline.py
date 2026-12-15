"""End-to-end translation tests using real planner inputs and a loopback-only API."""
import asyncio
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
from threading import Event, Lock, Thread

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_plan_translation import DIRECT, SPK_CHANGE, WAIT, lines, stamps, train, write
import translate_pipeline as p


LANGUAGE_NAMES = {"中文": "zh", "俄语": "ru", "法语": "fr", "德语": "de", "日语": "ja"}


def dataset(n):
    rows, annotations = [], []
    for line in range(1, n + 1):
        path = p.TRAIN_JSONL.parent / f"private-{line}.wav"
        parts = [f"history {line}/{i}" for i in range(3)] + [f"private answer {line}"]
        rows.append(train(path, [DIRECT + parts[0], WAIT, DIRECT + SPK_CHANGE + parts[1],
                                 DIRECT + parts[2], DIRECT + parts[3]]))
        annotations.append(stamps(path, *(("en", text) for text in parts)))
    write(p.TRAIN_JSONL, rows)
    write(p.TIMESTAMP_JSONL, reversed(annotations))


def translated(target, text):
    words = {"zh": "历史记录", "ru": "История", "fr": "Historique", "de": "Verlauf", "ja": "これまでの記録"}
    return words[target] + " " + text.split()[-1]


def success(task):
    choice = {"finish_reason": "stop", "message": {"content": translated(task["target_lang"], task["text"])}}
    return 200, {"choices": [choice]}


def source_line(task):
    return int(task["text"].split()[1].split("/")[0])


def requested_segments(plans, stop_on_first=()):
    return Counter((row["target_lang"], text.strip()) for row in plans
                   for text in (row["texts"][:1] if row["train_line"] in stop_on_first else row["texts"]))


def stats():
    return json.loads((p.OUTPUT_DIR / "translation_stats.json").read_text(encoding="utf-8"))


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "ALIGNED_HISTORY", False)  # Legacy multi-fragment HTTP plans.
    class LocalServer(ThreadingHTTPServer):
        request_queue_size = 64

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            message, = body["messages"]
            assert message["role"] == "user"
            match = re.fullmatch(r"原文：(.*)\n请你直接把它翻译成(.+)，直接返回我翻译后的结果即可！", message["content"])
            task = {"text": match[1], "target_lang": LANGUAGE_NAMES[match[2]]}
            self.server.calls.append((self.path, self.headers.get("Authorization"), body, task))
            status, result = self.server.reply(task)
            data = json.dumps(result).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except ConnectionError:
                pass  # The timeout test deliberately lets the client disconnect.

    with LocalServer(("127.0.0.1", 0), Handler) as http:
        http.calls, http.reply = [], success
        settings = dict(TRAIN_JSONL=tmp_path / "train.jsonl", TIMESTAMP_JSONL=tmp_path / "timestamps.jsonl",
                        OUTPUT_DIR=tmp_path / "output", MODEL_NAME="test-local", API_KEY="offline-key",
                        API_URL=f"http://127.0.0.1:{http.server_port}/v1/chat/completions",
                        TIMEOUT_SECONDS=10, PERCENT=100, SEED=17, DRY_RUN=False, CONCURRENCY_PER_SHARD=1)
        for k, v in settings.items():
            monkeypatch.setattr(p, k, v)
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        thread = Thread(target=http.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield http
        finally:
            http.shutdown()
            thread.join(timeout=3)


def test_shards_order_skip_and_resume(server):
    dataset(19)
    second, lock = Event(), Lock()
    requests, concurrent = [], []

    def reply(task):
        i = source_line(task)
        with lock:
            requests.append(i)
            first = len(requests) == 1
        if first:
            concurrent.append(second.wait(4))
        else:
            second.set()
        if i in (3, 7):
            return (408 if i == 3 else 413), {}
        return success(task)

    server.reply = reply
    assert p.main() == 0
    assert concurrent == [True]
    out = p.OUTPUT_DIR
    plans = lines(out / "input.txt")
    assert [r["sample_id"] for r in plans] == list(range(1, 20))
    assert any(len(r["texts"]) > 1 for r in plans)
    assert all(r["timestamp_line"] == 20 - r["train_line"] for r in plans)
    parts = sorted((out / "shards").glob("part-*/input.txt"))
    assert [path.parent.name for path in parts] == [f"part-{i:02d}" for i in range(16)]
    assert sorted((r for path in parts for r in lines(path)), key=lambda r: r["sample_id"]) == plans
    segments = requested_segments(plans, stop_on_first=(3, 7))
    assert Counter((q["target_lang"], q["text"]) for *_, q in server.calls) == segments
    by_line = {r["train_line"]: r for r in plans}
    for path, auth, body, task in server.calls:
        plan = by_line[source_line(task)]
        assert path == "/v1/chat/completions" and auth == "Bearer offline-key"
        assert body["model"] == p.MODEL_NAME
        assert task["target_lang"] == plan["target_lang"]
        assert task["text"] in plan["texts"]
        assert "response_format" not in body
        raw = json.dumps(body)
        assert "private-" not in raw and "private answer" not in raw
        assert "sample_id" not in raw and "recovery_text" not in raw and "<|SPK_CHANGE|>" not in raw
    for i, plan in by_line.items():
        sent = [q["text"] for *_, q in server.calls if source_line(q) == i]
        assert sent == (plan["texts"][:1] if i in (3, 7) else plan["texts"])
    expected = [dict(r, translations=[translated(r["target_lang"], text) for text in r["texts"]])
                for r in plans if r["train_line"] not in (3, 7)]
    assert lines(out / "translated.jsonl") == expected
    for line, name, reason in [(3, "timeouts", "timeout"), (7, "failures", "input_too_long")]:
        failed, = lines(out / f"{name}.jsonl")
        assert (failed["sample_id"], failed["train_line"], failed["reason"]) == (
            by_line[line]["sample_id"], line, reason)
    report = stats()
    assert report["complete"] and report["plan_rows"] == 19
    assert report["api_attempts"] == sum(segments.values())
    assert (report["succeeded_rows"], report["timeout_rows"], report["failed_rows"], report["pending_rows"]) == (
        17, 1, 1, 0)
    assert p.main() == 0 and len(server.calls) == sum(segments.values())
    assert lines(out / "translated.jsonl") == expected
    assert len(lines(out / "timeouts.jsonl")) == len(lines(out / "failures.jsonl")) == 1


def test_client_timeout_is_terminal_even_after_restart(server, monkeypatch):
    dataset(1)
    monkeypatch.setattr(p, "TIMEOUT_SECONDS", 0.3)
    release = Event()

    def slow(task):
        release.wait(3)
        return success(task)

    server.reply = slow
    try:
        assert p.main() == 0
    finally:
        release.set()
    timeout, = lines(p.OUTPUT_DIR / "timeouts.jsonl")
    assert (timeout["sample_id"], timeout["train_line"], timeout["reason"]) == (1, 1, "timeout")
    assert not lines(p.OUTPUT_DIR / "translated.jsonl")
    server.reply = success
    assert p.main() == 0 and len(server.calls) == 1
    assert lines(p.OUTPUT_DIR / "timeouts.jsonl") == [timeout]


def test_auth_pause_resume_and_source_change(server, monkeypatch):
    dataset(18)
    server.reply = lambda task: (401, {})
    assert p.main() == 2 and server.calls
    server.calls.clear()
    server.reply = success
    monkeypatch.setattr(p, "API_KEY", "rotated-key")
    assert p.main() == 0
    assert all(auth == "Bearer rotated-key" for _, auth, *_ in server.calls)
    segments = requested_segments(lines(p.OUTPUT_DIR / "input.txt"))
    assert Counter((q["target_lang"], q["text"]) for *_, q in server.calls) == segments
    original = (p.OUTPUT_DIR / "translated.jsonl").read_bytes()
    dataset(20)
    assert p.main() == 2 and len(server.calls) == sum(segments.values())
    assert (p.OUTPUT_DIR / "translated.jsonl").read_bytes() == original


@pytest.mark.parametrize(("percent", "expected"), [(15, 3), (100, 10)])
def test_sampling_uses_timestamp_count_but_only_eligible_training_rows(server, monkeypatch, percent, expected):
    dataset(20)
    rows = lines(p.TRAIN_JSONL)[:10]

    def noisy(line):
        path = p.TRAIN_JSONL.parent / "noise" / f"acoustic_private-{line}.wav"
        return train(path, [m["content"] for m in rows[line - 1]["messages"][2:-2:2]])

    # One record only has a noisy match. Two others occur twice, via an exact and a noisy copy.
    rows[9] = noisy(10)
    rows.extend([rows[0], noisy(2)])
    write(p.TRAIN_JSONL, rows)
    monkeypatch.setattr(p, "PERCENT", percent)
    assert p.main() == 0
    plans = lines(p.OUTPUT_DIR / "input.txt")
    assert len(plans) == len({r["timestamp_line"] for r in plans}) == expected
    assert Counter((q["target_lang"], q["text"]) for *_, q in server.calls) == requested_segments(plans)
    source_by_line = [*range(1, 11), 1, 2]
    assert all(r["timestamp_line"] + source_by_line[r["train_line"] - 1] == 21 for r in plans)
    record = json.loads((p.OUTPUT_DIR / "stats.json").read_text(encoding="utf-8"))
    requested = 20 * percent // 100
    assert (record["requested"], record["eligible_timestamps"], record["selected"], record["shortfall"]) == (
        requested, 10, expected, requested - expected)


def test_all_sixteen_shards_have_sixteen_independent_slots(server, monkeypatch):
    dataset(16 * 17)
    monkeypatch.setattr(p, "CONCURRENCY_PER_SHARD", 16)
    active, peak = Counter(), Counter()
    barrier = None

    async def simulated(client, dst, text):
        nonlocal barrier
        if barrier is None:
            barrier = asyncio.Event()
        n = int(text.split()[1].split("/")[0])
        shard = (n - 1) // 17
        active[shard] += 1
        peak[shard] = max(peak[shard], active[shard])
        try:
            if sum(active.values()) == 256:
                barrier.set()
            await asyncio.wait_for(barrier.wait(), 3)
            if n == 9:
                raise p.Rejected("http_504")
            return translated(dst, text), []
        finally:
            active[shard] -= 1

    monkeypatch.setattr(p, "translate_one", simulated)
    assert p.main() == 0
    assert peak == {i: 16 for i in range(16)}
    assert stats()["peak_requests"] == 256
    segments = requested_segments(lines(p.OUTPUT_DIR / "input.txt"), stop_on_first=(9,))
    assert stats()["api_attempts"] == sum(segments.values()) and stats()["succeeded_rows"] == 271
    assert lines(p.OUTPUT_DIR / "timeouts.jsonl")[0]["sample_id"] == 9


def test_preflight_then_real_run_protects_shard_identity(server, monkeypatch):
    dataset(4)
    with monkeypatch.context() as m:
        m.setattr(p, "DRY_RUN", True)
        m.setattr(p, "API_KEY", "")
        assert p.main() == 0 and not server.calls
    source = p.OUTPUT_DIR / "shards" / "part-00" / "input.txt"
    original = source.read_bytes()
    source.write_bytes(original.replace(b"history", b"changed"))
    assert p.main() == 2 and not server.calls
    source.write_bytes(original)
    assert p.main() == 0
    assert len(server.calls) == sum(len(r["texts"]) for r in lines(p.OUTPUT_DIR / "input.txt"))
