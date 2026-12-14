"""Exercise the translation script against a loopback Chat Completions service."""
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Event, Thread

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Data-Scripts"))
import translate_history as t


def examples():
    return [
        dict(sample_id=1, train_line=4, source_audio="/demo/cs_000000024.wav", timestamp_line=4,
             match="exact_path", languages=["ru", "zh"], source_lang="ru", target_lang="zh",
             translation_turns=[17, 19], texts=["у себя в телефоне. ", "Запиши «сестра» на всякий случай. "],
             speaker_change_turns=[], recovery_turn=21, recovery_text="Так будет удобно"),
        dict(sample_id=2, train_line=5, source_audio="/demo/cs_000000063.wav", timestamp_line=5,
             match="exact_path", languages=["en", "it", "zh"], source_lang="it", target_lang="en",
             translation_turns=[21], texts=["Allora, in questo video affronteremo l'aspetto terapeutico della ragade anale, "],
             speaker_change_turns=[], recovery_turn=26,
             recovery_text="cioè cosa è possibile fare per risolvere questo fastidiosissimo problema della ragade."),
        dict(sample_id=3, train_line=8, source_audio="/demo/cs_000000100.wav", timestamp_line=8,
             match="exact_path", languages=["en", "ja"], source_lang="ja", target_lang="zh",
             translation_turns=[3], texts=["入力フォーム最適化と"], speaker_change_turns=[],
             recovery_turn=4, recovery_text="訳されています。"),
    ]


TRANSLATED = {
    "ru": ["在自己手机里。 ", "以防万一，记下“姐姐”。 "],
    "it": ["Well, in this video we'll cover the treatment of anal fissures, "],
    "ja": ["输入表单优化"],
}


def write_plan(rows):
    text = "\r\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    t.INPUT_JSONL.write_bytes(text.encode("utf-8-sig"))


def lines(name="translated.jsonl"):
    return [json.loads(line) for line in (t.OUTPUT_DIR / name).read_text(encoding="utf-8").splitlines()]


def stats():
    return json.loads((t.OUTPUT_DIR / "translation_stats.json").read_text(encoding="utf-8"))


def completion(items):
    choice = {"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps({"items": items})}}
    return 200, {"choices": [choice]}


def success(task):
    # Return the segments in reverse order with extra whitespace from the model.
    values = TRANSLATED[task["source_lang"]]
    return completion([{"id": i, "translation": "  " + values[i] + " "} for i in reversed(range(len(values)))])


@pytest.fixture
def api(tmp_path, monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            task = json.loads(request["messages"][-1]["content"])
            server.requests.append((self.path, self.headers.get("Authorization"), request))
            server.tasks.append(task)
            status, response = server.reply(task)
            data = json.dumps(response).encode()
            self.send_response(status)
            if status == 429:
                self.send_header("Retry-After", "0")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.requests, server.tasks, server.reply = [], [], success
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        settings = dict(INPUT_JSONL=tmp_path / "plan.jsonl", OUTPUT_DIR=tmp_path / "results",
                        MODEL_NAME="translation-test", API_KEY="offline-test-token",
                        API_URL=f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                        CONCURRENCY=3, MAX_ATTEMPTS=2, RETRY_BASE_SECONDS=0, DRY_RUN=False, RETRY_FAILED=False)
        for name, value in settings.items():
            monkeypatch.setattr(t, name, value)
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=3)


def test_only_planned_texts_ordered_by_input_and_local_id(api, capsys):
    rows = examples()
    write_plan(rows)
    original = t.INPUT_JSONL.read_bytes()
    other_started, ru_started = Event(), Event()
    overlapped = []

    def reply(task):
        if task["source_lang"] == "ru":
            ru_started.set()
            overlapped.append(other_started.wait(3))
        else:
            other_started.set()
            overlapped.append(ru_started.wait(3))
        return success(task)

    api.reply = reply
    assert t.main() == 0
    assert len(overlapped) == 3 and all(overlapped)
    assert t.INPUT_JSONL.read_bytes() == original
    assert len(api.tasks) == 3
    for row in rows:
        assert {"source_lang": row["source_lang"], "target_lang": row["target_lang"],
                "items": [{"id": i, "text": x.strip()} for i, x in enumerate(row["texts"])]} in api.tasks
    for path, auth, request in api.requests:
        assert path == "/v1/chat/completions"
        assert request["model"] == t.MODEL_NAME and auth == "Bearer " + t.API_KEY
        body = json.dumps(request, ensure_ascii=False)
        assert not any(r["source_audio"] in body or r["recovery_text"] in body for r in rows)
        assert not any(key in body for key in ("sample_id", "train_line", "translation_turns", "recovery_text"))
    assert lines() == [dict(r, translations=TRANSLATED[r["source_lang"]]) for r in rows]
    report = stats()
    assert report["complete"] and report["plan_rows"] == 3 and report["translation_texts"] == 4
    assert t.main() == 0 and len(api.tasks) == 3
    assert t.API_KEY not in "".join(capsys.readouterr())
    assert all(t.API_KEY.encode() not in f.read_bytes() for f in t.OUTPUT_DIR.iterdir() if f.is_file())


def test_noisy_copy_keeps_its_own_metadata_and_spacing(api):
    first = dict(examples()[2], texts=[" \u00a0入力フォーム最適化と  "], speaker_change_turns=[3])
    noisy = dict(first, sample_id=4, train_line=120, source_audio="/noise/acoustic_cs_000000100.wav",
                 match="unique_clean_basename", translation_turns=[6], speaker_change_turns=[6],
                 recovery_turn=8, extra={"untouched": [1, 2]})
    write_plan([first, noisy])
    assert t.main() == 0
    assert len(api.tasks) == 1 and api.tasks[0]["items"] == [{"id": 0, "text": "入力フォーム最適化と"}]
    assert lines() == [dict(r, translations=[" \u00a0输入表单优化  "]) for r in [first, noisy]]


def test_retry_after_rate_limit(api):
    write_plan(examples()[1:2])
    api.reply = lambda task: (429, {"error": "rate limit"}) if len(api.tasks) == 1 else success(task)
    assert t.main() == 0
    assert len(api.tasks) == 2 and api.tasks[0] == api.tasks[1]
    assert stats()["complete"]


@pytest.mark.parametrize("status", [401, 403])
def test_auth_failure_pauses_then_resumes_with_new_credentials(api, monkeypatch, capsys, status):
    monkeypatch.setattr(t, "CONCURRENCY", 1)
    rows = examples()
    write_plan(rows)

    def reject_second(task):
        if len(api.tasks) == 2:
            return status, {"error": "do not echo " + t.API_KEY}
        return success(task)

    api.reply = reject_second
    assert t.main() == 2
    assert len(api.tasks) == 2
    assert stats()["pending_rows"] == 2 and stats()["failed_rows"] == 0
    assert t.API_KEY not in "".join(capsys.readouterr())
    monkeypatch.setattr(t, "API_KEY", "rotated-test-token")
    api.reply = success
    assert t.main() == 0
    assert len(api.tasks) == 4 and api.tasks[0] not in api.tasks[2:]
    assert lines() == [dict(r, translations=TRANSLATED[r["source_lang"]]) for r in rows]


@pytest.mark.parametrize("defect", ["duplicate", "boolean", "truncated"])
def test_bad_200_response_never_reaches_complete_output(api, monkeypatch, defect):
    monkeypatch.setattr(t, "MAX_ATTEMPTS", 1)
    write_plan(examples()[:1])
    items = [{"id": i, "translation": text} for i, text in enumerate(TRANSLATED["ru"])]
    if defect == "duplicate":
        items[1]["id"] = 0
    if defect == "boolean":
        items[1]["id"] = True  # bool compares equal to integer 1 in Python
    response = completion(items)
    if defect == "truncated":
        response[1]["choices"][0]["finish_reason"] = "length"
    api.reply = lambda _: response
    assert t.main() == 3
    assert not (t.OUTPUT_DIR / "translated.jsonl").exists()
    assert lines("translated.partial.jsonl") == []
    assert len(lines("failures.jsonl")) == 1


def test_equal_source_fragments_different_targets_and_repeated_slots(api):
    turns = dict(translation_turns=[3, 5, 6], texts=["안녕", "안녕", "반갑습니다."], recovery_turn=9,
                 speaker_change_turns=[3], recovery_text="내일 봐요.", source_lang="ko", languages=["ko"])
    rows = [dict(r, **turns) for r in examples()[:2]]
    values = {"zh": ["你好", "你好", "很高兴见到你。"], "en": ["Hi", "Hi", "Nice to meet you."]}

    def reply(task):
        return completion([{"id": i, "translation": x} for i, x in enumerate(values[task["target_lang"]])])

    api.reply = reply
    write_plan(rows)
    assert t.main() == 0
    assert len(api.tasks) == 2
    assert all([item["text"] for item in task["items"]] == turns["texts"] for task in api.tasks)
    assert lines() == [dict(row, translations=values[row["target_lang"]]) for row in rows]


def test_missing_segment_fails_group_and_retry_skips_successes(api, monkeypatch):
    rows = examples()[:2]
    write_plan(rows)
    api.reply = lambda task: completion([{"id": 0, "translation": "在自己手机里。"}]) \
        if task["source_lang"] == "ru" else success(task)
    assert t.main() == 3
    assert not (t.OUTPUT_DIR / "translated.jsonl").exists()
    assert not stats()["complete"]
    assert lines("translated.partial.jsonl") == [dict(rows[1], translations=TRANSLATED["it"])]
    assert [r["sample_id"] for r in lines("failures.jsonl")] == [1]
    assert Counter(x["source_lang"] for x in api.tasks) == {"ru": 2, "it": 1}
    api.reply = success
    assert t.main() == 3 and len(api.tasks) == 3
    monkeypatch.setattr(t, "RETRY_FAILED", True)
    assert t.main() == 0
    assert len(api.tasks) == 4 and api.tasks[-1]["source_lang"] == "ru"
    assert lines() == [dict(r, translations=TRANSLATED[r["source_lang"]]) for r in rows]
    assert not (t.OUTPUT_DIR / "translated.partial.jsonl").exists()
    assert lines("failures.jsonl") == []
    assert stats()["complete"]


@pytest.mark.parametrize("bad", [dict(sample_id=1), dict(texts=["<|WAIT|>"]),
                                 dict(recovery_turn=21), dict(languages=["it", "ar"])])
def test_input_rejected_before_first_call(api, bad):
    rows = examples()
    rows[1].update(bad)
    write_plan(rows)
    assert t.main() == 2
    assert not api.tasks


def test_offline_preflight_and_changed_plan(api, monkeypatch):
    rows = examples()
    write_plan(rows)
    with monkeypatch.context() as m:
        m.setattr(t, "API_KEY", "")
        m.setattr(t, "DRY_RUN", True)
        assert t.main() == 0
        assert not api.tasks and not (t.OUTPUT_DIR / "state.sqlite3").exists()
    assert t.main() == 0
    previous = lines()
    write_plan(rows[:1])
    assert t.main() != 0
    assert lines() == previous and len(api.tasks) == 3
