"""Exercise the single-file deployment with no project modules on sys.path."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Thread


def test_standalone_plan_translation_and_resume(tmp_path):
    script = Path(__file__).resolve().parents[1] / "Data-Scripts" / "translate_pipeline.py"
    shutil.copyfile(script, tmp_path / script.name)
    train, stamps = [], []
    for n in range(1, 4):
        path = str(tmp_path / f"sample-{n}.wav")
        texts = [f"History {n}", f"Private answer {n}"]
        refs, messages = [], [{"role": "system", "content": "Transcribe."}]
        for i, text in enumerate(texts):
            payload = dict(path=path, start=i, end=i + 1, input_seconds=1)
            encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
            refs.append("omnicommitaudio:v1:" + encoded)
            messages.extend([dict(role="user", content="<audio>"),
                             dict(role="assistant", content="<|DIRECT|>" + text)])
        train.append(dict(audios=refs, messages=messages))
        stamps.append(dict(audios=[path], timestamps=[
            dict(index=i + 1, language="en", source_text="<en><spk1>" + t,
                 start_ms=i*1000, end_ms=(i+1)*1000) for i, t in enumerate(texts)]))
    for name, rows in [("train.jsonl", train), ("timestamps.jsonl", reversed(stamps))]:
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def run(url=""):
        # -I ignores PYTHONPATH and the working directory. -S also excludes third-party packages.
        program = """
import runpy, sys
main = runpy.run_path('translate_pipeline.py', run_name='standalone')['main']
url = sys.argv[1]
main.__globals__.update(TRAIN_JSONL='train.jsonl', TIMESTAMP_JSONL='timestamps.jsonl',
    OUTPUT_DIR='result', PERCENT=100, DRY_RUN=not url, MODEL_NAME='offline' if url else '',
    API_URL=url, API_KEY='local-only' if url else '')
raise SystemExit(main())
"""
        env = dict(os.environ, NO_PROXY="127.0.0.1", no_proxy="127.0.0.1", TRANSLATION_API_KEY="")
        flags = ["-I", "-X", "utf8"] + ([] if url else ["-S"])
        result = subprocess.run([sys.executable, *flags, "-c", program, url], cwd=tmp_path,
                                env=env, capture_output=True, encoding="utf-8", timeout=20)
        assert result.returncode == 0, result.stdout + result.stderr

    run()
    out = tmp_path / "result"
    plans = [json.loads(x) for x in (out / "input.txt").read_text(encoding="utf-8").splitlines()]
    assert [p["timestamp_line"] for p in plans] == [3, 2, 1]
    assert len(list(out.glob("shards/part-*/input.txt"))) == 16
    assert not (out / "translated.jsonl").exists()

    calls = []
    terms = {"zh": "历史", "ru": "История", "de": "Geschichte", "fr": "Histoire", "ja": "歴史です"}
    names = {"zh": "中文", "ru": "俄语", "de": "德语", "fr": "法语", "ja": "日语"}
    responses = {
        f"原文：History {i}\n请你直接把它翻译成{names[p['target_lang']]}，直接返回我翻译后的结果即可！":
        terms[p["target_lang"]] + f" {i}" for i, p in enumerate(plans, 1)
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(req["messages"])
            content = responses[req["messages"][0]["content"]]
            body = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": content}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
            run(url)
            assert len(calls) == 3
            run(url)
        finally:
            server.shutdown()
            thread.join(timeout=3)
    assert sorted(calls, key=lambda msgs: msgs[0]["content"]) == [
        [{"role": "user", "content": prompt}] for prompt in sorted(responses)]
    assert "Private answer" not in json.dumps(calls)
    rows = [json.loads(x) for x in (out / "translated.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows == [dict(p, translations=[terms[p["target_lang"]] + f" {i}"]) for i, p in enumerate(plans, 1)]
