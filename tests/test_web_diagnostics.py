"""Single-pass Web experiments. Only the inference engine is simulated."""
from io import BytesIO
import json
from pathlib import Path
import runpy
import shutil
import sys
import wave

from fastapi.testclient import TestClient
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omnicommit_asr.protocol import DIRECT, WAIT, SPK_CHANGE, SPEAKER_SYSTEM_PROMPT
from omnicommit_asr.runtime.streaming import GenerationTruncated, ReplayBackend
from omnicommit_asr.service_session import ASRStreamOptions
from omnicommit_asr.service_web import create_app
from omnicommit_asr.web_settings import parse_web_settings


def start(ws, **fields):
    ws.send_json(dict(type="start", sample_rate=16000, **fields))
    ready = ws.receive_json()
    assert ready["type"] == "ready", ready
    return ready


def end(ws):
    ws.send_json({"type": "end"})
    assert ws.receive_json()["event"] == "end_of_audio"


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_two_windows_trace_actual_context_raw_tokens_and_isolated_wavs(tmp_path):
    prompts = []
    change = DIRECT + SPK_CHANGE + "안녕하세요."

    class Engine(ReplayBackend):
        def generate(self, messages, audios):
            prompts.append([(m["role"], m["content"]) for m in messages])
            result = super().generate(messages, audios)
            result.update(prompt_tokens=112, num_cached_tokens=96, decode_trace={
                "tokens": [{"id": 7, "text": result["text"], "logprob": -0.04,
                            "top": [{"id": 7, "text": result["text"], "logprob": -0.04}]}],
                "generated_tokens": 1, "finish_reason": "stop"})
            return result

    engine = Engine([WAIT, change, WAIT, WAIT, DIRECT + "对" * 10, WAIT, WAIT])
    app = create_app(lambda: engine, ASRStreamOptions(), max_sessions=2, web_log_dir=tmp_path,
                     save_audio=True, token_logprobs=3, model_path="/tmp/model")
    with TestClient(app) as client, client.websocket_connect("/stream") as mic, client.websocket_connect("/stream") as sysaudio:
        info = client.get("/health").json()
        assert info["min_chunk_ms"] == 1000 and info["max_chunk_ms"] == 8000 and info["diagnostic_logging"]
        a = start(mic, chunk_ms=2000, window_seconds=6, discard_seconds=4)
        b = start(sysaudio, source_kind="system", chunk_ms=8000)
        assert (a["chunk_seconds"], b["chunk_seconds"]) == (2., 8.)
        assert a["session_id"] != b["session_id"] and b["session_id"] in b["log_path"]
        mic.send_bytes(bytes(64000))
        assert mic.receive_json()["diagnostics"]["history_turns"] == 0
        sysaudio.send_bytes(bytes(256000))
        result = sysaudio.receive_json()
        assert result["text"] == change and result["diagnostics"]["model_audio_seconds"] == 8
        assert result["diagnostics"]["speaker_changes"] == 1
        for i in range(3):
            mic.send_bytes(bytes(64000))
            row = mic.receive_json()
            if i == 1:
                assert row["diagnostics"]["wait_seconds"] == 6
                assert "连续等待满5秒" in row["diagnostics"]["flags"]
        d = row["diagnostics"]
        assert d["history_start_seconds"] == 4 and d["history_end_seconds"] == 6
        assert d["recent_history"] == [{"turn": 3, "text": WAIT}]
        assert set(d["flags"]) == {"窗口裁剪", "末尾连续重复"}
        assert d["tokens"][0]["top"][0]["logprob"] == -0.04
        assert [v for k, v in prompts[-1] if k == "assistant"] == [WAIT]
        assert row["text"] == DIRECT + "对" * 10 and len(prompts) == 5
        end(mic)
        end(sysaudio)
    folder = tmp_path / a["session_id"]
    assert json.loads((folder / "session.json").read_text("utf-8"))["system_prompt"] == SPEAKER_SYSTEM_PROMPT
    assert json.loads((folder / "summary.json").read_text("utf-8"))["outcome"] == "completed"
    trace = rows(folder / "trace.jsonl")
    assert len(trace) == 5 and trace[3]["diagnostics"] == d
    assert trace[3]["diagnostics"]["cache_hit_ratio"] == round(96 / 112, 5)
    assert rows(folder / "events.jsonl")[3]["原始回复"] == row["text"]
    assert len(list((folder / "audio").glob("*.wav"))) == 4
    with wave.open(str(folder / d["audio_file"])) as wav:
        assert (wav.getnframes(), wav.getframerate()) == (32000, 16000)
    assert len(rows(tmp_path / b["session_id"] / "events.jsonl")) == 2


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_file_session_records_identity_and_unpadded_time_without_audio(tmp_path):
    audio = BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(32000 * 4 + 8000))
    ids = []
    app = create_app(ReplayBackend, ASRStreamOptions(), web_log_dir=tmp_path)
    with TestClient(app) as client:
        for size in (1000, 3000):
            media = client.post("/api/media", content=audio.getvalue()).json()["media_id"]
            with client.websocket_connect("/stream") as ws:
                ready = start(ws, source_kind="file", chunk_ms=size, media_id=media, file_start_seconds=1,
                              source_file="../实验.wav", include_turn_audio=True)
                folder = tmp_path / ready["session_id"]
                meta = json.loads((folder / "session.json").read_text("utf-8"))
                assert meta["source_file"] == "实验.wav" and meta["source_id"]
                ids.append(meta["source_id"])
                for i in range(3000 // size + 1):
                    ws.send_json(dict(type="file_next", release_seconds=4.25))
                    row = ws.receive_json()
                    assert "audio_pcm16_b64" in row
                assert row["file_complete"] and row["source_start_seconds"] == 4
                assert row["source_end_seconds"] == 4.25 and row["diagnostics"]["model_audio_seconds"] == .5
                end(ws)
                assert not (folder / "audio").exists()
                trace = rows(folder / "trace.jsonl")
                assert len(trace) == 3000 // size + 2 and all("audio_pcm16_b64" not in r for r in trace)
    assert ids[0] == ids[1]


def test_gap_does_not_leak_tokens_to_the_next_turn_and_bad_reply_is_logged(tmp_path):
    class Backend(ReplayBackend):
        def generate(self, messages, audios):
            if len(audios) == 2:
                exc = GenerationTruncated("test", 64, 100, 64, 4352, candidate_text=DIRECT + "坏")
                exc.decode_trace = {"tokens": [{"id": 1, "text": "坏"}], "finish_reason": "length"}
                raise exc
            return super().generate(messages, audios)
    backend = Backend([WAIT, DIRECT + " ", "invalid"])
    with TestClient(create_app(lambda: backend, ASRStreamOptions(), web_log_dir=tmp_path)) as client:
        with client.websocket_connect("/stream") as ws:
            folder = tmp_path / start(ws)["session_id"]
            for _ in range(3):
                ws.send_bytes(bytes(32000))
                ws.receive_json()
            ws.send_json({"type": "end"})
            assert ws.receive_json()["type"] == "error"
    logged = rows(folder / "trace.jsonl")
    assert logged[1]["diagnostics"]["tokens"][0]["id"] == 1
    assert logged[1]["diagnostics"]["history_turns"] == 1
    assert logged[2]["diagnostics"]["history_turns"] == 0
    assert "tokens" not in logged[2]["diagnostics"] and logged[2]["text"] == DIRECT + " "
    assert logged[-1]["diagnostics"]["model_reply"] == "invalid"
    assert json.loads((folder / "summary.json").read_text("utf-8"))["outcome"] == "error"


def test_disk_failure_is_visible_and_never_retries_decode(tmp_path):
    bad = tmp_path / "file"
    bad.touch()
    with TestClient(create_app(ReplayBackend, ASRStreamOptions(), web_log_dir=bad)) as client:
        with client.websocket_connect("/stream") as ws:
            assert start(ws)["log_error"]
            ws.send_bytes(bytes(32000))
            result = ws.receive_json()
            assert result["log_error"] and result["text"] == WAIT
            end(ws)
    with pytest.raises(ValueError):
        create_app(ReplayBackend, ASRStreamOptions(), web_log_dir=ROOT / "web" / "exposed")


@pytest.mark.parametrize("size", [True, 999, 8001, 1000.0, "1000"])
def test_browser_cannot_select_unsupported_chunk(size):
    with TestClient(create_app(ReplayBackend, ASRStreamOptions())) as client, client.websocket_connect("/stream") as ws:
        ws.send_json(dict(type="start", sample_rate=16000, chunk_ms=size))
        assert ws.receive_json()["type"] == "error"


def test_startup_reserves_shortest_step_and_largest_pcm_frame(monkeypatch):
    import uvicorn
    seen = {}
    def build(model, **kw):
        seen.update(kw)
        return ReplayBackend()
    def serve(app, **kw):
        assert kw["ws_max_size"] >= 256000
        with TestClient(app) as client:
            assert client.get("/health").json()["chunk_seconds"] == 3
    run = runpy.run_path(str(ROOT / "tools/serve_web.py"))["main"]
    monkeypatch.setitem(run.__globals__, "detect_model_protocol", lambda _: "speaker")
    monkeypatch.setattr("omnicommit_asr.web_tokens.WebVLLMBackend", build)
    monkeypatch.setattr(uvicorn, "run", serve)
    run(["--model", "test", "--chunk-ms", "3000", "--token-logprobs", "3"])
    assert seen["max_audio_seconds"] == 8 and seen["max_audio_turns"] == 120 and seen["token_logprobs"] == 3


@pytest.mark.parametrize("flags", [["--max-chunk-ms", "8001"], ["--token-logprobs", "21"], ["--save-audio"]])
def test_invalid_diagnostic_cli_flags(flags):
    with pytest.raises(SystemExit):
        parse_web_settings(["--backend", "replay", *flags])
