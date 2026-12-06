"""Exercise one WAV through the real Web file protocol and the offline Web iterator."""
import base64
import hashlib
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))
from fourth_asr.protocol import DIRECT, EOS, SPK_CHANGE, WAIT
from fourth_asr.runtime.streaming import GenerationTruncated
from fourth_asr.service_session import FourthStreamOptions
from fourth_asr.service_web import create_app
from fourth_asr.web_file_transcription import iter_web_file_turns


pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Web file upload requires FFmpeg")


def fingerprint(audio):
    return audio.shape, audio.dtype.str, hashlib.sha256(audio.tobytes()).hexdigest()


class ScriptedBackend:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    def generate_with_prefix(self, messages, audios, prefix):
        self.requests.append((prefix, [m.copy() for m in messages], [fingerprint(a) for a in audios]))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return {"text": reply, "prompt_tokens": len(messages)}

    def generate(self, messages, audios):
        return self.generate_with_prefix(messages, audios, "")


class ScriptedSilero:
    def __init__(self, kinds):
        self.kinds = iter(kinds)
        self.frames = []

    def observe(self, audio, *, final):
        self.frames.append((fingerprint(audio), final))
        kind = next(self.kinds)
        return SimpleNamespace(kind=kind, peak_probability=0.97 if kind == "speech" else 0.01)


def make_wav(tmp_path, seconds):
    # Non-16 kHz stereo PCM24 exposes channel mixing, resampling, and requantization.
    rate = 22050
    t = np.arange(rate * seconds + 223, dtype=np.float64) / rate
    path = tmp_path / "meeting.wav"
    sf.write(path, np.column_stack((.2 * np.sin(699 * t), .31 * np.cos(137 * t))), rate, subtype="PCM_24")
    return path


def upload_and_transcribe(app, path):
    events = []
    with TestClient(app) as client:
        response = client.post("/api/media", content=path.read_bytes())
        response.raise_for_status()
        upload = response.json()
        with client.websocket_connect("/stream") as ws:
            ws.send_json({"type": "start", "source_kind": "file", "sample_rate": 16000,
                          "media_id": upload["media_id"], "include_turn_audio": True})
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            for turn in range(1, int(upload["duration_seconds"] / ready["chunk_seconds"]) + 2):
                release = min(turn * ready["chunk_seconds"], upload["duration_seconds"])
                ws.send_json({"type": "file_next", "release_seconds": release,
                              "final": release == upload["duration_seconds"]})
                row = ws.receive_json()
                assert row["type"] == "result", row
                events.append(row)
                if row["file_complete"]:
                    break
            assert events[-1]["file_complete"]
            ws.send_json({"type": "end"})
            events.append(ws.receive_json())
            assert events[-1]["event"] == "end_of_audio"
    return events


def semantic_event(row):
    # Queue and model timings measure distinct executions. The wire can optionally
    # carry the audio for browser playback; model input and detector input are compared separately.
    skip = {"generation_seconds", "queue_wait_seconds", "service_seconds", "realtime_factor", "audio_pcm16_b64"}
    result = {key: value for key, value in row.items() if key not in skip}
    for key in ("silence_gate", "recovery"):
        if key in result:
            result[key] = {name: value for name, value in result[key].items() if name != "seconds"}
    return result


def test_web_and_offline_match_recovery_silence_rollover_and_speaker_parts(tmp_path, monkeypatch):
    path = make_wav(tmp_path, 10)
    replies = [WAIT] * 5 + [DIRECT + "First.", DIRECT + SPK_CHANGE + "Next", DIRECT + " again.",
                            DIRECT + SPK_CHANGE + "Next again."]
    kinds = ["quiet"] + ["speech"] * 7 + ["quiet"] * 3
    web_model, batch_model = ScriptedBackend(replies), ScriptedBackend(replies)
    web_gate, batch_gate = ScriptedSilero(kinds), ScriptedSilero(kinds)
    monkeypatch.setattr("fourth_asr.silero_vad.SileroVadModel",
                        lambda *args, **kwargs: SimpleNamespace(new_stream=lambda: web_gate))
    options = FourthStreamOptions(enable_recovery=True, window_seconds=8, discard_seconds=2)
    app = create_app(lambda: web_model, options, silero_vad_model="fixture.onnx")
    web = upload_and_transcribe(app, path)
    batch = list(iter_web_file_turns(path, batch_model, options, silence_detector=batch_gate))

    assert [semantic_event(row) for row in batch] == [semantic_event(row) for row in web]
    assert batch_model.requests == web_model.requests
    # The fifth genuine WAIT gets a normal review. The speaker deadline on
    # the quiet tail uses one merged request instead of repeating the words.
    assert [prefix for prefix, _, _ in batch_model.requests] == [""] * 9
    assert web_gate.frames == batch_gate.frames
    assert len(batch_gate.frames) == len(web) - 1
    for (samples, final), row in zip(batch_gate.frames, web[:-1]):
        raw = base64.b64decode(row["audio_pcm16_b64"])
        assert samples == fingerprint(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.)
        assert final == row["file_complete"]

    assert [row["silence_gate"]["decision"] for row in batch] == (
        ["skip"] + ["speech"] * 7 + ["speaker_review", "skip", "skip", "end_quiet"])
    assert batch[5]["recovery"]["status"] == "accepted" and batch[5]["src"] == "First."
    assert batch[6]["transcript_parts"] == [{"text": "Next", "speaker_change": True}]
    assert batch[7]["transcript_parts"] == [{"text": " again.", "speaker_change": False}]
    assert batch[6]["src"] == batch[7]["src"] == "" and batch[8]["src"] == "Next again."
    assert "".join(row["src"] for row in batch) == "First.Next again."
    assert any(row["discarded_seconds"] > 0 for row in batch)
    assert batch[-2]["source_end_seconds"] == 10 + 223 / 22050
    assert len(base64.b64decode(web[-2]["audio_pcm16_b64"])) < 2 * 8000
    assert batch[-1]["text"] == WAIT


def test_web_and_offline_match_capped_tokens_gap_reset_and_final_wait(tmp_path):
    path = make_wav(tmp_path, 3)

    def cutoff():
        return GenerationTruncated("fixture", 512, 87, 512, 4352)

    def backend():
        return ScriptedBackend([DIRECT + "Start.", cutoff(), cutoff(), DIRECT + "Resume.", WAIT, WAIT])

    web_model, batch_model = backend(), backend()
    options = FourthStreamOptions(enable_recovery=False)
    web = upload_and_transcribe(create_app(lambda: web_model, options), path)
    batch = list(iter_web_file_turns(path, batch_model, options))

    assert [semantic_event(row) for row in batch] == [semantic_event(row) for row in web]
    assert batch_model.requests == web_model.requests
    assert batch[1]["truncation"]["status"] == "gap"
    assert batch[1]["truncation"]["source_start_seconds"] == 1.
    assert batch[1]["truncation"]["source_end_seconds"] == 2.
    assert batch[1]["display_text"] == "" and batch[2]["display_text"] == "Resume."
    assert len(batch_model.requests[3][1]) == 2  # Only system and current audio after a gap.
    assert batch_model.requests[-1][1][-1]["content"] == EOS
    assert batch[-1]["action"] == "WAIT"
