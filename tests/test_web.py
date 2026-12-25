"""Fourth model/tokenizer, streaming state, and browser transport contracts."""
import base64
from io import BytesIO
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import wave

import numpy as np
import pytest

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))

from omnicommit_asr.runtime.media import MediaCursor
from omnicommit_asr.runtime.streaming import ContextBudgetError, GenerationTruncated, ReplayBackend
from omnicommit_asr.protocol import EOS, WAIT, get_protocol
from omnicommit_asr.service_backend import read_export_protocol, validate_manifest
from omnicommit_asr.service_session import ASRStreamOptions, ASRStreamSession
from omnicommit_asr.service_web import create_app


class Recorder(ReplayBackend):
    def generate(self, messages, audios):
        self.messages = messages
        self.lengths = list(map(len, audios))
        return super().generate(messages, audios)


def client_for(backend):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    return TestClient(create_app(lambda: backend, ASRStreamOptions(protocol="plain", chunk_seconds=.8)))


def start(ws, kind, **kwargs):
    ws.send_json({"type": "start", "sample_rate": 16000, "source_kind": kind, **kwargs})
    ready = ws.receive_json()
    assert ready["protocol"] == "fourth"
    return ready


@pytest.mark.parametrize("number_format", ["normalized", "verbatim"])
@pytest.mark.parametrize("protocol", ["speaker", "explicit", "plain"])
def test_web_and_http_send_the_entity_prompt(protocol, number_format):
    from fastapi.testclient import TestClient
    from omnicommit_asr.http_service import create_app as create_http_app

    instruction = (
        "Transcribe speech exactly as spoken. Always follow the language of the current speech, "
        "regardless of the language of previous transcripts. Preserve all language switches. "
        "Never translate or paraphrase.\n\n"
    )
    if protocol == "plain":
        instruction += "Output new text directly and use <|WAIT|> when no text is ready. "
    else:
        instruction += "Use <|DIRECT|> for new text and <|WAIT|> when no text is ready. "
    if protocol == "speaker":
        instruction += "Insert <|SPK_CHANGE|> when the speaker or language changes. Use digits for numbers."
    else:
        instruction += "Use digits for numbers." if number_format == "normalized" else "Preserve spoken numbers."
    instruction += (
        " A user turn may start with an Entity Reference list. It is a hint only: use a listed word only "
        "when it is spoken and sounds like it, never copy a listed word that is not spoken."
    )
    expected = {"role": "system", "content": instruction}
    options = ASRStreamOptions(protocol=protocol, number_format=number_format)
    pcm = bytes(32000)
    for policy in ("single_pass", "http"):
        web = Recorder([WAIT])
        app = create_app(lambda: web, options, decode_policy=policy)
        with TestClient(app) as client, client.websocket_connect("/stream") as ws:
            assert client.get("/health").json()["system_prompt"] == instruction
            assert start(ws, "microphone")["system_prompt"] == instruction
            ws.send_bytes(pcm)
            assert ws.receive_json()["action"] == "WAIT"
            assert web.messages[0] == expected

    http = Recorder([WAIT, WAIT])
    with TestClient(create_http_app(lambda: http, options)) as client:
        assert client.get("/health").json()["system_prompt"] == instruction
        for turn in (1, 2):
            response = client.post("/v1/meetings/test/chunks", content=pcm, headers={"Content-Type": "audio/pcm"})
            assert response.status_code == 200
            assert http.messages[0] == expected
            assert [m["content"] for m in http.messages if m["role"] == "user"] == ["<audio>"] * turn


@pytest.mark.parametrize("kind", ["microphone", "system"])
def test_web_incremental_text_and_eos(kind):
    backend = Recorder(["中文。Let's", " meet.", WAIT, WAIT])
    with client_for(backend) as client:
        assert client.get("/health").json()["chunk_seconds"] == .8
        assert 'value="system"' in client.get("/").text
        with client.websocket_connect("/stream") as ws:
            start(ws, kind, include_turn_audio=True)
            for op in ("reference", "correct_segment", "merge_speakers", "rename_speaker"):
                ws.send_json({"type": "control", "op": op})
                assert ws.receive_json()["type"] == "control_error"
            for expected, frames in [("中文。Let's", 12800), (" meet.", 12800), (WAIT, 16)]:
                ws.send_bytes(bytes(frames * 2))
                result = ws.receive_json()
                assert result["type"] == "result" and result["text"] == expected
                assert result["action"] == ("WAIT" if expected == WAIT else "DIRECT")
                assert result["reference_speakers"] == result["new_segments"] == []
                assert "audio_pcm16_b64" not in result  # Live clients already hold the transmitted bytes.
            assert backend.lengths[-1] == 8000
            ws.send_json({"type": "end"})
            assert ws.receive_json()["text"] == WAIT
            assert backend.messages[0]["content"] == get_protocol("plain").system_prompt("normalized")
            assert [m["content"] for m in backend.messages[1:]] == [
                "<audio>", "中文。Let's", "<audio>", " meet.", "<audio>", WAIT, EOS]


def test_file_chunks_release_only_after_the_full_source_frame():
    # At 44.1 kHz the first 101 ms ends between frames 4454 and 4455.
    upload = SimpleNamespace(ready=True, claimed=True, sample_rate=44100, samples=44100)
    cursor = MediaCursor(upload)
    assert cursor.next_chunk(4454 / 44100, .101) is None
    assert cursor._chunk_end_offset(.101) == 4455


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
@pytest.mark.parametrize("include_audio", [False, True])
def test_file_turn_audio_matches_released_input_and_excludes_tail_padding(include_audio):
    # Start inside the source file; both blocks have distinct, non-constant sample values.
    samples = np.arange(16000, dtype="<i2") - 8000
    wav = BytesIO()
    with wave.open(wav, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(samples.tobytes())
    backend = Recorder([WAIT, "Back.", WAIT])
    with client_for(backend) as client:
        upload = client.post("/api/media", content=wav.getvalue()).json()
        with client.websocket_connect("/stream") as ws:
            opts = {"include_turn_audio": True} if include_audio else {}
            start(ws, "file", media_id=upload["media_id"], file_start_seconds=.125, file_end_seconds=.975, **opts)
            ws.send_json({"type": "file_next", "release_seconds": .2})
            assert ws.receive_json() == {"type": "file_wait"}
            for turn, (begin, end, action) in enumerate([(2000, 14800, "WAIT"), (14800, 15600, "DIRECT")], 1):
                ws.send_json({"type": "file_next", "release_seconds": end / 16000})
                row = ws.receive_json()
                assert (row["turn"], row["action"]) == (turn, action)
                assert (row["source_start_seconds"], row["source_end_seconds"]) == (begin / 16000, end / 16000)
                assert row["start_seconds"] == pytest.approx((begin - 2000) / 16000)
                if include_audio:
                    assert base64.b64decode(row["audio_pcm16_b64"], validate=True) == samples[begin:end].tobytes()
                else:
                    assert "audio_pcm16_b64" not in row
            assert backend.lengths[-1] == 8000  # 50 ms actual speech is padded to 500 ms at model input.
            ws.send_json({"type": "end"})
            eos = ws.receive_json()
            assert eos["event"] == "end_of_audio" and "audio_pcm16_b64" not in eos


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_file_upload_playback_gate_and_stop_at_zero():
    backend = Recorder(["日语。", "Über.", WAIT])
    with client_for(backend) as client:
        assert client.post("/api/media", content=b"").status_code == 400
        wav = BytesIO()
        with wave.open(wav, "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", ""))
            audio.writeframes(bytes(16000 * 2))
        for stop_at_zero in (True, False):
            upload = client.post("/api/media", content=wav.getvalue())
            assert upload.status_code == 200
            with client.websocket_connect("/stream") as ws:
                start(ws, "file", media_id=upload.json()["media_id"])
                if stop_at_zero:
                    ws.send_json({"type": "file_next", "release_seconds": 0, "final": True})
                    assert ws.receive_json()["type"] == "file_done"
                    ws.send_json({"type": "end"})
                    assert ws.receive_json()["type"] == "file_end_empty"
                else:
                    ws.send_json({"type": "file_next", "release_seconds": .79})
                    assert ws.receive_json()["type"] == "file_wait"
                    for release, expected in [(.8, "日语。"), (1., "Über.")]:
                        ws.send_json({"type": "file_next", "release_seconds": release})
                        assert ws.receive_json()["text"] == expected
                    ws.send_json({"type": "end"})
                    assert ws.receive_json()["text"] == WAIT


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_file_range_uses_negotiated_window_relative_to_range_start():
    wav = BytesIO()
    with wave.open(wav, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(bytes(10 * 16000 * 2))
    from fastapi.testclient import TestClient
    with TestClient(create_app(ReplayBackend, ASRStreamOptions(protocol="plain", chunk_seconds=1))) as client:
        upload = client.post("/api/media", content=wav.getvalue()).json()
        with client.websocket_connect("/stream") as ws:
            ws.send_json(dict(type="start", sample_rate=16000, source_kind="file", media_id=upload["media_id"],
                              file_start_seconds=4, file_end_seconds=9, window_seconds=3, discard_seconds=2))
            ready = ws.receive_json()
            assert (ready["file_start_seconds"], ready["window_seconds"], ready["discard_seconds"]) == (4, 3, 2)
            for turn, head in enumerate([0, 0, 0, 2, 2], 1):
                ws.send_json(dict(type="file_next", release_seconds=4 + turn))
                row = ws.receive_json()
                assert (row["window_start_seconds"], row["end_seconds"], row["source_end_seconds"]) == (head, turn, 4 + turn)
            ws.send_json({"type": "end"})
            assert ws.receive_json()["window_start_seconds"] == 2


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_file_gap_keeps_websocket_open_and_reports_whole_source_interval():
    class Capped:
        replies = iter(["Before", WAIT, None, " after.", WAIT])
        def generate(self, messages, audios):
            text = next(self.replies)
            if text is None:
                raise GenerationTruncated("vLLM", 8, 50, 8, 4096)
            return text

    wav = BytesIO()
    with wave.open(wav, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(bytes(8 * 16000 * 2))
    from fastapi.testclient import TestClient
    with TestClient(create_app(Capped, ASRStreamOptions(protocol="plain", chunk_seconds=1))) as client:
        upload = client.post("/api/media", content=wav.getvalue()).json()
        with client.websocket_connect("/stream") as ws:
            start(ws, "file", media_id=upload["media_id"], file_start_seconds=4, file_end_seconds=8)
            rows = []
            for release in (5, 6, 7, 8):
                ws.send_json(dict(type="file_next", release_seconds=release))
                rows.append(ws.receive_json())
            assert [r["action"] for r in rows] == ["DIRECT", "WAIT", None, "DIRECT"]
            assert rows[3]["display_text"] == " after."
            gap = rows[2]["truncation"]
            assert "retry" not in gap
            assert (gap["start_seconds"], gap["end_seconds"]) == (1, 3)
            assert (gap["source_start_seconds"], gap["source_end_seconds"]) == (5, 7)
            assert rows[2]["source_start_seconds"] == 6 and rows[3]["source_end_seconds"] == 8
            ws.send_json({"type": "end"})
            assert ws.receive_json()["text"] == WAIT


def test_silence_compaction_and_voiced_pending_guard():
    opts = ASRStreamOptions(protocol="plain", chunk_seconds=.8, context_policy="rolling", recent_seconds=.8, max_context_seconds=2.4, max_pending_seconds=2.4)
    session = ASRStreamSession(ReplayBackend(), opts)
    for _ in range(2250):  # 30 minutes of digital silence
        event = session.step(np.zeros(12800, dtype=np.float32))
    assert event["retained_audio_seconds"] <= 2.4 + 1e-8
    assert session.step(end_of_audio=True)["text"] == WAIT
    voiced = ASRStreamSession(ReplayBackend(), opts)
    for _ in range(3):
        voiced.step(np.full(12800, .05, dtype=np.float32))
    with pytest.raises(ContextBudgetError):
        voiced.step(np.full(12800, .05, dtype=np.float32))


def test_wrong_protocol_tokenizer_is_rejected(tmp_path):
    class Tokenizer:
        all_special_tokens = [WAIT]

        def __len__(self): return 16

        def encode(self, *args, **kwargs): return [15]

    inventory = tmp_path / "tokens.txt"
    inventory.write_text(WAIT + "\n", encoding="utf8")
    tokens, metadata = read_export_protocol(inventory)
    manifest = {**metadata, "tokens": tokens, "token_ids": {WAIT: 15}, "tokenizer_length": 16}
    assert validate_manifest(Tokenizer(), manifest) == {WAIT}
    with pytest.raises(ValueError, match="supported protocol manifest"):
        validate_manifest(Tokenizer(), {**manifest, "schema_version": 2})
    with pytest.raises(ValueError, match="mismatch"):
        validate_manifest(Tokenizer(), {**manifest, "token_ids": {WAIT: 14}})
    inventory.write_text(WAIT + "\n<en>\n<spk1>\n", encoding="utf8")
    with pytest.raises(ValueError, match="exactly"):
        read_export_protocol(inventory)
