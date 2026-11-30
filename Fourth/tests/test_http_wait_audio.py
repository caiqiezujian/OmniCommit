"""Check which model-input WAVs a long WAIT streak leaves in the meeting journal."""
import base64
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.http_service import create_app
from fourth_asr.protocol import DIRECT, WAIT
from fourth_asr.runtime.streaming import GenerationTruncated, ReplayBackend
from fourth_asr.service_session import FourthStreamOptions


RATE = 16000
BASE = "/v1/meetings/"


def client_for(root, model, **settings):
    options = FourthStreamOptions(chunk_seconds=1, window_seconds=60, discard_seconds=50)
    return TestClient(create_app(lambda: model, options, debug_dir=root, **settings))


def post(client, meeting, samples, expected="", **metadata):
    data = base64.b64encode(samples.astype("<f4", copy=False).tobytes()).decode("ascii")
    response = client.post(BASE + meeting + "/chunks", json={"data": data, **metadata})
    assert response.status_code == 200, response.text
    assert response.json() == {"src": expected}


def end(client, meeting):
    response = client.post(BASE + meeting + "/end")
    assert response.status_code == 200, response.text
    assert response.json() == {"src": ""}


def session_folder(root, meeting):
    journal, = (root / meeting).glob("*/events.jsonl")
    return journal.parent


def events(folder, kind):
    rows = (json.loads(line) for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines())
    return [row for row in rows if row["事件"] == kind]


def assert_recordings(folder, turns):
    expected = [folder / "audios" / f"turn-{turn:06d}.wav" for turn in turns]
    assert sorted(folder.rglob("*.wav")) == expected
    return expected


@pytest.mark.parametrize("mode", ["readable", "detailed"])
def test_eleventh_wait_backfills_exact_model_audio_including_padded_tail(tmp_path, mode):
    class Capture(ReplayBackend):
        def __init__(self):
            super().__init__()
            self.blocks = []

        def generate(self, messages, audios):
            if messages[-1]["content"] == "<audio>":
                self.blocks.append(audios[-1].copy())
            return super().generate(messages, audios)

    model = Capture()
    # A non-aligned upload boundary and sub-PCM16 values expose packet-level saves or quantization.
    samples = np.linspace(-.81, .77, 10 * RATE + 13, dtype="<f4")
    samples[::97] = 1e-9
    with client_for(tmp_path, model, event_log_mode=mode) as client:
        post(client, "padded", samples[:3 * RATE + 37])
        post(client, "padded", samples[3 * RATE + 37:])
        folder = session_folder(tmp_path, "padded")
        assert len(model.blocks) == 10
        assert_recordings(folder, [])
        end(client, "padded")

    paths = assert_recordings(folder, range(1, 12))
    assert len(model.blocks) == len(paths)
    tail = model.blocks[-1]
    assert len(tail) > 13
    np.testing.assert_array_equal(tail[:13], samples[-13:])
    assert not np.any(tail[13:])
    rows = events(folder, "逐轮")
    assert [row["连续WAIT轮数"] for row in rows] == list(range(1, 12))
    assert rows[-1]["回存前序WAIT轮数"] == 10
    assert rows[-1]["音频文件"] == paths[-1].relative_to(folder).as_posix()
    eos, = events(folder, "收尾轮")
    assert "音频文件" not in eos and "音频SHA256" not in eos
    for path, block, row in zip(paths, model.blocks, rows):
        assert row["音频SHA256"] == hashlib.sha256(block.astype("<f4", copy=False).tobytes()).hexdigest()
        with sf.SoundFile(path) as wav:
            assert (wav.format, wav.subtype, wav.samplerate, wav.channels) == ("WAV", "FLOAT", RATE, 1)
            np.testing.assert_array_equal(wav.read(dtype="float32"), block)


def test_capture_continues_across_sixty_second_window_rotation(tmp_path):
    # Give every second a distinct value, including both sides of the context rollover.
    samples = np.repeat(np.arange(1, 63, dtype="<f4") / 64, RATE)
    with client_for(tmp_path, ReplayBackend()) as client:
        for start in range(0, len(samples), 5 * RATE):
            post(client, "long", samples[start:start + 5 * RATE])
            if start == 5 * RATE:
                assert_recordings(session_folder(tmp_path, "long"), [])
        turns = client.get(BASE + "long/result").json()["turns"]
        assert [(turn["turn"], turn["discarded_seconds"]) for turn in turns] == [(61, 50), (62, 0)]
        folder = session_folder(tmp_path, "long")
        paths = assert_recordings(folder, range(1, 63))
        end(client, "long")
        assert_recordings(folder, range(1, 63))

    rotated, last = events(folder, "逐轮")[-2:]
    assert (rotated["轮"], rotated["连续WAIT轮数"], rotated["本轮移出窗口_s"], rotated["窗口起点_s"]) == (61, 61, 50, 50)
    assert last["连续WAIT轮数"] == 62
    for i, path in enumerate(paths):
        block, rate = sf.read(path, dtype="float32")
        assert rate == RATE
        np.testing.assert_array_equal(block, samples[i * RATE:(i + 1) * RATE])


def test_direct_resets_capture_even_when_punctuation_edit_returns_wait(tmp_path):
    replies = [WAIT] * 11 + [DIRECT + "One", DIRECT + "."] + [WAIT] * 11 + [WAIT]
    five = np.zeros(5 * RATE, dtype="<f4")
    with client_for(tmp_path, ReplayBackend(replies), packet_period_to_comma=True) as client:
        post(client, "reset", five)
        post(client, "reset", five)
        post(client, "reset", five[:2 * RATE], expected="One")
        folder = session_folder(tmp_path, "reset")
        assert_recordings(folder, range(1, 12))
        post(client, "reset", five[:RATE], tail_silence=.03)
        assert client.get(BASE + "reset/result").json()["turns"][0]["action"] == "WAIT"
        post(client, "reset", five)
        post(client, "reset", five)
        assert_recordings(folder, range(1, 12))
        post(client, "reset", five[:RATE])
        end(client, "reset")
        assert_recordings(folder, [*range(1, 12), *range(14, 25)])


def test_gap_breaks_ten_waits_and_text_only_eos_cannot_trigger_capture(tmp_path):
    class GapOnEleventh(ReplayBackend):
        def generate(self, messages, audios):
            if messages[-1]["content"] == "<audio>" and len(audios) == 11:
                raise GenerationTruncated("vLLM", 8, 60, 8, 4096)
            return super().generate(messages, audios)

    five = np.zeros(5 * RATE, dtype="<f4")
    with client_for(tmp_path, GapOnEleventh()) as client:
        post(client, "gap", five)
        post(client, "gap", five)
        post(client, "gap", five[:RATE])
        gap, = client.get(BASE + "gap/result").json()["gaps"]
        assert gap["turn"] == 11
        post(client, "gap", five)
        post(client, "gap", five)
        end(client, "gap")
        assert_recordings(session_folder(tmp_path, "gap"), [])


def test_interleaved_meetings_track_waits_independently(tmp_path):
    five = np.full(5 * RATE, .125, dtype="<f4")
    with client_for(tmp_path, ReplayBackend()) as client:
        post(client, "first", five)
        post(client, "second", -five)
        post(client, "first", five)
        post(client, "second", -five)
        first = session_folder(tmp_path, "first")
        second = session_folder(tmp_path, "second")
        assert_recordings(first, [])
        assert_recordings(second, [])
        post(client, "first", five[:RATE])
        assert_recordings(first, range(1, 12))
        end(client, "second")
        assert_recordings(second, [])
        end(client, "first")

    # A later session reusing a meeting ID starts counting from zero.
    with client_for(tmp_path, ReplayBackend()) as client:
        post(client, "first", -five)
        end(client, "first")
    other, = [p.parent for p in (tmp_path / "first").glob("*/events.jsonl") if p.parent != first]
    assert_recordings(other, [])
    assert_recordings(first, range(1, 12))


def test_identical_audio_has_matching_turn_hashes_across_wait_and_direct_meetings(tmp_path):
    replies = [DIRECT + "word"] * 11 + [WAIT] * 13  # Eleven audio WAITs and both EOS replies.
    samples = np.linspace(-.7, .9, 11 * RATE, dtype="<f4")
    with client_for(tmp_path, ReplayBackend(replies)) as client:
        post(client, "direct", samples[:5 * RATE], expected="word" * 5)
        post(client, "direct", samples[5 * RATE:], expected="word" * 6)
        post(client, "wait", samples[:7 * RATE + 41])
        post(client, "wait", samples[7 * RATE + 41:])
        end(client, "direct")
        end(client, "wait")

    direct = session_folder(tmp_path, "direct")
    wait = session_folder(tmp_path, "wait")
    direct_turns = events(direct, "逐轮")
    wait_turns = events(wait, "逐轮")
    assert [row["动作"] for row in direct_turns] == ["DIRECT"] * 11
    assert [row["动作"] for row in wait_turns] == ["WAIT"] * 11
    for field in ("轮", "新增音频_s", "音频SHA256"):
        assert [row[field] for row in direct_turns] == [row[field] for row in wait_turns]
    assert len({row["音频SHA256"] for row in direct_turns}) == 11
    assert_recordings(direct, [])
    assert_recordings(wait, range(1, 12))


def test_unwritable_audio_directory_preserves_transcription_and_reports_error(tmp_path, caplog):
    replies = [WAIT] * 11 + [DIRECT + "Still here.", WAIT]
    five = np.zeros(5 * RATE, dtype="<f4")
    with client_for(tmp_path, ReplayBackend(replies)) as client:
        post(client, "blocked", five)
        post(client, "blocked", five)
        folder = session_folder(tmp_path, "blocked")
        (folder / "audios").write_text("occupied", encoding="utf-8")
        post(client, "blocked", five[:2 * RATE], expected="Still here.")
        end(client, "blocked")

    eleventh = events(folder, "逐轮")[10]
    assert eleventh["回存前序WAIT轮数"] == 0 and "音频文件" not in eleventh
    assert (folder / "audios").read_text(encoding="utf-8") == "occupied"
    assert_recordings(folder, [])
    errors = [json.loads(record.getMessage()) for record in caplog.records
              if record.name == "fourth_asr.http_requests"]
    assert any(error["event"] == "debug_archive_error" and error["meeting_id"] == "blocked" for error in errors)
