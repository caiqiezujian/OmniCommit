"""Check HTTP audio capture from the eleventh consecutive model WAIT onward."""
import base64
import json
from pathlib import Path
import sys
import time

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
    assert not (folder / ".audios-pending").exists()
    assert sorted(folder.rglob("*.wav")) == expected
    return expected


@pytest.mark.parametrize("mode", ["readable", "detailed"])
def test_default_keeps_journal_without_writing_audio_after_threshold(tmp_path, mode):
    model = ReplayBackend([WAIT] * 12 + [DIRECT + "继续", WAIT])
    samples = np.linspace(-.5, .5, RATE, dtype="<f4")
    with client_for(tmp_path, model, event_log_mode=mode) as client:
        assert client.get("/health").json()["save_wait_audio"] is False
        post(client, "no-save", np.tile(samples, 6))
        post(client, "no-save", np.tile(samples, 6))
        post(client, "no-save", samples, expected="继续")
        end(client, "no-save")

    folder = session_folder(tmp_path, "no-save")
    assert {p.name for p in folder.iterdir()} == ({"events.jsonl", "trace.jsonl"} if mode == "detailed" else {"events.jsonl"})
    rows = events(folder, "逐轮")
    assert [row["连续WAIT轮数"] for row in rows[:-1]] == list(range(1, 13))
    assert rows[-1]["模型正文"] == "继续"
    expected_level = round(10 * np.log10(np.mean(samples ** 2)), 1)
    assert all(row["音量RMS_dBFS"] == pytest.approx(expected_level) for row in rows)
    assert all("音频SHA256" not in row and "音频文件" not in row for row in rows)
    assert not events(folder, "开始保存音频")


@pytest.mark.parametrize("mode", ["readable", "detailed"])
def test_eleventh_wait_captures_only_new_model_audio_including_padded_tail(tmp_path, mode):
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
    with client_for(tmp_path, model, event_log_mode=mode, save_wait_audio=True) as client:
        assert client.get("/health").json()["save_wait_audio"] is True
        post(client, "padded", samples[:3 * RATE + 37])
        post(client, "padded", samples[3 * RATE + 37:])
        folder = session_folder(tmp_path, "padded")
        assert len(model.blocks) == 10
        assert_recordings(folder, [])
        assert {p.name for p in folder.iterdir()} == ({"events.jsonl", "trace.jsonl"} if mode == "detailed" else {"events.jsonl"})
        end(client, "padded")

    path, = assert_recordings(folder, [11])
    assert len(model.blocks) == 11
    tail = model.blocks[-1]
    assert len(tail) > 13
    np.testing.assert_array_equal(tail[:13], samples[-13:])
    assert not np.any(tail[13:])
    rows = events(folder, "逐轮")
    assert [row["连续WAIT轮数"] for row in rows] == list(range(1, 12))
    trigger, = events(folder, "开始保存音频")
    assert (trigger["触发轮"], trigger["连续WAIT轮数"]) == (11, 11)
    assert all("音频文件" not in row for row in rows[:-1])
    row = rows[-1]
    assert row["音频文件"] == path.relative_to(folder).as_posix()
    assert (row["操作"], row["动作"], row["模型正文"]) == ("收尾", "WAIT", "")
    assert row["新增音频_s"] == pytest.approx([10., 10. + 13 / RATE])
    assert not events(folder, "收尾轮")
    assert row["音量RMS_dBFS"] == pytest.approx(10 * np.log10(np.mean(samples[-13:] ** 2)), abs=.051)
    with sf.SoundFile(path) as wav:
        assert (wav.format, wav.subtype, wav.samplerate, wav.channels) == ("WAV", "FLOAT", RATE, 1)
        np.testing.assert_array_equal(wav.read(dtype="float32"), tail)


def test_late_trigger_after_rotation_starts_at_that_turn_and_keeps_future_direct(tmp_path):
    samples = np.repeat(np.arange(1, 76, dtype="<f4") / 80, RATE)
    texts = [f"A{i}" for i in range(61)]
    after = ["B1", "B2", "B3"]
    replies = [DIRECT + t for t in texts] + [WAIT] * 11 + [DIRECT + t for t in after] + [WAIT]
    with client_for(tmp_path, ReplayBackend(replies), save_wait_audio=True) as client:
        for second in range(0, 60, 5):
            post(client, "long", samples[second * RATE:(second + 5) * RATE], expected="".join(texts[second:second + 5]))
        post(client, "long", samples[60 * RATE:61 * RATE], expected=texts[60])
        post(client, "long", samples[61 * RATE:66 * RATE])
        post(client, "long", samples[66 * RATE:71 * RATE])
        folder = session_folder(tmp_path, "long")
        assert {p.name for p in folder.iterdir()} == {"events.jsonl"}
        post(client, "long", samples[71 * RATE:72 * RATE])
        assert_recordings(folder, [72])
        post(client, "long", samples[72 * RATE:], expected="".join(after))
        end(client, "long")
        paths = assert_recordings(folder, range(72, 76))

    trigger, = events(folder, "开始保存音频")
    assert (trigger["触发轮"], trigger["连续WAIT轮数"]) == (72, 11)
    rows = events(folder, "逐轮")
    assert (rows[60]["本轮移出窗口_s"], rows[60]["窗口起点_s"]) == (50, 50)
    assert all("音频文件" not in row for row in rows[:71])
    assert [r["音频文件"] for r in rows[71:]] == [p.relative_to(folder).as_posix() for p in paths]
    assert [(r["包"], r["动作"], r["模型正文"]) for r in rows[71:]] == [(16, "WAIT", "")] + [(17, "DIRECT", t) for t in after]
    for i, path in enumerate(paths, start=71):
        block, rate = sf.read(path, dtype="float32")
        assert rate == RATE
        np.testing.assert_array_equal(block, samples[i * RATE:(i + 1) * RATE])
        assert rows[i]["轮"] == i + 1 and rows[i]["新增音频_s"] == [i, i + 1]
        assert rows[i]["音量RMS_dBFS"] == pytest.approx(10 * np.log10(np.mean(block ** 2)), abs=.051)


def test_punctuation_edit_cannot_trigger_capture_and_a_trigger_is_sticky(tmp_path):
    replies = [DIRECT + "One"] + [WAIT] * 10 + [DIRECT + "."] + [WAIT] * 11 + [DIRECT + "Two"] + [WAIT] * 12
    five = np.zeros(5 * RATE, dtype="<f4")
    with client_for(tmp_path, ReplayBackend(replies), packet_period_to_comma=True, save_wait_audio=True) as client:
        post(client, "reset", five[:RATE], expected="One")
        post(client, "reset", five)
        post(client, "reset", five)
        folder = session_folder(tmp_path, "reset")
        post(client, "reset", five[:RATE], tail_silence=.03)
        assert client.get(BASE + "reset/result").json()["turns"][0]["action"] == "WAIT"
        assert not (folder / "audios").exists()
        post(client, "reset", five)
        post(client, "reset", five)
        assert not (folder / "audios").exists()
        post(client, "reset", five[:2 * RATE], expected=" Two")
        assert_recordings(folder, range(23, 25))
        post(client, "reset", five)
        post(client, "reset", five)
        post(client, "reset", five[:RATE])
        end(client, "reset")
        assert_recordings(folder, range(23, 36))
    trigger, = events(folder, "开始保存音频")
    assert trigger["触发轮"] == 23


def test_gap_breaks_ten_waits_and_empty_flush_does_not_trigger_capture(tmp_path):
    class GapOnEleventh(ReplayBackend):
        def generate(self, messages, audios):
            if messages[-1]["content"] == "<audio>" and len(audios) == 11:
                raise GenerationTruncated("vLLM", 8, 60, 8, 4096)
            return super().generate(messages, audios)

    five = np.zeros(5 * RATE, dtype="<f4")
    with client_for(tmp_path, GapOnEleventh(), save_wait_audio=True) as client:
        post(client, "gap", five)
        post(client, "gap", five)
        post(client, "gap", five[:RATE])
        gap, = client.get(BASE + "gap/result").json()["gaps"]
        assert gap["turn"] == 11
        post(client, "gap", five)
        post(client, "gap", five)
        end(client, "gap")
        assert {p.name for p in session_folder(tmp_path, "gap").iterdir()} == {"events.jsonl"}


def test_only_a_gap_after_trigger_is_saved(tmp_path):
    class MarkedGaps(ReplayBackend):
        def generate(self, messages, audios):
            if messages[-1]["content"] == "<audio>" and audios[-1][0] < 0:
                raise GenerationTruncated("vLLM", 8, 60, 8, 4096)
            return super().generate(messages, audios)

    five = np.full(5 * RATE, .125, dtype="<f4")
    with client_for(tmp_path, MarkedGaps(), save_wait_audio=True) as client:
        post(client, "gaps", -five[:RATE])
        post(client, "gaps", five)
        post(client, "gaps", five)
        post(client, "gaps", five[:RATE])
        folder = session_folder(tmp_path, "gaps")
        post(client, "gaps", -five[:7])
        end(client, "gaps")

    paths = assert_recordings(folder, [12, 13])
    partial, rate = sf.read(paths[-1], dtype="float32")
    assert rate == RATE and len(partial) == RATE // 2
    np.testing.assert_array_equal(partial[:7], -five[:7])
    assert not partial[7:].any()
    gap_turns = [row for row in events(folder, "逐轮") if row["动作"] == "解码缺口"]
    assert [row["轮"] for row in gap_turns] == [1, 13]
    assert "音频文件" not in gap_turns[0]
    last = gap_turns[-1]
    assert (last["音频文件"], last["模型正文"], last["操作"]) == ("audios/turn-000013.wav", "", "收尾")
    assert last["新增音频_s"] == pytest.approx([12., 12. + 7 / RATE])
    assert last["音量RMS_dBFS"] == pytest.approx(20 * np.log10(.125), abs=.051)


@pytest.mark.parametrize("termination", ["end", "expire", "shutdown", "failure"])
def test_healthy_session_never_creates_audio_on_disk(tmp_path, termination):
    model = ReplayBackend([WAIT, "invalid model reply"] if termination == "failure" else None)
    options = {"idle_timeout_seconds": .1} if termination == "expire" else {}
    audio = np.ones(RATE, dtype="<f4")
    with client_for(tmp_path, model, save_wait_audio=True, **options) as client:
        post(client, "healthy", audio)
        folder = session_folder(tmp_path, "healthy")
        assert {p.name for p in folder.iterdir()} == {"events.jsonl"}
        if termination == "end":
            end(client, "healthy")
        elif termination == "expire":
            time.sleep(.15)
            assert client.get(BASE + "healthy/result").status_code == 410
        elif termination == "failure":
            data = base64.b64encode(audio).decode("ascii")
            response = client.post(BASE + "healthy/chunks", json={"data": data})
            assert response.status_code == 200 and response.headers["X-ASR-Gap-Count"] == "1"
        if termination != "shutdown":
            assert {p.name for p in folder.iterdir()} == {"events.jsonl"}
    assert {p.name for p in folder.iterdir()} == {"events.jsonl"}


def test_interleaved_meetings_track_waits_independently(tmp_path):
    five = np.full(5 * RATE, .125, dtype="<f4")
    with client_for(tmp_path, ReplayBackend(), save_wait_audio=True) as client:
        post(client, "first", five)
        post(client, "second", -five)
        post(client, "first", five)
        post(client, "second", -five)
        first = session_folder(tmp_path, "first")
        second = session_folder(tmp_path, "second")
        assert_recordings(first, [])
        assert_recordings(second, [])
        post(client, "first", five[:RATE])
        assert_recordings(first, [11])
        end(client, "second")
        assert_recordings(second, [])
        end(client, "first")

    # A later session reusing a meeting ID starts counting from zero.
    with client_for(tmp_path, ReplayBackend(), save_wait_audio=True) as client:
        post(client, "first", -five)
        end(client, "first")
    other, = [p.parent for p in (tmp_path / "first").glob("*/events.jsonl") if p.parent != first]
    assert_recordings(other, [])
    assert_recordings(first, [11])


def test_identical_audio_has_matching_turn_levels_across_wait_and_direct_meetings(tmp_path):
    texts = [f"word{i}" for i in range(11)]
    replies = [DIRECT + t for t in texts] + [WAIT] * 11
    samples = np.linspace(-.7, .9, 11 * RATE, dtype="<f4")
    with client_for(tmp_path, ReplayBackend(replies), save_wait_audio=True) as client:
        post(client, "direct", samples[:5 * RATE], expected="".join(texts[:5]))
        post(client, "direct", samples[5 * RATE:], expected="".join(texts[5:]))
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
    for field in ("轮", "新增音频_s", "音量RMS_dBFS"):
        assert [row[field] for row in direct_turns] == [row[field] for row in wait_turns]
    assert_recordings(direct, [])
    assert_recordings(wait, [11])


def test_unwritable_audio_directory_preserves_transcription_and_reports_error(tmp_path, caplog):
    replies = [WAIT] * 11 + [DIRECT + "Still here.", WAIT]
    five = np.zeros(5 * RATE, dtype="<f4")
    with client_for(tmp_path, ReplayBackend(replies), save_wait_audio=True) as client:
        post(client, "blocked", five)
        post(client, "blocked", five)
        folder = session_folder(tmp_path, "blocked")
        (folder / "audios").write_text("occupied", encoding="utf-8")
        post(client, "blocked", five[:2 * RATE], expected="Still here.")
        end(client, "blocked")

    eleventh = events(folder, "逐轮")[10]
    assert eleventh["连续WAIT轮数"] == 11 and "音频文件" not in eleventh
    assert (folder / "audios").read_text(encoding="utf-8") == "occupied"
    assert_recordings(folder, [])
    errors = [json.loads(record.getMessage()) for record in caplog.records
              if record.name == "fourth_asr.http_requests"]
    assert any(error["event"] == "debug_archive_error" and error["meeting_id"] == "blocked" for error in errors)


def test_triggered_meeting_records_audio_for_failed_decode_with_interval(tmp_path):
    model = ReplayBackend([WAIT] * 11 + ["invalid model reply"])
    audio = np.linspace(-.75, .625, RATE, dtype="<f4")
    with client_for(tmp_path, model, save_wait_audio=True) as client:
        post(client, "error", np.tile(audio, 6))
        post(client, "error", np.tile(audio, 5))
        data = base64.b64encode(audio).decode("ascii")
        response = client.post(BASE + "error/chunks", json={"data": data})
        assert response.status_code == 200 and response.headers["X-ASR-Gap-Count"] == "1"
    folder = session_folder(tmp_path, "error")
    _, path = assert_recordings(folder, [11, 12])
    failure, = [row for row in events(folder, "逐轮") if row["动作"] == "解码缺口"]
    assert (failure["包"], failure["轮"], failure["新增音频_s"]) == (3, 12, [11, 12])
    assert failure["音频文件"] == path.relative_to(folder).as_posix()
    assert failure["音量RMS_dBFS"] == pytest.approx(10 * np.log10(np.mean(audio ** 2)), abs=.051)
    samples, rate = sf.read(path, dtype="float32")
    assert rate == RATE
    np.testing.assert_array_equal(samples, audio)
