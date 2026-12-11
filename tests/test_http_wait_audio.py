"""Check HTTP audio capture from the eleventh consecutive model WAIT onward."""
import base64
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnicommit_asr.http_service import create_app
from omnicommit_asr.protocol import DIRECT, WAIT
from omnicommit_asr.runtime.streaming import GenerationTruncated, ReplayBackend
from omnicommit_asr.service_session import ASRStreamOptions


RATE = 16000
BASE = "/v1/meetings/"


def client_for(root, model, **settings):
    options = ASRStreamOptions(chunk_seconds=1, window_seconds=60, discard_seconds=50)
    return TestClient(create_app(lambda: model, options, debug_dir=root, **settings))


def send_test_packets(client, meeting, samples, expected="", **metadata):
    returned = []
    for start in range(0, len(samples), RATE):
        pcm = samples[start:start + RATE].astype("<f4", copy=False)
        data = base64.b64encode(pcm.tobytes()).decode("ascii")
        response = client.post(BASE + meeting + "/chunks", json={"data": data, **metadata})
        assert response.status_code == 200, response.text
        returned.append(response.json()["src"])
    assert "".join(returned) == expected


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
        send_test_packets(client, "no-save", np.tile(samples, 6))
        send_test_packets(client, "no-save", np.tile(samples, 6))
        send_test_packets(client, "no-save", samples, expected="继续")
        end(client, "no-save")

    folder = session_folder(tmp_path, "no-save")
    assert {p.name for p in folder.iterdir()} == ({"events.jsonl", "trace.jsonl"} if mode == "detailed" else {"events.jsonl"})
    rows = events(folder, "逐轮")
    assert [row["连续WAIT轮数"] for row in rows[:-1]] == list(range(1, 13))
    assert rows[-1]["模型正文"] == "继续"
    assert all("音量RMS_dBFS" not in row and "全零音频" not in row for row in rows)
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
    samples = np.linspace(-.81, .77, 10 * RATE + 13, dtype="<f4")
    samples[::97] = 1e-9
    with client_for(tmp_path, model, event_log_mode=mode, save_wait_audio=True) as client:
        send_test_packets(client, "tail", samples[:-13])
        folder = session_folder(tmp_path, "tail")
        assert_recordings(folder, [])
        send_test_packets(client, "tail", samples[-13:])
        end(client, "tail")
    path, = assert_recordings(folder, [11])
    tail = model.blocks[-1]
    np.testing.assert_array_equal(tail[:13], samples[-13:])
    assert not tail[13:].any()
    row = events(folder, "逐轮")[-1]
    assert row["音频文件"] == path.relative_to(folder).as_posix()
    assert row["新增音频_s"] == pytest.approx([10., 10. + 13 / RATE])
    with sf.SoundFile(path) as wav:
        assert (wav.format, wav.subtype, wav.samplerate, wav.channels) == ("WAV", "FLOAT", RATE, 1)
        np.testing.assert_array_equal(wav.read(dtype="float32"), samples[-13:])


def test_late_trigger_after_rotation_starts_at_that_turn_and_keeps_future_direct(tmp_path):
    samples = np.repeat(np.arange(1, 76, dtype="<f4") / 80, RATE)
    texts = [f"A{i}" for i in range(61)]
    after = ["B1", "B2", "B3"]
    replies = [DIRECT + t for t in texts] + [WAIT] * 11 + [DIRECT + t for t in after] + [WAIT]
    with client_for(tmp_path, ReplayBackend(replies), save_wait_audio=True) as client:
        for second in range(0, 60, 5):
            send_test_packets(client, "long", samples[second * RATE:(second + 5) * RATE], expected="".join(texts[second:second + 5]))
        send_test_packets(client, "long", samples[60 * RATE:61 * RATE], expected=texts[60])
        send_test_packets(client, "long", samples[61 * RATE:66 * RATE])
        send_test_packets(client, "long", samples[66 * RATE:71 * RATE])
        folder = session_folder(tmp_path, "long")
        assert {p.name for p in folder.iterdir()} == {"events.jsonl"}
        send_test_packets(client, "long", samples[71 * RATE:72 * RATE])
        assert_recordings(folder, [72])
        send_test_packets(client, "long", samples[72 * RATE:], expected="".join(after))
        end(client, "long")
        paths = assert_recordings(folder, range(72, 76))

    trigger, = events(folder, "开始保存音频")
    assert (trigger["触发轮"], trigger["连续WAIT轮数"]) == (72, 11)
    rows = events(folder, "逐轮")
    assert (rows[60]["本轮移出窗口_s"], rows[60]["窗口起点_s"]) == (50, 50)
    assert all("音频文件" not in row for row in rows[:71])
    assert [r["音频文件"] for r in rows[71:]] == [p.relative_to(folder).as_posix() for p in paths]
    assert [(r["包"], r["动作"], r["模型正文"]) for r in rows[71:]] == [(72, "WAIT", "")] + [(73 + i, "DIRECT", t) for i, t in enumerate(after)]
    for i, path in enumerate(paths, start=71):
        block, rate = sf.read(path, dtype="float32")
        assert rate == RATE
        np.testing.assert_array_equal(block, samples[i * RATE:(i + 1) * RATE])
        assert rows[i]["轮"] == i + 1 and rows[i]["新增音频_s"] == [i, i + 1]


def test_standalone_period_resets_wait_count_and_a_trigger_is_sticky(tmp_path):
    replies = [DIRECT + "One"] + [WAIT] * 10 + [DIRECT + "."] + [WAIT] * 11 + [DIRECT + "Two"] + [WAIT] * 12
    five = np.zeros(5 * RATE, dtype="<f4")
    with client_for(tmp_path, ReplayBackend(replies), save_wait_audio=True) as client:
        send_test_packets(client, "reset", five[:RATE], expected="One")
        send_test_packets(client, "reset", five)
        send_test_packets(client, "reset", five)
        folder = session_folder(tmp_path, "reset")
        send_test_packets(client, "reset", five[:RATE], tail_silence=.03, expected=".")
        assert client.get(BASE + "reset/result").json()["turns"][0]["action"] == "DIRECT"
        assert not (folder / "audios").exists()
        send_test_packets(client, "reset", five)
        send_test_packets(client, "reset", five)
        assert not (folder / "audios").exists()
        send_test_packets(client, "reset", five[:2 * RATE], expected="Two")
        assert_recordings(folder, range(23, 25))
        send_test_packets(client, "reset", five)
        send_test_packets(client, "reset", five)
        send_test_packets(client, "reset", five[:RATE])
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
        send_test_packets(client, "gap", five)
        send_test_packets(client, "gap", five)
        send_test_packets(client, "gap", five[:RATE])
        gap, = client.get(BASE + "gap/result").json()["gaps"]
        assert gap["turn"] == 11
        send_test_packets(client, "gap", five)
        send_test_packets(client, "gap", five)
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
        send_test_packets(client, "gaps", -five[:RATE])
        send_test_packets(client, "gaps", five)
        send_test_packets(client, "gaps", five)
        send_test_packets(client, "gaps", five[:RATE])
        folder = session_folder(tmp_path, "gaps")
        send_test_packets(client, "gaps", -five[:7])
        end(client, "gaps")

    paths = assert_recordings(folder, [12, 13])
    partial, rate = sf.read(paths[-1], dtype="float32")
    assert rate == RATE and len(partial) == 7
    np.testing.assert_array_equal(partial[:7], -five[:7])
    assert not partial[7:].any()
    gap_turns = [row for row in events(folder, "逐轮") if row["动作"] == "解码缺口"]
    assert [row["轮"] for row in gap_turns] == [1, 13]
    assert "音频文件" not in gap_turns[0]
    last = gap_turns[-1]
    assert (last["音频文件"], last["模型正文"], last["包"]) == ("audios/turn-000013.wav", "", 13)
    assert last["新增音频_s"] == pytest.approx([12., 12. + 7 / RATE])


@pytest.mark.parametrize("termination", ["end", "pause_resume", "shutdown", "failure"])
def test_healthy_session_never_creates_audio_on_disk(tmp_path, termination):
    model = ReplayBackend([WAIT, "invalid model reply"] if termination == "failure" else None)
    audio = np.ones(RATE, dtype="<f4")
    with client_for(tmp_path, model, save_wait_audio=True) as client:
        send_test_packets(client, "healthy", audio)
        folder = session_folder(tmp_path, "healthy")
        assert {p.name for p in folder.iterdir()} == {"events.jsonl"}
        if termination == "end":
            response = client.post(BASE + "healthy/end", json={"post_msg_end_msg": True})
            assert response.status_code == 200
        elif termination == "pause_resume":
            end(client, "healthy")
            send_test_packets(client, "healthy", audio)
            assert session_folder(tmp_path, "healthy") == folder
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
        send_test_packets(client, "first", five)
        send_test_packets(client, "second", -five)
        send_test_packets(client, "first", five)
        send_test_packets(client, "second", -five)
        first = session_folder(tmp_path, "first")
        second = session_folder(tmp_path, "second")
        assert_recordings(first, [])
        assert_recordings(second, [])
        send_test_packets(client, "first", five[:RATE])
        assert_recordings(first, [11])
        end(client, "second")
        assert_recordings(second, [])
        end(client, "first")

    # A later session reusing a meeting ID starts counting from zero.
    with client_for(tmp_path, ReplayBackend(), save_wait_audio=True) as client:
        send_test_packets(client, "first", -five)
        end(client, "first")
    other, = [p.parent for p in (tmp_path / "first").glob("*/events.jsonl") if p.parent != first]
    assert_recordings(other, [])
    assert_recordings(first, [11])


def test_identical_audio_has_matching_turn_levels_across_wait_and_direct_meetings(tmp_path):
    texts = [f"word{i}" for i in range(11)]
    replies = [DIRECT + t for t in texts] + [WAIT] * 11
    samples = np.linspace(-.7, .9, 11 * RATE, dtype="<f4")
    with client_for(tmp_path, ReplayBackend(replies), save_wait_audio=True) as client:
        send_test_packets(client, "direct", samples[:5 * RATE], expected="".join(texts[:5]))
        send_test_packets(client, "direct", samples[5 * RATE:], expected="".join(texts[5:]))
        send_test_packets(client, "wait", samples[:7 * RATE])
        send_test_packets(client, "wait", samples[7 * RATE:])
        end(client, "direct")
        end(client, "wait")

    direct = session_folder(tmp_path, "direct")
    wait = session_folder(tmp_path, "wait")
    direct_turns = events(direct, "逐轮")
    wait_turns = events(wait, "逐轮")
    assert [row["动作"] for row in direct_turns] == ["DIRECT"] * 11
    assert [row["动作"] for row in wait_turns] == ["WAIT"] * 11
    for field in ("轮", "新增音频_s"):
        assert [row[field] for row in direct_turns] == [row[field] for row in wait_turns]
    assert_recordings(direct, [])
    assert_recordings(wait, [11])


def test_unwritable_audio_directory_preserves_transcription_and_reports_error(tmp_path, caplog):
    replies = [WAIT] * 11 + [DIRECT + "Still here.", WAIT]
    five = np.zeros(5 * RATE, dtype="<f4")
    with client_for(tmp_path, ReplayBackend(replies), save_wait_audio=True) as client:
        send_test_packets(client, "blocked", five)
        send_test_packets(client, "blocked", five)
        folder = session_folder(tmp_path, "blocked")
        (folder / "audios").write_text("occupied", encoding="utf-8")
        send_test_packets(client, "blocked", five[:2 * RATE], expected="Still here.")
        end(client, "blocked")

    eleventh = events(folder, "逐轮")[10]
    assert eleventh["连续WAIT轮数"] == 11 and "音频文件" not in eleventh
    assert (folder / "audios").read_text(encoding="utf-8") == "occupied"
    assert_recordings(folder, [])
    errors = [json.loads(record.getMessage()) for record in caplog.records
              if record.name == "omnicommit_asr.http_requests"]
    assert any(error["event"] == "debug_archive_error" and error["meeting_id"] == "blocked" for error in errors)


def test_triggered_meeting_records_audio_for_failed_decode_with_interval(tmp_path):
    model = ReplayBackend([WAIT] * 11 + ["invalid model reply"])
    audio = np.linspace(-.75, .625, RATE, dtype="<f4")
    with client_for(tmp_path, model, save_wait_audio=True) as client:
        send_test_packets(client, "error", np.tile(audio, 6))
        send_test_packets(client, "error", np.tile(audio, 5))
        data = base64.b64encode(audio).decode("ascii")
        response = client.post(BASE + "error/chunks", json={"data": data})
        assert response.status_code == 200 and response.headers["X-ASR-Gap-Count"] == "1"
    folder = session_folder(tmp_path, "error")
    _, path = assert_recordings(folder, [11, 12])
    failure, = [row for row in events(folder, "逐轮") if row["动作"] == "解码缺口"]
    assert (failure["包"], failure["轮"], failure["新增音频_s"]) == (12, 12, [11, 12])
    assert failure["音频文件"] == path.relative_to(folder).as_posix()
    assert "音量RMS_dBFS" not in failure
    samples, rate = sf.read(path, dtype="float32")
    assert rate == RATE
    np.testing.assert_array_equal(samples, audio)
