"""Exercise the five-WAIT review archive through the HTTP upload and flush routes."""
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
from fourth_asr.http_service import create_app
from fourth_asr.protocol import DIRECT, WAIT
from fourth_asr.runtime.streaming import GenerationTruncated, ReplayBackend, SAMPLE_RATE
from fourth_asr.service_session import FourthStreamOptions


def api(root, engine, *, window=60, log_mode="readable"):
    options = FourthStreamOptions(enable_recovery=True, window_seconds=window, discard_seconds=min(50, window))
    return TestClient(create_app(lambda: engine, options, debug_dir=root, event_log_mode=log_mode))


def upload(client, meeting, wave, *, code=200):
    b64 = base64.b64encode(wave.astype("<f4", copy=False)).decode("ascii")
    response = client.post(f"/v1/meetings/{meeting}/chunks", json={"data": b64})
    assert response.status_code == code, response.text
    return response


def events(journal, kind):
    rows = map(json.loads, journal.read_text(encoding="utf-8").splitlines())
    return [r for r in rows if r["事件"] == kind]


def check_wav(path, expected):
    with sf.SoundFile(path) as wav:
        assert (wav.samplerate, wav.subtype, wav.channels) == (SAMPLE_RATE, "FLOAT", 1)
        np.testing.assert_array_equal(wav.read(dtype="float32"), expected)


@pytest.mark.parametrize("mode", ["readable", "detailed"])
def test_backfills_original_turns_across_window_roll_and_records_later_direct_gap_and_short_tail(tmp_path, mode):
    # The primary window on turn 6 has already discarded some of the four triggering WAITs.
    model = ReplayBackend([DIRECT + "start"] + [WAIT] * 6 + [DIRECT + "next", "invalid", WAIT])
    wave = np.linspace(-.49, .83, 8 * SAMPLE_RATE + 27, dtype=np.float32)
    wave[::89] = 1e-10
    meeting = tmp_path / "record"
    with api(tmp_path, model, window=3, log_mode=mode) as client:
        upload(client, "record", wave[:4 * SAMPLE_RATE + 53])
        upload(client, "record", wave[4 * SAMPLE_RATE + 53:5 * SAMPLE_RATE])
        assert not list(meeting.rglob("*.wav"))
        upload(client, "record", wave[5 * SAMPLE_RATE:6 * SAMPLE_RATE])
        assert len(list((meeting / "audio").glob("*.wav"))) == 5
        direct = upload(client, "record", wave[6 * SAMPLE_RATE:7 * SAMPLE_RATE])
        assert direct.json() == {"src": "next"}
        gap = upload(client, "record", wave[7 * SAMPLE_RATE:])
        assert gap.headers["X-ASR-Gap-Count"] == "1"
        response = client.post("/v1/meetings/record/end", json={"post_msg_end_msg": True})
        assert response.status_code == 200

    journal, = meeting.glob("*/events.jsonl")
    rows = events(journal, "逐轮")
    trigger, = events(journal, "开始保存音频")
    assert (trigger["原因"], trigger["触发轮"], trigger["触发音频轮次"]) == ("连续WAIT复核", 6, [2, 6])
    assert [entry["轮"] for entry in trigger["回补音频"]] == list(range(2, 7))
    assert rows[5]["连续WAIT复核"]["状态"] == "wait"
    assert [row["动作"] for row in rows[-3:]] == ["DIRECT", "解码缺口", "WAIT"]
    session_id = events(journal, "收包")[0]["请求号"]
    previous = [f["音频文件"] for f in trigger["回补音频"][:-1]]
    links = previous + [row["音频文件"] for row in rows[5:]]
    assert links == [f"../audio/{session_id}-turn-{n:06d}.wav" for n in range(2, 10)]
    assert sorted((meeting / "audio").glob("*.wav")) == [(journal.parent / path).resolve() for path in links]
    for number, path in enumerate(links, 2):
        check_wav(journal.parent / path, wave[(number - 1) * SAMPLE_RATE:number * SAMPLE_RATE])


def test_fatal_fifth_wait_review_captures_before_reset_and_saves_next_turn(tmp_path):
    class FailsDuringReview(ReplayBackend):
        def generate(self, messages, audios):
            if len(audios) == 5 and audios[-1][0] == .375:
                raise MemoryError("review failed")
            return super().generate(messages, audios)

    engine = FailsDuringReview([DIRECT + "start"] + [WAIT] * 5 + [DIRECT + "continued"])
    wave = np.repeat(np.arange(1, 11, dtype=np.float32) / 16, SAMPLE_RATE)
    with api(tmp_path, engine) as client:
        upload(client, "failed", wave[:5 * SAMPLE_RATE])
        upload(client, "failed", wave[5 * SAMPLE_RATE:8 * SAMPLE_RATE + 5], code=500)
        assert upload(client, "failed", wave[9 * SAMPLE_RATE:]).json() == {"src": "continued"}

    journal, = (tmp_path / "failed").glob("*/events.jsonl")
    trigger, = events(journal, "开始保存音频")
    failure, = events(journal, "轮失败")
    assert failure["连续WAIT复核"]["状态"] == "error" and failure["轮"] == 6
    links = [f["音频文件"] for f in trigger["回补音频"]]
    assert len(links) == 5
    for number, path in enumerate(links, 2):
        check_wav(journal.parent / path, wave[(number - 1) * SAMPLE_RATE:number * SAMPLE_RATE])
    remainder, = events(journal, "未推理音频")
    assert remainder["失败轮"] == 6 and remainder["未推理音频_s"] == pytest.approx([6, 8 + 5 / SAMPLE_RATE])
    check_wav(journal.parent / remainder["音频文件"], wave[6 * SAMPLE_RATE:8 * SAMPLE_RATE + 5])
    resumed = events(journal, "逐轮")[-1]
    assert resumed["轮"] == 10
    check_wav(journal.parent / resumed["音频文件"], wave[9 * SAMPLE_RATE:])


def test_first_five_waits_capture_even_when_review_prompt_identical_and_id_is_reused(tmp_path):
    for sign in (1, -1):
        wave = sign * np.linspace(.3, .8, 5 * SAMPLE_RATE, dtype=np.float32)
        with api(tmp_path, ReplayBackend()) as client:
            upload(client, "shared", wave[:4 * SAMPLE_RATE])
            upload(client, "isolated", wave[:4 * SAMPLE_RATE])
            assert not list((tmp_path / "isolated").rglob("*.wav"))
            upload(client, "shared", wave[4 * SAMPLE_RATE:])
    folder = tmp_path / "shared"
    journals = list(folder.glob("*/events.jsonl"))
    assert len(journals) == 2 and len(list((folder / "audio").glob("*.wav"))) == 10
    first_samples = []
    for journal in journals:
        trigger, = events(journal, "开始保存音频")
        assert events(journal, "逐轮")[-1]["连续WAIT复核"]["状态"] == "skipped_identical"
        first, rate = sf.read(journal.parent / trigger["回补音频"][0]["音频文件"], dtype="float32")
        assert rate == SAMPLE_RATE
        first_samples.append(first[0])
    assert sorted(first_samples) == pytest.approx([-.3, .3])
    assert not (tmp_path / "isolated" / "audio").exists()


def test_capped_review_journal_includes_waits_already_evicted_from_primary_window(tmp_path):
    class CappedReview(ReplayBackend):
        def generate(self, messages, audios):
            if len(audios) == 5:
                raise GenerationTruncated("test", 32, 20, 32, 100)
            return super().generate(messages, audios)

    with api(tmp_path, CappedReview([DIRECT + "start"] + [WAIT] * 5), window=2) as client:
        upload(client, "cap", np.zeros(6 * SAMPLE_RATE, dtype=np.float32))
    journal, = (tmp_path / "cap").glob("*/events.jsonl")
    capped, = events(journal, "解码触顶")
    assert (capped["轮"], capped["第几次推理"], capped["历史范围_s"]) == (6, 2, [1, 5])
    assert [r["轮"] for r in capped["最近历史输出"]] == [3, 4, 5]
    row = events(journal, "逐轮")[-1]
    assert row["连续WAIT复核"]["状态"] == "truncated"
