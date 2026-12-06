"""Exercise real stream framing independently of the optional HF environment."""
import base64
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.nemotron_worker import RATE, SpeakerWorker


class FramingWorker(SpeakerWorker):
    def __init__(self):
        super().__init__(SimpleNamespace(
            feature_extractor=SimpleNamespace(hop_length=160),
            num_samples_first_audio_chunk=10280, num_samples_per_audio_chunk=10640,
            num_mel_frames_per_step=48, audio_chunk_start=lambda frame: frame * 160 - 256,
        ), None)
        self.calls = []

    def classify(self, stream, pcm, final):
        self.calls.append((stream.start, pcm.copy(), final, stream.cache))
        stream.cache = (stream.cache or 0) + 1
        frames = 48 if not final else (len(pcm) - (256 if stream.scored else 0)) // 160
        # Two simultaneous voices. Their channels must remain independent at each boundary.
        return frames, [dict(Start=0, End=frames * 160 / RATE, Speaker=i) for i in (0, 2)]


def feed(worker, session, start, pcm):
    return worker.handle(dict(op="feed", session_id=session, start_sample=start,
                              pcm=base64.b64encode(pcm.astype("<f4").tobytes())))


@pytest.mark.parametrize("length", [1, 159, 160, 10279, 10280, 10281, 18064, 34581])
def test_arbitrary_packets_and_partial_final_frame(length):
    audio = np.arange(length, dtype=np.float32)
    results = []
    for packet_size in (length, 777):
        worker = FramingWorker()
        replies = [feed(worker, "m", i, audio[i:i + packet_size]) for i in range(0, length, packet_size)]
        replies.append(worker.handle(dict(op="finish", session_id="m")))
        cursor = 0
        for reply in replies:
            assert reply["start_sample"] == cursor
            cursor = reply["end_sample"]
        assert cursor == length
        assert "m" not in worker.streams
        for i, (start, waveform, final, cache) in enumerate(worker.calls):
            stop = min(start + waveform.size, length)
            np.testing.assert_array_equal(waveform[:stop - start], audio[start:stop])
            assert np.all(waveform[stop - start:] == 0)
            assert final == (i == len(worker.calls) - 1)
            assert cache == (i or None)
        segments = [s for r in replies for s in r["segments"]]
        for speaker in (1, 3):
            cursor = 0
            for s in segments:
                if s["speaker_id"] == speaker:
                    assert cursor == s["start_sample"] < s["end_sample"] <= length
                    cursor = s["end_sample"]
            assert cursor == length
        results.append(segments)
    assert results[0] == results[1]


def test_sessions_use_separate_caches_and_reject_missing_prefix():
    worker = FramingWorker()
    audio = np.ones(10280, np.float32)
    feed(worker, "m1", 0, audio)
    feed(worker, "m2", 0, audio)
    assert [call[3] for call in worker.calls] == [None, None]
    worker.handle(dict(op="drop", session_id="m1"))
    with pytest.raises(ValueError, match="sample 0"):
        feed(worker, "m1", len(audio), audio)
    worker.handle(dict(op="finish", session_id="m2"))
    assert worker.calls[-1][3] == 1
