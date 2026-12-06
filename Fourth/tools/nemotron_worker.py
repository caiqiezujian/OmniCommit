#!/usr/bin/env python3
"""Local JSONL worker for incremental Nemotron 3 speaker diarization at 16 kHz."""
import base64
from dataclasses import dataclass, field
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

import numpy as np


RATE = 16000
MODE = "very_low_latency"


@dataclass
class AudioStream:
    pcm: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    start: int = 0      # absolute sample at pcm[0], including STFT left context
    scored: int = 0     # exclusive watermark for emitted activity
    cache: object = None

    @property
    def received(self):
        return self.start + self.pcm.size


class SpeakerWorker:
    def __init__(self, processor, model):
        self.processor = processor
        self.model = model
        self.streams = {}
        self.hop = processor.feature_extractor.hop_length

    def classify(self, stream, waveform, final):
        import torch

        inputs = self.processor(
            waveform, sampling_rate=RATE, is_streaming=True,
            is_first_audio_chunk=stream.scored == 0, is_last_audio_chunk=final,
        ).to(self.model.device, dtype=self.model.dtype)
        # Explicit zero also selects streaming for an entire short file in one call.
        if final:
            inputs["num_lookahead_frames"] = 0
        with torch.inference_mode():
            result = self.model(**inputs, speaker_cache=stream.cache)
        stream.cache = result.speaker_cache
        logits = result.logits.float().cpu()
        # The HF model returns logits; its processor applies sigmoid + 0.5 and
        # retains simultaneous voices. Local speaker indices start at zero.
        segments = self.processor.extract_speaker_dict(logits)[0]
        return logits.shape[1], segments

    def advance(self, stream, *, final):
        start = stream.scored
        segments = []
        while stream.scored < stream.received:
            first = stream.scored == 0
            needed = (self.processor.num_samples_first_audio_chunk if first
                      else self.processor.num_samples_per_audio_chunk)
            tail = stream.pcm.size < needed
            if tail and not final:
                break
            waveform = stream.pcm if tail else stream.pcm[:needed]
            if tail:
                # Score the final fractional 10 ms frame, then clip to real PCM.
                padding = (-stream.received) % self.hop
                if padding:
                    waveform = np.pad(waveform, (0, padding))
            frames, result = self.classify(stream, waveform, tail)
            end = min(stream.scored + frames * self.hop, stream.received)
            if tail:
                if end != stream.received:
                    raise RuntimeError("Nemotron final output did not cover the supplied audio")
            elif frames != self.processor.num_mel_frames_per_step:
                raise RuntimeError(f"Unexpected Nemotron streaming output length: {frames} frames")
            for item in result:
                begin_sample = stream.scored + round(item["Start"] * RATE)
                end_sample = min(end, stream.scored + round(item["End"] * RATE))
                if begin_sample < end_sample:
                    segments.append(dict(start_sample=begin_sample, end_sample=end_sample,
                                         speaker_id=int(item["Speaker"]) + 1))
            stream.scored = end
            if tail:
                break
            # Keep the unscored look-ahead and the left half of the STFT window.
            next_start = self.processor.audio_chunk_start(stream.scored // self.hop)
            stream.pcm = stream.pcm[next_start - stream.start:]
            stream.start = next_start
        # Release the backing store of a large input packet, keeping only the overlap.
        if stream.pcm.base is not None:
            stream.pcm = stream.pcm.copy()
        return dict(start_sample=start, end_sample=stream.scored, segments=segments)

    def handle(self, message):
        op = message["op"]
        if op == "prepare":
            return {"runtime": {"transformers": version("transformers"), "torch": version("torch"),
                                "python": sys.version.split()[0], "device": str(self.model.device),
                                "streaming_mode": MODE, "latency_ms": self.processor.streaming_latency_ms}}
        session = message["session_id"]
        if not isinstance(session, str) or not session:
            raise ValueError("Expected a nonempty Nemotron session id")
        if op == "drop":
            self.streams.pop(session, None)
            return {}
        if op == "finish":
            stream = self.streams.pop(session, None)
            if stream is None:
                return dict(start_sample=0, end_sample=0, segments=[])
            return self.advance(stream, final=True)
        if op != "feed":
            raise ValueError(f"Unknown Nemotron operation: {op}")
        samples = np.frombuffer(base64.b64decode(message["pcm"], validate=True), dtype="<f4")
        if not np.isfinite(samples).all():
            raise ValueError("Invalid Nemotron PCM values")
        stream = self.streams.get(session)
        if stream is None:
            stream = AudioStream()
        if stream.received != message["start_sample"]:
            raise ValueError(f"Expected Nemotron PCM at sample {stream.received}")
        self.streams[session] = stream
        stream.pcm = np.concatenate((stream.pcm, samples))
        try:
            return self.advance(stream, final=False)
        except Exception:
            self.streams.pop(session, None)
            raise


def load_worker(model_path, device_name):
    if not Path(model_path).is_dir():
        raise ValueError(f"Nemotron checkpoint directory does not exist: {model_path}")
    import torch
    from transformers import Nemotron3DiarizationForAudioFrameClassification, Nemotron3DiarizationProcessor

    device = torch.device(device_name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Expected a cpu or cuda Nemotron device")
    if device.type == "cuda":
        torch.cuda.set_device(device if device.index is not None else 0)
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    processor = Nemotron3DiarizationProcessor.from_pretrained(model_path, local_files_only=True)
    processor.set_streaming_mode(MODE)
    if processor.feature_extractor.sampling_rate != RATE or processor.streaming_latency_ms != 640:
        raise ValueError("Expected the 16 kHz / 640 ms Nemotron 3 Diarization streaming configuration")
    model = Nemotron3DiarizationForAudioFrameClassification.from_pretrained(
        model_path, local_files_only=True, dtype=dtype,
    ).to(device).eval()
    worker = SpeakerWorker(processor, model)
    # Verify processor, classifier and cached streaming path before admitting sessions.
    probe = AudioStream(pcm=np.zeros(processor.num_samples_first_audio_chunk, dtype=np.float32))
    worker.advance(probe, final=True)
    return worker


def main(model_path, device):
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", newline="\n") as replies:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        worker = None
        for line in sys.stdin.buffer:
            try:
                if worker is None:
                    worker = load_worker(model_path, device)
                response = worker.handle(json.loads(line))
            except Exception as error:
                response = {"error": f"Nemotron {type(error).__name__}: {str(error)[:500]}"}
            replies.write(json.dumps(response, allow_nan=False) + "\n")
            replies.flush()


if __name__ == "__main__":
    main(*sys.argv[1:])
