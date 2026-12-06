#!/usr/bin/env python3
"""Private binary PCM -> JSONL pipe for Fourth's optional MOSS interpreter."""
import copy
import json
import math
import os
from pathlib import Path
import struct
import sys


def load_model(model_path, device_name):
    if not Path(model_path).is_dir():
        raise ValueError(f"MOSS model directory does not exist: {model_path}")
    import numpy as np
    import torch
    from moss_transcribe_diarize import parse_transcript
    from moss_transcribe_diarize.inference_utils import build_transcription_messages
    from transformers import AutoModelForCausalLM, AutoProcessor

    device = torch.device(device_name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("MOSS device must be cpu or cuda")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("Configured MOSS CUDA device is unavailable")
        torch.cuda.set_device(device if device.index is not None else 0)
    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    # Uses only the trusted model directory supplied by the server operator.
    load_options = dict(trust_remote_code=True, local_files_only=True)
    processor = AutoProcessor.from_pretrained(model_path, **load_options)
    if processor.feature_extractor.sampling_rate != 16000:
        raise ValueError("Expected 16 kHz MOSS feature extractor")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype, attn_implementation="sdpa", **load_options,
    ).to(device).eval()
    # Use the upstream prompt/template and feed the waveform directly to the
    # processor, bypassing the reference recipe's file-based audio loader.
    template = processor.apply_chat_template(build_transcription_messages("audio.wav"),
                                             tokenize=False, add_generation_prompt=True)
    generation = copy.deepcopy(model.generation_config)
    generation.do_sample = False
    generation.max_new_tokens = 2048
    audio_kwargs = {"device": str(device)} if device.type == "cuda" else {}

    def generate(samples, config):
        with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda", dtype=dtype):
            inputs = processor(text=template, audio=[samples], max_length=131072,
                               audio_kwargs=audio_kwargs, return_tensors="pt").to(device)
            prompt_len = int(inputs["attention_mask"][0].sum().item())
            output = model.generate(**{key: inputs[key] for key in (
                "input_ids", "attention_mask", "input_features", "audio_feature_lengths", "audio_chunk_mapping"
            )}, generation_config=config)
        return output[0][prompt_len:]

    def infer(samples, *, include_raw=False):
        generated = generate(samples, generation)
        text = processor.tokenizer.decode(generated, skip_special_tokens=True).strip()
        try:
            if len(generated) >= generation.max_new_tokens:
                raise ValueError("MOSS reached its output token limit")
            segments = []
            for item in parse_transcript(text):
                if not math.isfinite(item.start) or not math.isfinite(item.end) or item.end <= item.start:
                    raise ValueError("MOSS produced an invalid segment timestamp")
                # Preserve original boundaries, including unattributed/overlapping speech.
                segments.append({"start": item.start, "end": item.end, "speaker": item.speaker})
            if text and not segments:
                raise ValueError("MOSS produced output without parseable timed segments")
        except (ValueError, TypeError) as exc:
            if include_raw:
                return {"segments": [], "raw_text": text, "parse_error": str(exc)}
            raise
        return {"segments": segments, "raw_text": text} if include_raw else segments

    # Load success alone does not verify the audio processor and CUDA kernels.
    # Run one token on synthetic PCM before telling the server that MOSS is ready.
    probe = copy.deepcopy(generation)
    probe.max_new_tokens = 1
    if not len(generate(np.zeros(16000, dtype=np.float32), probe)):
        raise RuntimeError("MOSS returned no token during its audio startup check")
    return infer


def main(model_path, device, mode=None):
    # Third-party model code can print to stdout, including from native code.
    # Reserve a private copy of the protocol fd and redirect ordinary stdout.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", newline="\n") as replies:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        infer = None
        while header := sys.stdin.buffer.read(4):
            if len(header) != 4:
                return
            size, = struct.unpack("<I", header)
            if size % 4:
                raise ValueError("Invalid MOSS PCM frame length")
            raw = sys.stdin.buffer.read(size)
            if len(raw) != size:
                return
            try:
                import numpy as np
                if infer is None:
                    try:
                        infer = load_model(model_path, device)
                    except (ImportError, AttributeError) as exc:
                        raise RuntimeError(
                            f"Check MOSS_PYTHON ({sys.executable}) and the official moss-transcribe-diarize "
                            f"torch-runtime environment: {exc}"
                        ) from exc
                if size:
                    samples = np.frombuffer(raw, dtype="<f4").copy()
                    if mode == "--include-raw":
                        response = infer(samples, include_raw=True)
                    else:
                        response = {"segments": infer(samples)}
                else:
                    from importlib.metadata import version
                    response = {"runtime": {"python": sys.version.split()[0], "device": device,
                                            "torch": version("torch"), "transformers": version("transformers")}}
            except Exception as error:
                response = {"error": f"MOSS {type(error).__name__}: {str(error)[:300]}"}
            replies.write(json.dumps(response, allow_nan=False) + "\n")
            replies.flush()


if __name__ == "__main__":
    main(*sys.argv[1:])
