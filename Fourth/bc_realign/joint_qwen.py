"""One Qwen audio input with separate language-aware tokenization for every phrase.

V3 keeps the raw clock for its checks. The alignment-only path uses the
official processor's parsed clock and exports one interval per input phrase.
"""
from __future__ import annotations

import numpy as np

from .batching import RATE, audio_batches

PREFIX = "<|audio_start|><|audio_pad|><|audio_end|>"
PAIR = "<timestamp><timestamp>"


def encode(processor, phrases):
    words, sizes = [], []
    for text, language in phrases:
        tokens, prompt = processor.encode_timestamp(text, language)
        if not tokens or any(not isinstance(t, str) or not t for t in tokens):
            raise ValueError("Qwen did not tokenize a complete phrase")
        if prompt != PREFIX + PAIR.join(tokens) + PAIR:
            raise RuntimeError("Qwen 对齐输入格式变化，请核对 qwen-asr 版本")
        words.extend(tokens)
        sizes.append(len(tokens))
    return words, sizes, PREFIX + PAIR.join(words) + PAIR


def _aggregate(raw, sizes, duration, times, *, audit=False):
    """Same numeric gate for the old TTS diagnostic and the native path."""
    if not sizes or min(sizes) < 1 or len(times) != len(raw) or len(times) != 2 * sum(sizes):
        raise ValueError("Qwen native time count mismatch")
    info = dict(valid=True, zero_words=0, changed_turns=0,
                max_move_ms=max(abs(t - x) for t, x in zip(times, raw)))
    intervals = []
    cursor = previous = 0
    for i, size in enumerate(sizes, 1):
        start = times[cursor]
        for _ in range(size):
            a, b = times[cursor:cursor+2]
            if not 0 <= previous <= a <= b <= duration + 80:
                info["valid"] = False
                if audit:
                    info.setdefault("error", f"phrase {i} invalid token {a}..{b} after {previous}, duration {duration}")
            info["zero_words"] += int(a == b)
            previous = b
            cursor += 2
        end = min(previous, duration)
        if start >= end:
            info["valid"] = False
            if audit:
                info.setdefault("error", f"phrase {i} empty after native correction {start}..{end}")
        intervals.append((start, end))
        info["changed_turns"] += int((end+999)//1000 != (raw[cursor-1]+999)//1000)
        if audit and end != raw[cursor-1]:
            # A local search window can start in the middle of a 1 s chunk.
            info.setdefault("end_edits", []).append([i, raw[cursor-1], end])
    return intervals, info


def native_check(raw, sizes, duration, fix):
    times = fix(np.asarray(raw, dtype=np.int64))
    return _aggregate(raw, sizes, duration, times)[1]


def native_decode(item, raw, duration, processor):
    """Feed the entire utterance through the unmodified official parser once."""
    words, sizes, _ = item
    if len(raw) != len(words) * 2:
        raise ValueError("Qwen joint timestamp count mismatch")
    parsed = processor.parse_timestamp(words, np.asarray(raw, dtype=np.int64))
    if [w["text"] for w in parsed] != words:
        raise ValueError("Qwen native word sequence differs from input")
    times = [round(float(w[key])) for w in parsed for key in ("start_time", "end_time")]
    return _aggregate(raw, sizes, duration, times, audit=True)


def decode(item, times, duration, fix):
    words, sizes, _ = item
    if len(times) != len(words) * 2:
        raise ValueError("Qwen joint timestamp count mismatch")
    check = native_check(times, sizes, duration, fix)
    units, pos = [], 0
    for size in sizes:
        units.append([dict(text=words[i], start_ms=times[2*i], end_ms=times[2*i+1])
                      for i in range(pos, pos+size)])
        pos += size
    return units, check


def infer(fa, batch, fix, torch, normalize_audios, *, native=False):
    encoded = [encode(fa.aligner_processor, phrases) for _, phrases, _ in batch]
    audio = normalize_audios([(wav, RATE) for wav, _, _ in batch])
    if len(audio) != len(batch):
        raise RuntimeError("Qwen 音频批次数量不符")
    with torch.inference_mode():
        inputs = fa.processor(text=[item[2] for item in encoded], audio=audio,
                              return_tensors="pt", padding=True)
        inputs = inputs.to(fa.model.device).to(fa.model.dtype)
        ids = inputs["input_ids"]
        mask = ids == fa.timestamp_token_id
        if inputs.get("attention_mask") is not None:
            mask = mask & inputs["attention_mask"].bool()
        logits = fa.model.thinker(**inputs).logits
        if logits.ndim != 3 or logits.shape[:2] != ids.shape or len(ids) != len(batch):
            raise RuntimeError("Qwen 对齐输出维度与输入不符")
        # Keep the raw argmax before the native processor edits it. Transfer
        # indices and validity together, avoiding one GPU sync per word.
        scores, predictions = logits.max(dim=-1)
        values = (predictions * fa.timestamp_segment_time).masked_fill(~torch.isfinite(scores), -1)
        counts = mask.sum(dim=1).tolist()
        raw = values[mask].tolist()
    results, pos = [], 0
    for item, (_, _, duration), count in zip(encoded, batch, counts):
        times = [round(t) for t in raw[pos:pos+count]]
        pos += count
        try:
            if min(times, default=-1) < 0:
                raise ValueError("non-finite or missing Qwen joint timestamps")
            if native:
                results.append(native_decode(item, times, duration, fa.aligner_processor))
            else:
                results.append(decode(item, times, duration, fix))
        except (ValueError, OverflowError, IndexError) as exc:
            results.append(ValueError(str(exc)))
    return results


def align(models, batch, *, native=False):
    import torch
    from qwen_asr.inference.utils import normalize_audios

    def predict(part):
        return infer(models.fa, part, models.timestamp_fix, torch, normalize_audios, native=native)

    return audio_batches(batch, predict, models.limits.align, lambda item: len(item[0]),
                         models.budget, stage=models.align_stage)
