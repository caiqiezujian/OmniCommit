"""One Qwen audio input with separate language-aware tokenization for every phrase.

Keep the raw clock for the acceptance checks. The old TTS numeric checks are
also replayed for comparison, but never authorize a training example.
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


def native_check(raw, sizes, duration, fix):
    """Replay parse_timestamp's native fix and old phrase aggregation in ms.

    This intentionally permits zero-length tokens and 80 ms end tolerance,
    just like the supplied single-speaker TTS script. Only record diagnostics.
    """
    times = fix(np.asarray(raw, dtype=np.int64))
    if len(times) != len(raw) or len(times) != 2 * sum(sizes) or not sizes:
        raise ValueError("Qwen native time count mismatch")
    info = dict(valid=True, zero_words=0, changed_turns=0,
                max_move_ms=max(abs(t - x) for t, x in zip(times, raw)))
    cursor = previous = 0
    for size in sizes:
        start = times[cursor]
        for _ in range(size):
            a, b = times[cursor:cursor+2]
            if not 0 <= previous <= a <= b <= duration + 80:
                info["valid"] = False
            info["zero_words"] += int(a == b)
            previous = b
            cursor += 2
        end = min(previous, duration)
        if start >= end:
            info["valid"] = False
        info["changed_turns"] += int((end+999)//1000 != (raw[cursor-1]+999)//1000)
    return info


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


def infer(fa, batch, fix, torch, normalize_audios):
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
            results.append(decode(item, times, duration, fix))
        except ValueError as exc:
            results.append(ValueError(str(exc)))
    return results


def align(models, batch):
    import torch
    from qwen_asr.inference.utils import normalize_audios

    def predict(part):
        return infer(models.fa, part, models.timestamp_fix, torch, normalize_audios)

    return audio_batches(batch, predict, models.limits.align, lambda item: len(item[0]),
                         models.budget, stage=models.align_stage)
