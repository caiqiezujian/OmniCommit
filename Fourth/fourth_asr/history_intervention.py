"""Keep translated ASR history visible while excluding just its text from SFT loss."""

from .chunk_refs import decode_chunk_ref
from .protocol import DIRECT, SPK_CHANGE, WAIT


def validate_intervention(meta, replies, audio_count):
    """Use 1-based audio turns, including WAITs, excluding any final text-only end pair."""
    if not isinstance(meta, dict):
        raise ValueError("Expected a history_intervention object")
    src, dst = meta.get("source_lang"), meta.get("target_lang")
    if (not all(isinstance(lang, str) and lang.strip() for lang in (src, dst))
            or src == dst):
        raise ValueError("Invalid history_intervention language pair")
    turns, recovery = meta.get("masked_turns"), meta.get("recovery_turn")
    if (not isinstance(turns, list) or not 1 <= len(turns) <= 3
            or not all(type(t) is int for t in turns) or turns != sorted(set(turns))
            or type(recovery) is not int or not 1 <= turns[0] <= turns[-1] < recovery <= audio_count
            or len(replies) < audio_count):
        raise ValueError("Invalid history_intervention masked_turns or recovery_turn")
    if meta.get("train_line") is not None or meta.get("timestamp_line") is not None:
        # v2 preserves physical row numbers for diagnostics. Older caches have neither field.
        if (any(type(meta.get(key)) is not int or meta[key] <= 0 for key in ("train_line", "timestamp_line"))
                or len(turns) != 1 or recovery != turns[0]+1):
            raise ValueError("Aligned history requires one translated turn and its immediate recovery")
        if isinstance(replies[recovery-1], str) and SPK_CHANGE in replies[recovery-1]:
            raise ValueError("Aligned recovery cannot change speakers")
    for turn in range(turns[0], recovery + 1):
        text = replies[turn - 1]
        if turn not in turns and turn != recovery:
            if text != WAIT:
                raise ValueError(f"Unexpected intervening DIRECT at turn {turn}")
            continue
        if not isinstance(text, str) or not text.startswith(DIRECT):
            raise ValueError(f"Expected DIRECT at intervention or recovery turn {turn}")
        body = text[len(DIRECT):]
        if body.startswith(SPK_CHANGE):
            body = body[len(SPK_CHANGE):]
        if not body.strip() or "<" in body or ">" in body:
            raise ValueError(f"Invalid history text or mid-turn speaker change at turn {turn}")
    return turns


def history_location(meta, audios):
    """Report enough to locate a bad GPU worker record without logging the transcript."""
    path = "?"
    if audios and isinstance(audios[0], str):
        try:
            path = decode_chunk_ref(audios[0])["path"]
        except ValueError:
            pass
    if not isinstance(meta, dict):
        return f"audio={path}"
    return (f"train_line={meta.get('train_line', '?')} timestamp_line={meta.get('timestamp_line', '?')} "
            f"audio={path} {meta.get('source_lang')}->{meta.get('target_lang')} "
            f"masked_turns={meta.get('masked_turns')} recovery_turn={meta.get('recovery_turn')}")


def mask_history_text(encoded, tokenizer, replies, turns, *, recovery_turn=None):
    """Apply after audio expansion, before truncation/packing. Never shift or change input IDs."""
    ids, labels = encoded["input_ids"], encoded.get("labels")
    weights = encoded.get("loss_scale")
    if labels is None or len(labels) != len(ids) or (weights is not None and len(weights) != len(ids)):
        raise ValueError("Cannot mask history without aligned input_ids, labels and optional loss_scale")
    marker = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    stop = tokenizer.convert_tokens_to_ids("<|im_end|>")
    starts = [i + len(marker) for i, token in enumerate(ids)
              if token == marker[0] and ids[i:i + len(marker)] == marker]
    if len(starts) != len(replies):
        raise ValueError(f"Expected {len(replies)} assistant turns, found {len(starts)} before masking")
    # Validate every target before changing any labels. A normalized byte sequence
    # may decode differently from the input text while representing exactly the same IDs.
    ranges = []
    for turn in list(turns) + ([recovery_turn] if recovery_turn is not None else []):
        start = starts[turn - 1]
        try:
            end = ids.index(stop, start)
        except ValueError as exc:
            raise ValueError(f"Missing im_end at assistant turn {turn}") from exc
        text = replies[turn - 1]
        # Both protocol markers are registered special tokens. Preserve their original supervision.
        prefix = [DIRECT]
        if text.startswith(DIRECT + SPK_CHANGE):
            prefix.append(SPK_CHANGE)
        body = start + len(prefix)
        if body >= end:
            raise ValueError(f"Empty tokenized body at assistant turn {turn}")
        if ids[start:body] != [tokenizer.convert_tokens_to_ids(t) for t in prefix]:
            raise ValueError(f"Protocol prefix mismatch at assistant turn {turn}")
        expected = tokenizer.encode(text, add_special_tokens=False)
        actual = ids[start:end]
        if actual != expected:
            pos = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                       min(len(actual), len(expected)))
            raise ValueError(f"Token mismatch at assistant turn {turn}, offset {pos}: "
                             f"template={actual[pos:pos+4]} expected={expected[pos:pos+4]} "
                             f"lengths={len(actual)}/{len(expected)}")
        if labels[start:end] != ids[start:end]:
            raise ValueError(f"Unexpected existing loss mask at intervention turn {turn}")
        if weights is not None and any(not float(w) > 0 for w in weights[start:end]):
            raise ValueError(f"Unexpected loss_scale at assistant turn {turn}")
        if turn != recovery_turn:
            ranges.append((body, end))
    for body, end in ranges:
        labels[body:end] = [-100] * (end - body)
        if weights is not None:
            weights[body:end] = [0.0] * (end - body)
