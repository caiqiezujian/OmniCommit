"""Keep translated ASR history visible while excluding just its text from SFT loss."""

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


def mask_history_text(encoded, tokenizer, replies, turns):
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
    for turn in turns:
        start = starts[turn - 1]
        end = ids.index(stop, start)
        text = replies[turn - 1]
        # Both protocol markers are registered special tokens. Preserve their original supervision.
        prefix = [DIRECT]
        if text.startswith(DIRECT + SPK_CHANGE):
            prefix.append(SPK_CHANGE)
        body = start + len(prefix)
        if (body >= end or ids[start:body] != [tokenizer.convert_tokens_to_ids(t) for t in prefix]
                or tokenizer.decode(ids[start:end], skip_special_tokens=False,
                                    clean_up_tokenization_spaces=False) != text):
            raise ValueError(f"Unable to align translated history at assistant turn {turn}")
        if labels[start:end] != ids[start:end]:
            raise ValueError(f"Unexpected existing loss mask at intervention turn {turn}")
        labels[body:end] = [-100] * (end - body)
        if weights is not None:
            weights[body:end] = [0.0] * (end - body)
