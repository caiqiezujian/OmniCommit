"""Keep translated ASR history visible while excluding just its text from SFT loss."""

from .chunk_refs import decode_chunk_ref
from .protocol import DIRECT, SPK_CHANGE, WAIT


V3_TURN_LIMITS = {"token": (1, 1), "sentence": (1, 32), "paragraph": (2, 32)}
V3_TOKEN_FIELDS = ("token_offset", "token_id", "original_token_id")
V3_KEYS = {"version", "mode", "source_lang", "target_lang", "train_line", "timestamp_line",
           "masked_turns", "recovery_turn", *V3_TOKEN_FIELDS}


def _validate_v3(meta, turns):
    if (meta.keys() != V3_KEYS or type(meta["version"]) is not int or meta["version"] != 3
            or not isinstance(meta["mode"], str) or meta["mode"] not in V3_TURN_LIMITS):
        raise ValueError("Invalid v3 history_intervention version, fields or mode")
    if any(type(meta[k]) is not int or meta[k] <= 0 for k in ("train_line", "timestamp_line")):
        raise ValueError("Invalid v3 train_line or timestamp_line")
    low, high = V3_TURN_LIMITS[meta["mode"]]
    if not low <= len(turns) <= high:
        raise ValueError(f"{meta['mode']} intervention requires {low}..{high} masked DIRECT turns")
    values = [meta[k] for k in V3_TOKEN_FIELDS]
    if not all(type(value) is int for value in values):
        raise ValueError("v3 token offsets and IDs must be integers")
    if meta["mode"] == "token":
        if min(values) < 0 or meta["token_id"] == meta["original_token_id"]:
            raise ValueError("Token intervention requires a nonnegative offset and two distinct IDs")
    elif any(value != -1 for value in values):
        raise ValueError("Sentence and paragraph interventions require -1 for all token fields")


def validate_v3_totals(count, masked, by_mode):
    """Check v3 Arrow and launch metadata without requiring one mask per training row."""
    if (not isinstance(by_mode, dict) or set(by_mode) != set(V3_TURN_LIMITS)
            or any(type(n) is not int or n < 0 for n in by_mode.values()) or sum(by_mode.values()) != count):
        raise ValueError("三类干预行数与总干预行数不一致")
    low, high = (sum(n * V3_TURN_LIMITS[mode][i] for mode, n in by_mode.items()) for i in (0, 1))
    if type(masked) is not int or not low <= masked <= high:
        raise ValueError("三类干预的屏蔽轮数与干预行数不一致")


def validate_intervention(meta, replies, audio_count):
    """Use 1-based audio turns, including WAITs, excluding any final text-only end pair."""
    if not isinstance(meta, dict):
        raise ValueError("Expected a history_intervention object")
    src, dst = meta.get("source_lang"), meta.get("target_lang")
    if (not all(isinstance(lang, str) and lang.strip() for lang in (src, dst))
            or src == dst):
        raise ValueError("Invalid history_intervention language pair")
    turns, recovery = meta.get("masked_turns"), meta.get("recovery_turn")
    # Sparse Arrow schemas can add null fields to older, unversioned rows.
    v3 = any(meta.get(k) is not None for k in ("version", "mode", *V3_TOKEN_FIELDS))
    if (not isinstance(turns, list) or not 1 <= len(turns) <= (32 if v3 else 3)
            or not all(type(t) is int for t in turns) or turns != sorted(set(turns))
            or type(recovery) is not int or not 1 <= turns[0] <= turns[-1] < recovery <= audio_count
            or len(replies) < audio_count):
        raise ValueError("Invalid history_intervention masked_turns or recovery_turn")
    if v3:
        _validate_v3(meta, turns)
    elif meta.get("train_line") is not None or meta.get("timestamp_line") is not None:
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
        if v3 and SPK_CHANGE in body:
            raise ValueError(f"v3 intervention and recovery cannot change speakers at turn {turn}")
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


def history_mask_span(ids, body, end, meta, turn):
    """Token offsets count just the text after DIRECT, never ChatML or audio placeholders."""
    if not meta or meta.get("mode") != "token":
        return body, end
    position = body + meta["token_offset"]
    if not body <= position < end - 1:
        raise ValueError(f"Token intervention needs a supervised following text token at turn {turn}")
    if ids[position] != meta["token_id"]:
        raise ValueError(f"Replacement token_id mismatch at turn {turn}, offset {position - body}")
    return position, position + 1


def mask_history_text(encoded, tokenizer, replies, turns, *, recovery_turn=None, meta=None):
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
    if meta and meta.get("version") == 3:
        recovery_turn = meta["recovery_turn"]
        targets = range(turns[0], recovery_turn + 1)  # Include supervised intervening WAITs.
    else:
        targets = list(turns) + ([recovery_turn] if recovery_turn is not None else [])
    for turn in targets:
        start = starts[turn - 1]
        try:
            end = ids.index(stop, start)
        except ValueError as exc:
            raise ValueError(f"Missing im_end at assistant turn {turn}") from exc
        text = replies[turn - 1]
        # Both protocol markers are registered special tokens. Preserve their original supervision.
        prefix = [WAIT if text == WAIT else DIRECT]
        if text.startswith(DIRECT + SPK_CHANGE):
            prefix.append(SPK_CHANGE)
        body = start + len(prefix)
        if body >= end and text != WAIT:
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
        if turn != recovery_turn and turn in turns:
            ranges.append(history_mask_span(ids, body, end, meta, turn))
    for body, end in ranges:
        labels[body:end] = [-100] * (end - body)
        if weights is not None:
            weights[body:end] = [0.0] * (end - body)
