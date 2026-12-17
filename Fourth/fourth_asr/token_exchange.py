"""Swap one lexical token in a Fourth history reply using the training tokenizer."""

import inspect
from pathlib import Path
import random
import unicodedata

from .protocol import get_protocol


def load_tokenizer(model_dir):
    """Load only local HF tokenizer files and mirror Fourth's training token order."""
    path = Path(model_dir).expanduser().resolve(strict=True)
    if not path.is_dir():
        raise ValueError(f"Expected a local ASR model directory: {path}")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    tokens = list(get_protocol("speaker").tokens)
    # HF 5 renamed both the key and the keyword for extending the special inventory.
    params = inspect.signature(tokenizer.add_special_tokens).parameters
    if "replace_extra_special_tokens" in params:
        tokenizer.add_special_tokens({"extra_special_tokens": tokens}, replace_extra_special_tokens=False)
    elif "replace_additional_special_tokens" in params:
        tokenizer.add_special_tokens({"additional_special_tokens": tokens},
                                     replace_additional_special_tokens=False)
    else:
        existing = list(getattr(tokenizer, "additional_special_tokens", ()) or ())
        tokenizer.add_special_tokens({"additional_special_tokens": existing + [t for t in tokens if t not in existing]})
    ids = [tokenizer.convert_tokens_to_ids(t) for t in tokens]
    if (len(set(ids)) != len(tokens)
            or any(index is None or index == tokenizer.unk_token_id
                   or tag not in tokenizer.all_special_tokens
                   or tokenizer.encode(tag, add_special_tokens=False) != [index]
                   for tag, index in zip(tokens, ids))):
        raise ValueError("Fourth protocol tokens must be distinct, registered single IDs")
    return tokenizer


def _body(text):
    return isinstance(text, str) and text.strip() and not any(c in text for c in "<>\r\n\x00\ufffd")


def _padding(text):
    return text[:len(text) - len(text.lstrip())], text[len(text.rstrip()):]


def _decode(tokenizer, ids):
    try:
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    except UnicodeDecodeError:
        # Byte-level vocabularies can encode half of a character as its own ID.
        return ""


def _lexical(piece):
    word = piece.strip()
    return (any(c.isalpha() for c in word)
            and all(unicodedata.category(c)[0] in "LM" for c in word))


def exchange_token(tokenizer, source, translation, *, seed):
    """Return (edited body, mask metadata) or None. Offsets exclude DIRECT.

    Prefer the earliest safe original token. Only the donor order varies with
    the seed. The next lexical token must still be supervised in this reply.
    """
    if not _body(source) or not _body(translation) or source.strip() == translation.strip():
        return None
    src = tokenizer.encode(source, add_special_tokens=False)
    dst = tokenizer.encode(translation, add_special_tokens=False)
    if len(src) < 2 or not dst or set(tokenizer.all_special_ids).intersection(src + dst):
        return None
    if _decode(tokenizer, src) != source or _decode(tokenizer, dst) != translation:
        return None

    # A valid string may contain adjacent byte tokens that do not decode in isolation.
    # Exclude just those positions. They remain unchanged in the final sequence.
    pieces = {i: _decode(tokenizer, [i]) for i in dict.fromkeys(src + dst)}
    valid = {i for i, text in pieces.items() if _lexical(text)}
    positions = [offset for offset, i in enumerate(src) if i in valid]
    donors = [i for i in dict.fromkeys(dst) if i in valid]
    if len(positions) < 2 or not donors:
        return None
    random.Random(seed).shuffle(donors)
    for offset in positions[:-1]:
        old = src[offset]
        for donor in donors:
            if donor == old or _padding(pieces[old]) != _padding(pieces[donor]):
                continue
            changed = src.copy()
            changed[offset] = donor
            text = _decode(tokenizer, changed)
            if not _body(text) or text == source or _padding(text) != _padding(source):
                continue
            # BPE can merge a replacement with a neighbour, changing the recovery target.
            if tokenizer.encode(text, add_special_tokens=False) == changed:
                return text, dict(token_offset=offset, token_id=donor, original_token_id=old)
    return None
