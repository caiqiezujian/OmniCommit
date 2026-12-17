"""Offline tests for single-ID substitutions in the history body."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.token_exchange import exchange_token, load_tokenizer


class ToyTokenizer:
    """Small reversible vocabulary with a BPE merge and a split UTF-8 character."""
    all_special_ids = [ord("Z")]
    errors = "replace"
    pieces = {1: b"xb", 2: b"\xe4", 3: b"\xbd\xa0"}

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text.replace("xb", "\x01").replace("你", "\x02\x03")))

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return b"".join(self.pieces.get(i, chr(i).encode()) for i in ids).decode(errors=self.errors)


def test_one_id_only_with_original_spacing_and_next_word():
    tokenizer = ToyTokenizer()
    result = exchange_token(tokenizer, "  2，한국어 ", "3 明天！", seed=32)
    assert result == exchange_token(tokenizer, "  2，한국어 ", "3 明天！", seed=32)
    text, meta = result
    assert text in ("  2，明국어 ", "  2，天국어 ")
    assert meta == dict(token_offset=4, original_token_id=ord("한"), token_id=ord(text[4]))


@pytest.mark.parametrize("source,translation", [
    ("a.", "你好"), ("a123.", "hello"), ("abc", "12，. !"), ("abc", " abc "),
    ("aZc", "你好"), ("abc", "Z"), ("abc", "你"), ("你a", "x"),
    ("ab", "x"),  # "xb" merges to a single ID.
    ("ab", "<tag>"), ("ab", "x>"), ("<|DIRECT|>ab", "x"), ("ab", "x\n"),
    ("ab", "\ufffdx"), ("", "x"), ("ab", "  "),
])
def test_reject_unsafe_or_unsupervisable_examples(source, translation):
    assert exchange_token(ToyTokenizer(), source, translation, seed=3) is None


@pytest.mark.parametrize("errors", ["replace", "strict"])
def test_never_replace_half_a_character_and_skip_merges(errors):
    tokenizer = ToyTokenizer()
    tokenizer.errors = errors
    text, meta = exchange_token(tokenizer, "你abc", "你x", seed=11)
    assert text == "你axc"
    assert meta == dict(token_offset=3, original_token_id=ord("b"), token_id=ord("x"))


def test_hf_offline_round_trip_and_protocol_registration(tmp_path):
    try:
        from tokenizers import Tokenizer, decoders, models
        from transformers import PreTrainedTokenizerFast
    except ImportError:
        pytest.skip("Requires the training environment's HF tokenizer dependencies")
    vocab = {t: i for i, t in enumerate(("[UNK]", "a", "b", "中", "<|audio_bos|>"))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="[UNK]"))
    backend.decoder = decoders.Fuse()
    base = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", bos_token="<|audio_bos|>")
    base.save_pretrained(tmp_path)
    tokenizer = load_tokenizer(tmp_path)
    assert tokenizer.convert_tokens_to_ids([WAIT, DIRECT, SPK_CHANGE]) == [5, 6, 7]
    assert set(tokenizer.all_special_ids) >= {0, 4, 5, 6, 7}
    text, meta = exchange_token(tokenizer, "ab", "中", seed=12)
    assert text == "中b" and meta == dict(token_offset=0, original_token_id=1, token_id=3)
    assert tokenizer.encode(DIRECT + text, add_special_tokens=False) == [6, 3, 2]
