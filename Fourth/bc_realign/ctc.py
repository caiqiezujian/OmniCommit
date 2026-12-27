"""Local Wav2Vec2 CTC fallback for Qwen3-ASR languages without Qwen forced alignment."""
from __future__ import annotations

from pathlib import Path
import unicodedata as ud

import numpy as np

from . import mms_fa


MMS_LANGUAGES = {
    "ar": "ara", "th": "tha", "vi": "vie", "id": "ind", "tr": "tur",
    "hi": "hin", "ms": "zlm", "nl": "nld", "sv": "swe", "da": "dan",
    "fi": "fin", "pl": "pol", "cs": "ces", "fil": "tgl", "fa": "fas",
    "el": "ell", "hu": "hun", "mk": "mkd", "ro": "ron",
}


def supports(lang: str) -> bool:
    return lang in MMS_LANGUAGES


def _targets(text, lang, vocab, delimiter):
    """Return target IDs and (original slice, first ID index, past-last index)."""
    starts = []
    in_word = False
    for index, char in enumerate(text):
        if ud.category(char).startswith("M") or char == "ـ":
            continue
        thai = lang == "th" and "\u0e01" <= char <= "\u0e46"
        if char.isalnum() and (not in_word or thai):
            starts.append(index)
        in_word = char.isalnum() and not thai
    if not starts:
        raise ValueError("CTC transcript has no letters or digits")

    ids, units = [], []
    for i, start in enumerate(starts):
        stop = starts[i + 1] if i + 1 < len(starts) else len(text)
        raw = text[start if i else 0:stop]
        if i and delimiter in vocab and any(c.isspace() for c in text[starts[i - 1]:start]):
            ids.append(vocab[delimiter])
        first = len(ids)
        for char in ud.normalize("NFC", raw):
            mark = ud.category(char).startswith("M")
            if char == "ـ" or (mark and lang in {"ar", "fa"}):
                continue
            if not (char.isalnum() or mark):
                continue
            if char not in vocab:
                if char.isdecimal():
                    char = str(ud.decimal(char))
                elif lang == "tr" and char in "Iİ":
                    char = "ı" if char == "I" else "i"
                else:
                    char = char.lower() if char.lower() in vocab else char.upper()
            if char not in vocab:
                raise ValueError(f"CTC {lang}: character {char!r} absent from vocabulary")
            ids.append(vocab[char])
        units.append((raw, first, len(ids)))
    return ids, units


def _viterbi(logp, ids, blank):
    """Best full CTC path, with inclusive start and exclusive end frame per token."""
    frames, width = logp.shape
    repeats = sum(a == b for a, b in zip(ids, ids[1:]))
    if not ids or len(ids) + repeats > frames:
        raise ValueError("CTC has insufficient frames for transcript and repeated labels")
    if blank is None or blank in ids or min(blank, min(ids)) < 0 or max(blank, max(ids)) >= width:
        raise ValueError("CTC vocabulary and model head disagree")
    if not np.isfinite(logp).all():
        raise ValueError("CTC produced non-finite scores")

    # State sequence blank, y1, blank, y2, ... . Only different labels can
    # skip the intervening blank. Keep one byte per backpointer.
    states = np.full(2 * len(ids) + 1, blank, dtype=np.intp)
    states[1::2] = ids
    skip = np.flatnonzero(states[2:] != states[:-2]) + 2
    back = np.empty((frames, len(states)), dtype=np.uint8)
    transitions = np.full((3, len(states)), -np.inf)
    score = transitions[0]
    score[0] = 0
    for t, row in enumerate(logp):
        transitions[1, 1:] = score[:-1]
        transitions[2, skip] = score[skip - 2]
        back[t] = transitions.argmax(axis=0)
        score[:] = transitions.max(axis=0) + row[states]
    state = len(states) - 2 + int(score[-1] > score[-2])
    path = np.empty(frames, dtype=np.intp)
    for t in range(frames - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])
    edges = np.searchsorted(path, np.arange(1, len(states)))
    return edges.reshape(-1, 2).tolist()


def _align_logits(logp, ids, units, blank, stride):
    spans = _viterbi(logp, ids, blank)
    # A trellis can force even silence to match text. Count supported
    # emissions, never blank frames. Check lexical units separately below.
    greedy = logp.argmax(axis=1)
    emitted = (greedy != blank) & np.r_[True, greedy[1:] != greedy[:-1]]
    hits = sum(np.any(greedy[a:b] == token) for token, (a, b) in zip(ids, spans))
    if hits * 2 < max(len(ids), int(emitted.sum())):
        raise ValueError("CTC transcript mismatch: fewer than half of labels supported")
    result = []
    for raw, first, stop in units:
        peaks = [logp[a:b, ids[j]].max() for j, (a, b) in enumerate(spans[first:stop], first)]
        if max(peaks) < np.log(0.001):
            raise ValueError(f"CTC has no acoustic support for {raw!r}")
        result.append({
            "text": raw,
            "start_ms": round(spans[first][0] * stride / 16),
            "end_ms": round(spans[stop - 1][1] * stride / 16),
        })
    return result


class CTCAligner:
    """One worker owns one lazy model. A per-language model overrides shared MMS."""

    def __init__(self, model: str, device: str):
        self.root = Path(model).expanduser()
        self.device = device
        self._loaded = self._lang = None
        self._net = self._processor = None
        self._fa_vocab = self._romanizer = None

    def _load(self, lang):
        local = self.root / lang
        path = local if (local / "config.json").is_file() else self.root
        if not (path / "config.json").is_file():
            raise ValueError(f"Missing local CTC model at {path} or {local}")
        code = MMS_LANGUAGES[lang]
        shared = path == self.root
        roman = self._fa_vocab if path == self._loaded else mms_fa.vocabulary(path)
        if shared and not roman and not (path / f"adapter.{code}.safetensors").is_file():
            raise ValueError(f"Missing local MMS adapter.{code}.safetensors in {path}")
        if path != self._loaded:
            from transformers import Wav2Vec2ForCTC

            self._loaded = self._lang = self._net = None
            self._fa_vocab = roman
            if roman:
                from transformers import Wav2Vec2FeatureExtractor
                from uroman import Uroman

                if self._romanizer is None:
                    self._romanizer = Uroman()
                self._processor = Wav2Vec2FeatureExtractor.from_pretrained(path, local_files_only=True)
                rate = self._processor.sampling_rate
            else:
                from transformers import Wav2Vec2Processor

                self._processor = Wav2Vec2Processor.from_pretrained(path, local_files_only=True)
                rate = self._processor.feature_extractor.sampling_rate
            if rate != 16000:
                raise ValueError(f"CTC model must use 16 kHz audio: {path}")
            self._net = Wav2Vec2ForCTC.from_pretrained(
                path, local_files_only=True, use_safetensors=True,
            ).to(self.device)
            self._loaded = path
        if shared and not roman and lang != self._lang:
            self._lang = None
            self._processor.tokenizer.set_target_lang(code)
            self._net.load_adapter(code, local_files_only=True, use_safetensors=True)
            self._lang = lang
        self._net.eval()

    def align(self, samples, text: str, lang: str) -> list[dict]:
        if not supports(lang):
            raise ValueError(f"Unsupported CTC language {lang!r}")
        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim != 1 or audio.size < 400 or not np.isfinite(audio).all() or not np.ptp(audio):
            raise ValueError("CTC requires nonconstant, finite mono 16 kHz audio of at least 25 ms")
        self._load(lang)
        config = self._net.config
        if self._fa_vocab:
            # This checkpoint's <blank> is 0, whereas tokenizer <pad> is 1.
            blank = self._fa_vocab["<blank>"]
            ids, units = mms_fa.targets(text, MMS_LANGUAGES[lang], self._fa_vocab, self._romanizer)
        else:
            tok = self._processor.tokenizer
            blank = tok.pad_token_id
            ids, units = _targets(text, lang, tok.get_vocab(), tok.word_delimiter_token)
        if blank != config.pad_token_id:
            raise ValueError("CTC tokenizer and model blank IDs disagree")
        import torch

        inputs = self._processor(audio, sampling_rate=16000, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            logits = self._net(**inputs).logits[0]
            logp = logits.float().log_softmax(dim=-1).cpu().numpy()
        stride = config.inputs_to_logits_ratio
        if stride < 16 or stride * len(logp) > len(audio):
            raise ValueError("Inconsistent CTC frame stride or audio duration")
        return _align_logits(logp, ids, units, blank, stride)
