"""Hugging Face MMS-300M forced aligner with one shared romanized alphabet."""
from __future__ import annotations

from importlib.util import find_spec
import json
from pathlib import Path
import re
import string
import unicodedata


def vocabulary(root: Path) -> dict[str, int] | None:
    """Recognize the checkpoint by its head/labels, independent of the folder name."""
    config, vocab = root / "config.json", root / "vocab.json"
    if not (config.is_file() and vocab.is_file()):
        return None
    cfg = json.loads(config.read_bytes())
    if cfg.get("model_type") != "wav2vec2" or cfg.get("vocab_size") != 31:
        return None
    labels = json.loads(vocab.read_bytes())
    if not isinstance(labels, dict) or "<blank>" not in labels:
        return None
    expected = set(string.ascii_lowercase + "'") | {"<blank>", "<unk>", "<pad>", "</s>"}
    if (set(labels) != expected or any(type(i) is not int for i in labels.values())
            or set(labels.values()) != set(range(31)) or labels["<blank>"] != 0
            or cfg.get("pad_token_id") != labels["<blank>"]):
        raise ValueError(f"MMS-FA 词表与 CTC 输出层或空白符不一致，请检查 {root}")
    for name in ("preprocessor_config.json", "model.safetensors"):
        if not (root / name).is_file():
            raise ValueError(f"MMS-FA 缺少 {root / name}，请使用完整的 Hugging Face safetensors 目录")
    if json.loads((root / "preprocessor_config.json").read_bytes()).get("sampling_rate") != 16000:
        raise ValueError("MMS-FA 预处理配置必须为 16 kHz")
    return labels


def check_dependency():
    if find_spec("uroman") is None:
        raise ValueError("MMS-FA 需要在对齐环境安装 uroman，请运行 python -m pip install uroman==1.3.1.1")


def targets(text: str, code: str, labels: dict[str, int], romanizer):
    """Romanize whole words or unspaced Thai phrases. Retain exact source slices."""
    starts = [m.start() for m in re.finditer(r"\S+", text) if any(c.isalnum() for c in m[0])]
    if not starts:
        raise ValueError("MMS-FA transcript has no letters or digits")
    starts[0] = 0
    ids, pieces = [], []
    for start, end in zip(starts, starts[1:] + [len(text)]):
        raw = text[start:end]
        cleaned = unicodedata.normalize("NFC", raw).replace("ـ", "").strip()
        # Never silently discard a number, or attach acoustic times from nearby letters.
        if any(c.isnumeric() for c in cleaned):
            raise ValueError(f"MMS-FA {code}: a spoken reading is needed for {raw!r}")
        roman = romanizer.romanize_string(cleaned, lcode=code).lower()
        if any(c.isalnum() and c not in labels for c in roman):
            raise ValueError(f"MMS-FA {code}: incomplete romanization for {raw!r}")
        letters = [c for c in roman if c in labels]
        if not any(c.isalpha() for c in letters):
            raise ValueError(f"MMS-FA {code}: no romanized letters for {raw!r}")
        first = len(ids)
        ids.extend(labels[c] for c in letters)
        pieces.append((raw, first, len(ids)))
    return ids, pieces
