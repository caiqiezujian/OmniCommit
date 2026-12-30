"""Only the CPU policy may propose a training action. No model-generated text is copied."""

from __future__ import annotations

import re
import unicodedata as ud
from math import isfinite

from .match import _mismatch, _numbers, _strong
from .qwen_examples import RULES
from .qwen_numbers import conflict, has_quantity
from .qwen_prompt import quoted_parts
from .rejudge_match import _benign, _extra_symbol, _score, code, tokens
from .rejudge_policy import LABELS, _trim, decision

REASONS = {
    "qwen_itn": "数字引文逐项通过检查，所在位置及其余正文相符",
    "qwen_same": "各窗对应文字一致，仅排版或大小写差异",
    "qwen_minor": "所检边界相符，仅有少量内部虚词增删",
    "qwen_error": "没有取得有效的模型判定",
    "qwen_uncertain": "至少一窗缺少明确结论",
    "qwen_conflict": "模型指出数字、单位或正文冲突，文字证据不能确定哪一侧正确",
    "quote_conflict": "引文存在数值冲突、表达不完整或缺少数字读法依据",
    "quote_context": "引文外仍有正文、数字位置或符号差异",
    "unconfirmed": "模型意见未通过独立的边界和正文检查",
}


def _verdict(row, action, reason):
    if reason in LABELS:
        return decision(row, action, reason)
    return {**row, "action": action, "reason": reason, "explanation": REASONS[reason]}


def _job(row):
    """Select observed windows only. Never substitute a first pass for a failed rerun."""
    prior = row["rejudge"]["previous_reason"]
    if row["reason"] in {
        "invalid_prefix",
        "source_missing",
        "failed",
        "language",
        "empty",
        "bad_evidence",
        "too_long",
        "short",
        "mixed_last",
        "overlap",
    }:
        return {}, row["reason"]
    head, tail, second = (row.get(k) for k in ("head", "tail", "second"))
    if any(not row.get(k) for k in row.get("itn", {})):
        return {}, "failed"
    if prior == "head_number" and not head:
        return {}, "failed"
    if second is None:
        if prior != "head_number" or (
            tail and not row.get("itn", {}).get("tail", {}).get("matched")
        ):
            return {}, "failed"
    else:
        if not tail or not second or not second.get("blocks"):
            return {}, "failed"
        for field in ("partial_ref", "mixed_last", "overlap"):
            if second.get(field):
                return {}, field
        if code(tail["lang"]) != code(second["lang"]):
            return {}, "language"
        if (
            tail.get("speaker")
            and second.get("speaker")
            and tail["speaker"] != second["speaker"]
        ):
            return {}, "mixed_last"
    job = {}
    for key in ("head", "tail", "second"):
        w = row.get(key)
        if w is None:
            continue
        lang = code(w["lang"])
        if (
            lang not in RULES
            or w.get("language_mismatch")
            or _mismatch(lang, w.get("language"))
        ):
            return {}, "language"
        if (
            w.get("error")
            or w.get("category") == "error"
            or w.get("side") not in (None, "head" if key == "head" else "tail")
        ):
            return {}, "failed"
        start, end = w["start_ms"], w["end_ms"]
        if (
            not all(type(x) in (int, float) and isfinite(x) for x in (start, end))
            or not 0 <= start < end
        ):
            return {}, "bad_evidence"
        if end - start < 400:
            return {}, "short"
        blocks = w["blocks"] if key == "second" else [w["ref"]]
        text = w["text"]
        if not isinstance(blocks, list) or not all(
            isinstance(x, str) and x.strip() for x in [*blocks, text]
        ):
            return {}, "empty"
        ref = "".join(blocks)
        if max(len(ref), len(text)) > 4096:
            return {}, "too_long"
        job[key] = {
            "lang": lang,
            "ref": ref,
            "asr": text,
            "partial_ref": bool(w.get("partial_ref")),
        }
        if key == "second":
            job[key]["blocks"] = blocks
    return job, None


def make_job(row):
    try:
        return _job(row)
    except (KeyError, TypeError, AttributeError, ValueError, ArithmeticError):
        return {}, "bad_evidence"


# Preserve signs, currencies, operators and digit separators. No removal of
# filler words, arbitrary punctuation inside numbers, or normalization of values.
def _plain(s):
    s = ud.normalize("NFC", s.casefold())
    s = re.sub(r"(?<=\d)[。！？!?\s、；;“”\"]+(?=\d)", "|", s)
    return re.sub(r"(?<!\d)[.,，](?!\d)|[。！？!?\s、；;“”\"]", "", s)


_NEG = re.compile(
    r"不|沒|没|无|無|未|非|否|ない|ません|아니|않|안\s|없|\b(?:no|not|never|non|ne|pas|nicht|kein|не|нет|لا|لم|não)\b|n't",
    re.IGNORECASE,
)


def _itn_veto(item, pairs, missing_edge=None):
    lang = item["lang"]
    left, right = quoted_parts(item, pairs)
    # Check every interval, not just the concatenation after erasing numbers.
    for index, (a, b) in enumerate(zip(left, right)):
        if index == missing_edge:
            continue
        # A comma between two quoted numbers can distinguish an enumeration
        # from a single number. Never erase that boundary.
        if (
            0 < index < len(pairs)
            and not (_plain(a) or _plain(b))
            and (not a.strip() or a.strip() != b.strip())
        ):
            return "quote_context"
        if _plain(a) != _plain(b):
            return "quote_context"
    for i, (a, b) in enumerate(pairs):
        if not re.search(r"\d", a + b) or _NEG.search(a) or _NEG.search(b):
            return "quote_conflict"
        for piece, gaps in ((a, left), (b, right)):
            if any(_extra_symbol(c) for c in piece) or not has_quantity(piece, lang):
                return "quote_conflict"
            if (piece[0].isdecimal() and gaps[i][-1:].isdecimal()) or (
                piece[-1].isdecimal() and gaps[i + 1][:1].isdecimal()
            ):
                return "quote_conflict"
        if conflict(a, b, lang):
            return "quote_conflict"
    return None


def _check(key, item, reply):
    label = reply["label"]
    if label in {"conflict", "uncertain"}:
        return "qwen_" + label, None
    lang = item["lang"]
    ref, asr = item["ref"], item["asr"]
    a, b = tokens(ref, lang), tokens(asr, lang)
    if not a or not b or max(len(a), len(b)) > 256:
        return "unconfirmed", None
    if label == "itn":
        return _itn_veto(item, reply["pairs"]), None
    if label == "missing" and reply["pairs"]:
        pairs = reply["pairs"]
        veto = _itn_veto(item, pairs, 0 if key == "head" else len(pairs))
        if veto:
            return veto, None
        # Reconstruct only a temporary comparison string, using reference spellings.
        # Never credit a number without a literal, checked counterpart in this window.
        _, gaps = quoted_parts(item, pairs)
        standardized = gaps[0] + "".join(
            pair[0] + rest for pair, rest in zip(pairs, gaps[1:])
        )
        b = tokens(standardized, lang)
    score = _score(a, b, lang, key == "head", item["partial_ref"])
    if label == "same" and _plain(ref) == _plain(asr) and score["state"] == "exact":
        return None, None
    if (
        label == "minor"
        and not item["partial_ref"]
        and score["similarity"] >= 0.82
        and _numbers(a) == _numbers(b)
        and _strong(a)
        and _strong(b)
        and _benign(a, b, lang)
    ):
        return None, None
    if label == "missing" and not item["partial_ref"] and score["state"] == "missing":
        return None, score
    return "unconfirmed", None


def classify(row, answer, min_keep_ms):
    job, blocked = make_job(row)
    record = {**row, "qwen": {"previous_reason": row["reason"], **answer}}
    if blocked:
        return _verdict(record, "review", blocked)
    if "error" in answer:
        return _verdict(record, "review", "qwen_error")
    replies = answer["verdict"]
    if set(replies) != set(job):
        raise ValueError(f"第 {row['line']} 行模型窗口与来源不符")
    missing = {}
    try:
        for key, item in job.items():
            veto, gap = _check(key, item, replies[key])
            if veto:
                return _verdict(record, "review", veto)
            if gap:
                missing[key] = gap
        if not missing:
            labels = {r["label"] for r in replies.values()}
            reason = (
                "qwen_itn"
                if "itn" in labels
                else "qwen_minor"
                if "minor" in labels
                else "qwen_same"
            )
            return _verdict(record, "keep", reason)
        if set(missing) == {"head"}:
            gap = missing["head"]
            if (
                len("".join(gap["missing"])) >= 2
                and len("".join(gap["anchor"])) >= 3
                and gap["similarity"] >= 0.8
            ):
                return decision(record, "drop", "head_missing")
            return decision(record, "review", "unstable_edge")
        if set(missing) == {"tail", "second"}:
            return _trim(record, missing["tail"], missing["second"], min_keep_ms)
        return decision(record, "review", "disagree")
    except (
        IndexError,
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        ArithmeticError,
    ):
        return decision(record, "review", "bad_evidence")
