"""Compare the stored ASR windows using the same ITN as the original review."""

from __future__ import annotations

import re

from .itn import normalize
from .match import _numbers
from .number_forms import form_tags, surface_hints

ISSUES = {
    "join_exact": "合并语义块后整个窗口 ITN 一致",
    "join_numbers": "合并后数字序列一致，正文仍不同",
    "sign_unit": "数值部分相同，符号或附带单位不同",
    "ref_only": "仅标注提取到数字",
    "asr_only": "仅 ASR 提取到数字",
    "count": "两侧数字个数不同",
    "value": "个数相同，数字内容或顺序不同",
    "equal": "原规则下数字序列已一致",
    "none": "原规则两侧都未提取到数字",
    "unavailable": "缺少可比文本或归一化失败",
}
STAGES = {"head": "首轮开头", "tail": "首轮末尾", "second": "末尾复跑"}
_NUMBER_CORE = re.compile(r"[+-]?(\d+(?:[.,]\d+)?)(?:[a-z]+|[%‰])?")


def _core(number):
    match = _NUMBER_CORE.fullmatch(number)
    return match[1] if match else number


def _issue(before, joined, heard, exact):
    if before == heard:
        return "equal" if before else "none"
    if joined == heard:
        return "join_exact" if exact else "join_numbers"
    if not before:
        return "asr_only"
    if not heard:
        return "ref_only"
    if len(before) != len(heard):
        return "count"
    if list(map(_core, before)) == list(map(_core, heard)):
        return "sign_unit"
    return "value"


def _pair(item):
    # Keep timestamps for inspection, but never include audio paths or tracebacks.
    pair = {
        k: item[k] for k in ("start_ms", "end_ms", "lang", "language", "partial_ref", "error") if k in item
    }
    blocks = item.get("blocks")
    if blocks and isinstance(blocks, list) and all(isinstance(s, str) for s in blocks):
        pair["blocks"] = blocks
        pair["ref"] = "".join(blocks)
    else:
        pair["ref"] = item.get("ref") or ""
    pair["asr"] = item.get("text") or ""
    return pair


def analyze(row):
    pairs = {stage: _pair(row[stage]) for stage in STAGES if row.get(stage)}
    reason = row["reason"]
    # A head_number decision can override a perfectly good second tail result.
    if reason == "head_number":
        stage = "head"
    elif "second" in pairs or reason in {"asr_error", "read_error", "numeric"}:
        stage = "second"
    else:
        stage = "tail" if "tail" in pairs else "head"
    pair = pairs.get(stage, {})
    lang = pair.get("lang") or (pairs.get("tail", {}).get("lang") if stage == "second" else None) or "und"
    flags = []
    if reason in {"numeric", "head_number"}:
        flags.append("original_numeric")
    if pair.get("partial_ref"):
        flags.append("partial_ref")
    if stage != "head" and row.get("itn", {}).get("head", {}).get("matched") is False:
        flags.append("also_head")
    out = {
        "line": row["line"],
        "lang": lang,
        "stage": stage,
        "reason": reason,
        "pairs": pairs,
        "issue": "unavailable",
        "flags": flags,
        "forms": [],
    }
    if pair.get("error") or not pair.get("ref", "").strip() or not pair.get("asr", "").strip():
        return out
    ref, text = pair["ref"], pair["asr"]
    blocks = pair.get("blocks") or [ref]
    try:
        chunks = [normalize(block, lang) for block in blocks]
        old = [t for chunk in chunks for t in chunk]
        joined = normalize(ref, lang) if len(blocks) > 1 else old
        hyp = normalize(text, lang)
    except (ArithmeticError, ValueError, IndexError):
        flags.append("itn_error")
        return out
    if not old or not hyp:
        flags.append("empty_tokens")
        return out
    before, after, heard = map(_numbers, (old, joined, hyp))
    out["numbers"] = {"by_block": before, "joined": after, "asr": heard}
    out["issue"] = _issue(before, after, heard, bool(joined) and joined == hyp)
    if before != heard:
        flags.append("number_diff")
        if "original_numeric" not in flags:
            flags.append("other_reason_diff")
    if after != before:
        flags.append("join_changed")
        if before == heard:
            flags.append("join_breaks_match")
    if before != heard or "original_numeric" in flags:
        # Shapes describe the compared window, not a proof of the cause.
        out["forms"] = form_tags(ref, text, lang) or ["unclassified"]
    elif old != hyp:
        out["forms"] = surface_hints(ref, text, lang)
        if out["forms"]:
            flags.append("surface_only")
    return out


def analyze_batch(rows):
    return [analyze(row) for row in rows]
