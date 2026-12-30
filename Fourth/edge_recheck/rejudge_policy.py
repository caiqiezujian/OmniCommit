"""One decision per final pending recording, using only saved edge evidence."""

from __future__ import annotations

from math import isfinite

from .rejudge_match import code, compare, tokens

LABELS = {
    "itn_match": "新 ITN 消除数字差异，所检端点和窗口正文一致",
    "same_text": "所检端点和窗口归一化正文一致",
    "interior": "所检端点一致，仅有少量内部虚词增删",
    "covered_edge": "标注内侧超出首轮取窗，所覆盖外沿文字一致",
    "head_missing": "首轮开头缺少明确的标注前缀，其余正文连续匹配",
    "last_only": "首轮和复跑缺少同一后缀，仅涉及最后一个外层块",
    "multiple_blocks": "两次末尾转录缺少同一后缀，跨越多个外层块",
    "too_short_after_trim": "两次均缺同一后缀，去尾后无可用块或剩余标注过短",
    "numeric": "数字、正负号、币种或百分比仍有差异",
    "protected": "边界缺失涉及单位、符号或标识符",
    "language": "语种不明或标注与识别语种冲突",
    "invalid_prefix": "去尾后的标注前缀无法核对",
    "source_missing": "缺少去尾所需的原始时间戳或偏移",
    "empty": "缺少可比较的标注或识别文本",
    "too_long": "比较窗口异常长",
    "short": "窗口或文字过短",
    "failed": "原始读取或 ASR 失败，或缺少必要的复核证据",
    "mixed_last": "末块内含多个语种或说话人",
    "overlap": "时间戳存在交叠或去尾边界无效",
    "partial_ref": "取窗没有完整覆盖所需标注",
    "disagree": "两次末尾转录对缺失位置的证据不一致",
    "same_window": "两次缺失来自同一取窗，证据不足以裁切",
    "repeated": "缺失位置邻近重复内容",
    "unstable_edge": "开头或末尾文字不稳定",
    "unstable_previous": "尚未确认拟保留的上一块末端",
    "context": "窗口内存在超出虚词容忍范围的差异",
    "boundary": "语义块边界跨越归一化单元，无法确定去尾范围",
    "bad_evidence": "窗口或时间字段无效",
}
_OK = {"exact", "fuzzy", "partial"}


def decision(row, action, reason, trim=None):
    result = {**row, "action": action, "reason": reason, "explanation": LABELS[reason]}
    result.pop("trim", None)
    if trim is not None:
        result["trim"] = trim
    return result


def _trim(row, first, last, min_keep_ms):
    short, win = row["tail"], row["second"]
    missing = last["missing"]
    if first.get("missing") != missing or first.get("anchor", [])[-2:] != last["anchor"][-2:]:
        return decision(row, "review", "disagree")
    if any(w.get("partial_ref") for w in (short, win)):
        return decision(row, "review", "partial_ref")
    for w in (short, win):
        if not 0 <= w["start_ms"] < w["end_ms"]:
            return decision(row, "review", "bad_evidence")
    if short["start_ms"] == win["start_ms"] and short["end_ms"] == win["end_ms"]:
        return decision(row, "review", "same_window")
    blocks, count, lang = win["blocks"], win["block_count"], win["lang"]
    if type(count) is not int or count < len(blocks) or win["first_block"] + len(blocks) - 1 != count:
        return decision(row, "review", "bad_evidence")
    prefix = tokens("".join(blocks[:-1]), lang)
    final = tokens(blocks[-1], lang)
    if not final or prefix + final != tokens("".join(blocks), lang):
        return decision(row, "review", "boundary")
    # The missing test required the entire observed prefix to match exactly.
    # This makes the preceding endpoint verifiable, even if part of the final
    # block was heard. Never infer a time from characters or cut inside a span.
    if len(missing) > len(final):
        return decision(row, "drop", "multiple_blocks")
    if count == 1:
        return decision(row, "drop", "too_short_after_trim")
    if not win["has_previous"] or len(blocks) < 2 or not tokens(blocks[-2], lang):
        return decision(row, "review", "unstable_previous")
    begin, end, start, duration = (
        win[k] for k in ("first_start_ms", "previous_end_ms", "last_start_ms", "duration_ms")
    )
    if not all(type(v) in (float, int) and isfinite(v) for v in (begin, end, start, duration)):
        return decision(row, "review", "bad_evidence")
    if not 0 <= begin < end <= start < duration or not win["start_ms"] < end <= win["end_ms"]:
        return decision(row, "review", "overlap")
    if end - begin < min_keep_ms:
        return decision(row, "drop", "too_short_after_trim")
    trim = {
        "remove_block": count,
        "keep_blocks": count - 1,
        "remove_text": blocks[-1],
        "keep_audio_ms": [0, end],
    }
    return decision(row, "trim_tail", "last_only", trim)


def _classify(row, meta, min_keep_ms):
    # Failure to rebuild the previous prefix is a source problem. Text matching
    # must never bypass it.
    if row["reason"] == "invalid_prefix":
        return decision(row, "review", "invalid_prefix")
    head, tail, second = row.get("head"), row.get("tail"), row.get("second")
    if head:
        meta["head"] = compare(head, head=True)
    if tail:
        meta["first_tail"] = compare(tail)
    if second:
        meta["tail"] = compare(second)
    if row["reason"] == "head_number" and not head:
        return decision(row, "review", "failed")
    if any(not row.get(side) for side in row.get("itn", {})):
        return decision(row, "review", "failed")
    # A head-only candidate didn't need a rerun. Any pending tail does.
    if not second and (
        row["reason"] != "head_number" or (tail and not row.get("itn", {}).get("tail", {}).get("matched"))
    ):
        return decision(row, "review", "failed")
    if second is not None:
        if not tail or not second or second.get("error") or not second.get("blocks"):
            return decision(row, "review", "failed")
        for k in ("mixed_last", "overlap", "partial_ref"):
            if second.get(k) or row["reason"] == k:
                return decision(row, "review", k)
        if code(tail.get("lang")) != code(second.get("lang")):
            return decision(row, "review", "language")
        if tail.get("speaker") and second.get("speaker") and tail["speaker"] != second["speaker"]:
            return decision(row, "review", "mixed_last")
    checks = [meta[k] for k in ("head", "first_tail", "tail") if k in meta]
    for check in checks:
        if check["state"] == "review":
            return decision(row, "review", check["reason"])
    if head and meta["head"]["state"] == "missing":
        gap = meta["head"]["missing"]
        if head.get("partial_ref"):
            return decision(row, "review", "partial_ref")
        # There is no head rerun. Only a plain, substantial prefix omission
        # followed by an intact, sufficiently long remainder can trigger a drop.
        if (
            len("".join(gap)) < 2
            or len("".join(meta["head"]["anchor"])) < 3
            or meta["head"]["similarity"] < 0.80
            or any(w["state"] == "missing" for w in checks[1:])
        ):
            return decision(row, "review", "unstable_edge")
        return decision(row, "drop", "head_missing")
    if second and meta["tail"]["state"] == "missing":
        return _trim(row, meta["first_tail"], meta["tail"], min_keep_ms)
    if any(c["state"] not in _OK for c in checks):
        return decision(row, "review", "disagree")
    states = {c["state"] for c in checks}
    if "fuzzy" in states:
        return decision(row, "keep", "interior")
    if "partial" in states:
        return decision(row, "keep", "covered_edge")
    fixed = any(meta.get(k, {}).get("itn_resolved") for k in ("head", "tail"))
    return decision(row, "keep", "itn_match" if fixed else "same_text")


def classify(row, min_keep_ms=3000):
    if row.get("action") != "review":
        raise ValueError(f"第 {row.get('line')} 行不属于待复核范围")
    lang = next(
        (
            row[k]["lang"]
            for k in (
                ("head", "second", "tail") if row["reason"] == "head_number" else ("second", "tail", "head")
            )
            if isinstance(row.get(k), dict) and isinstance(row[k].get("lang"), str) and row[k]["lang"]
        ),
        "und",
    )
    meta = {"previous_reason": row["reason"], "lang": lang}
    record = dict(row, rejudge=meta)
    # Old alignment refers to the previous decision only.
    if "alignment" in record:
        record["previous_alignment"] = record.pop("alignment")
    try:
        return _classify(record, meta, min_keep_ms)
    except (KeyError, IndexError, ValueError, ArithmeticError, TypeError, AttributeError):
        return decision(record, "review", "bad_evidence")


def batch(task):
    rows, min_keep_ms = task
    return [classify(row, min_keep_ms) for row in rows]
