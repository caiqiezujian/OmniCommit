"""Accept the saved Qwen text verdict. Locate missing edges only for cut decisions."""

from __future__ import annotations

from .qwen_policy import make_job
from .qwen_prompt import LABELS, quoted_parts
from .rejudge_match import _score, tokens
from .rejudge_policy import LABELS as RULE_REASONS
from .rejudge_policy import _trim, decision

ACCEPTED = frozenset({"same", "minor", "itn"})
_REASONS = {
    "qwen_itn": "Qwen 认可所有受检窗口，其中含等价数字读法",
    "qwen_minor": "Qwen 认可所有受检窗口，其中含轻微内部差异",
    "qwen_same": "Qwen 判断所有受检窗口一致或仅有排版差异",
    "qwen_error": "未取得有效模型回答",
    "qwen_conflict": "至少一窗被 Qwen 判为实质冲突",
    "qwen_uncertain": "至少一窗被 Qwen 判为证据不足",
}


def _locate(item, reply, *, head):
    """Locate a deletion, never rescore a positive text verdict or infer time from text."""
    lang = item["lang"]
    heard = item["asr"]
    pairs = reply["pairs"]
    if pairs:
        # The checkpoint reader has already verified the verbatim quotes.
        # Treat them as heard, using their reference spelling for this match only.
        ref_gaps, gaps = quoted_parts(item, pairs)
        heard = gaps[0] + "".join(pair[0] + rest for pair, rest in zip(pairs, gaps[1:]))
    a, b = tokens(item["ref"], lang), tokens(heard, lang)
    if not a or not b or max(len(a), len(b)) > 256:
        return None
    score = _score(a, b, lang, head, False)
    if score["state"] != "missing":
        return None
    if pairs:
        # A quoted span is positive evidence. The omitted text must lie
        # wholly outside the first/last quote, even for repeated numerals.
        lost = score["missing"]
        edge = tokens(ref_gaps[0 if head else -1], lang)
        if (edge[: len(lost)] if head else edge[-len(lost) :]) != lost:
            return None
    return score


def classify(row, answer, min_keep_ms=3000):
    """Use all required windows of one recording, including any negative verdict."""
    record = {**row, "qwen": {"previous_reason": row["reason"], **answer}}
    record.pop("trim", None)

    def result(reason):
        action = (
            "keep" if reason in {"qwen_itn", "qwen_minor", "qwen_same"} else "review"
        )
        return {
            **record,
            "action": action,
            "reason": reason,
            "explanation": _REASONS[reason],
        }

    if "blocked" in answer:
        reason = answer["blocked"]
        return decision(
            record, "review", reason if reason in RULE_REASONS else "failed"
        )
    if "error" in answer:
        return result("qwen_error")
    job, blocked = make_job(row)
    if blocked:
        return decision(record, "review", blocked)
    replies = answer["verdict"]
    if not replies or set(replies) != set(job):
        raise ValueError(f"第 {row['line']} 行模型窗口与来源不符")
    labels = {reply["label"] for reply in replies.values()}
    if not labels <= LABELS.keys():
        raise ValueError(f"第 {row['line']} 行存在未知的模型标签")
    if labels <= ACCEPTED:
        return result(
            "qwen_itn"
            if "itn" in labels
            else "qwen_minor"
            if "minor" in labels
            else "qwen_same"
        )
    if "conflict" in labels:
        return result("qwen_conflict")
    if "uncertain" in labels:
        return result("qwen_uncertain")

    # A single missing tail, disagreement, or simultaneous defects at both
    # ends cannot establish one safe edit to the original timestamp blocks.
    missing = {side for side, reply in replies.items() if reply["label"] == "missing"}
    if missing not in ({"head"}, {"tail", "second"}):
        return decision(record, "review", "disagree")
    if any(job[side]["partial_ref"] for side in missing):
        return decision(record, "review", "partial_ref")
    try:
        gaps = {}
        for side in sorted(missing):
            gap = _locate(job[side], replies[side], head=side == "head")
            if gap is None:
                return decision(record, "review", "unstable_edge")
            gaps[side] = gap
        if "head" in gaps:
            gap = gaps["head"]
            if (
                len("".join(gap["missing"])) >= 2
                and len("".join(gap["anchor"])) >= 3
                and gap["similarity"] >= 0.8
            ):
                return decision(record, "drop", "head_missing")
            return decision(record, "review", "unstable_edge")
        return _trim(record, gaps["tail"], gaps["second"], min_keep_ms)
    except (
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        ValueError,
        ArithmeticError,
    ):
        return decision(record, "review", "bad_evidence")
