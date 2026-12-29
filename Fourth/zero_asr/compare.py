"""Screen zero-gap switches. This is transcript evidence, never a new timestamp."""
from __future__ import annotations

import re
import unicodedata as ud
from difflib import SequenceMatcher


REASONS = {
    "left_missing": "左侧末尾缺字词", "right_missing": "右侧开头缺字词",
    "left_extra": "左侧末尾多字词", "right_extra": "右侧开头多字词",
    "left_to_right": "左侧缺失的末尾出现在右侧开头",
    "right_to_left": "右侧缺失的开头出现在左侧末尾",
    "later_recovers": "切点后移后左侧末尾恢复，右侧开头稳定",
    "earlier_recovers": "切点前移后右侧开头恢复，左侧末尾稳定",
    "conflict": "两个方向的证据冲突或均可恢复", "language": "检测语种与标注不同",
    "short": "一侧不足 400 ms 或仅有一个有效字符",
    "empty_ref": "缺少有效标注正文", "empty_asr": "有一侧未识别出文字",
    "poor_match": "至少一侧整体文本差异大，难以判断边界",
    "number": "边界差异涉及数字，需注意读法与格式",
}

# Keep the comparison worker independent of ASR, torch and alignment imports.
_NAMES = dict(zh="chinese", yue="cantonese", en="english", fr="french", de="german",
              it="italian", ja="japanese", ko="korean", pt="portuguese", ru="russian",
              es="spanish", ar="arabic", th="thai", vi="vietnamese", id="indonesian",
              tr="turkish", hi="hindi", ms="malay", nl="dutch", sv="swedish", da="danish",
              fi="finnish", pl="polish", cs="czech", fil="filipino", fa="persian",
              el="greek", hu="hungarian", mk="macedonian", ro="romanian")


def _tokens(text):
    """Keep alphabetic words intact so that e.g. 'I' cannot transfer into 'it'."""
    result = []
    prev = None
    for c in ud.normalize("NFKC", text or "").casefold():
        if c in "'’" or ud.category(c) == "Cf":
            continue
        if ud.category(c).startswith("M") and prev:
            result[-1] += c  # Thai vowels, Arabic marks, etc.
            continue
        if not c.isalnum():
            prev = None
            continue
        if c.isdecimal():
            c, group = str(ud.decimal(c)), "digit"
        elif ("\u0e00" <= c <= "\u0e7f" or "\u3040" <= c <= "\u30ff"
              or "\u3400" <= c <= "\u9fff" or "\uac00" <= c <= "\ud7af"
              or "\U00020000" <= c <= "\U000323af"):
            group = "char"
        else:
            group = "word"
        if group == prev and group != "char":
            result[-1] += c
        else:
            result.append(c)
        prev = group
    return result


def _edge(side, right):
    # Compare from the outside in. Only the last edit touching the cut is
    # directional evidence. A missing word elsewhere is not a boundary slip.
    ref, hyp = _tokens(side["ref"]), _tokens(side["text"])
    a, b = "".join(ref), "".join(hyp)
    missing, extra, anchor, score = [], [], len(a), 1.0 if a else 0.0
    if a != b:
        score = SequenceMatcher(None, a, b, autojunk=False).ratio()
        step = -1 if right else 1
        ref, hyp = ref[::step], hyp[::step]
        ops = SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes()
        if ops[-1][0] != "equal":
            _, i, j, k, v = ops.pop()
            missing, extra = ref[i:j][::step], hyp[k:v][::step]
        anchor = sum(map(len, ref[ops[-1][1]:ops[-1][2]])) if ops else 0
    lang = side["lang"]
    heard = set(re.findall("[a-z]+", (side.get("language") or "").lower()))
    mismatch = lang in _NAMES and bool(heard) and not {lang, _NAMES[lang]} & heard
    return dict(similarity=round(score, 4),
                missing=missing, extra=extra, anchor_chars=anchor, language_mismatch=mismatch,
                ref_chars=len(a), asr_chars=len(b), duration_ms=side["end_ms"] - side["start_ms"])


def _stable(edge):
    return (not edge["missing"] and not edge["extra"] and edge["anchor_chars"] >= 2
            and edge["similarity"] >= 0.7 and edge["duration_ms"] >= 400)


def _transfer(source, target):
    # The missing units must be additional units in the opposite transcript,
    # not just ordinary words which the other side also happens to contain.
    return (source["missing"] and not source["extra"] and not target["missing"]
            and target["extra"] == source["missing"]
            and min(source["anchor_chars"], target["anchor_chars"]) >= 2)


def _recovered(source, other, new_source, new_other):
    # A single weak syllable or isolated article recovered only by adding
    # context may be a language-model completion. Keep those for review.
    lost = sum(map(len, source["missing"]))
    return (lost >= 2 and not source["extra"] and source["anchor_chars"] >= 2
            and _stable(new_source) and new_source["anchor_chars"] >= lost + 2
            and new_source["similarity"] > source["similarity"]
            and _stable(new_other) and new_other["similarity"] >= other["similarity"])


def diagnose(left: dict, right: dict, shifted: dict | None = None) -> dict:
    """Positive offsets move the cut later (more audio on the left)."""
    a, b = _edge(left, False), _edge(right, True)
    reasons = [name + "_" + kind for name, edge in (("left", a), ("right", b))
               for kind in ("missing", "extra") if edge[kind]]
    changed = bool(reasons)
    if min(a["ref_chars"], b["ref_chars"]) == 0:
        reasons.append("empty_ref")
    elif min(a["ref_chars"], b["ref_chars"]) == 1 or min(a["duration_ms"], b["duration_ms"]) < 400:
        reasons.append("short")
    if min(a["asr_chars"], b["asr_chars"]) == 0:
        reasons.append("empty_asr")
    elif min(a["similarity"], b["similarity"]) < 0.55:
        reasons.append("poor_match")
    if any(c.isdecimal() for e in (a, b) for t in e["missing"] + e["extra"] for c in t):
        reasons.append("number")
    if a["language_mismatch"] or b["language_mismatch"]:
        reasons.append("language")

    if _transfer(a, b):
        reasons.append("left_to_right")
    if _transfer(b, a):
        reasons.append("right_to_left")
    offsets = []
    wrong_way = False
    for delta, (l, r) in (shifted or {}).items():
        x, y = _edge(l, False), _edge(r, True)
        delta = int(delta)
        # If a missing edge also reappears when that side hears LESS audio,
        # the extra text may be a completion rather than a boundary slip.
        restores_left = _recovered(a, b, x, y)
        restores_right = _recovered(b, a, y, x)
        if (delta < 0 and restores_left) or (delta > 0 and restores_right):
            wrong_way = True
        if delta > 0 and restores_left:
            reasons.append("later_recovers")
        elif delta < 0 and restores_right:
            reasons.append("earlier_recovers")
        else:
            continue
        offsets.append(delta)
    early = "left_to_right" in reasons or "later_recovers" in reasons
    late = "right_to_left" in reasons or "earlier_recovers" in reasons
    weak = bool({"empty_ref", "empty_asr", "short", "poor_match", "number"} & set(reasons))
    if weak:
        category = "uncertain"
    elif (early and late) or wrong_way:
        category = "review"
        reasons.append("conflict")
    elif early or late:
        category = "suspect_early" if early else "suspect_late"
    elif changed:
        category = "review"
    elif "language" in reasons:
        category = "uncertain"
    else:
        category = "consistent"
    probe = shifted is None and changed and not weak and min(a["anchor_chars"], b["anchor_chars"]) >= 2
    return dict(category=category, reasons=list(dict.fromkeys(reasons)), probe=probe,
                edges=dict(left=a, right=b), supporting_offsets_ms=offsets)
