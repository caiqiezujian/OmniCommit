"""保守地识别 Fourth 流式训练正文中的中英文犹豫音，保留原有音频轮次。"""
import re

from .protocol import DIRECT, SPK_CHANGE, WAIT, get_protocol

POLICY = get_protocol("speaker")
# 对常用实词只作统计。英语候选必须是整词，保护数字、缩写、复合词和单词内部。
CANDIDATE = re.compile(
    r"呃+|嗯+|唔+|啊+|哦+|那个|然后|就是|"
    r"(?<![\w'’\-])(?:u+m+|u+h+m*|erm+|er+|h+m+|ah+|oh+|like|well|you[ \t]+know)(?![\w'’\-])",
    re.IGNORECASE,
)
EN_PAUSE = re.compile(r"(?:u+m+|u+h+m*|erm+)", re.IGNORECASE)
# 避免把德语 Was / will 等常见词当成有力的英语证据。
EN_CUE = re.compile(
    r"\b(?:i|you|we|she|they|the|this|that|there|what|which|where|when|how|"
    r"would|could|should|think|have|are|were|let|please|thanks|hello|yes|sounds good)\b",
    re.IGNORECASE,
)
EN_SUBJECT = re.compile(r"\b(?:i|we|you|she|they)[ \t]+$", re.IGNORECASE)
UM_CONTEXT = re.compile(r"\b(?:uhr|ein(?:e|en|em|es)?|ich|wir|nicht|geht|unit|microns?|micromet(?:er|re)s?)\b", re.I)
HAN = re.compile(r"[\u3400-\u9fff]")
CONTEXT = 80
PAUSE = re.compile(r"[ \t]*[,，、][ \t]*")
PRONOUN_COMMA = re.compile(r"\b(?:i|you|we|he|she|it|they),[ \t]*$", re.IGNORECASE)
LEFT = " \t\n，,、。！？!?;；:：.…"
METALANGUAGE = re.compile(
    r"(?:单词|词语|术语|发音|怎么读|叫作|写成|写作|读作|拼写|口头禅|口水词|语气词|呃字|这个字|"
    r"\b(?:word|term|letter|spell|spelled|pronounce|pronounced|called|say|says|type|typed|means|stands for)\b)",
    re.IGNORECASE,
)


def language(code):
    if not code:
        return ""
    tag = code.strip("<>").lower().replace("_", "-").split("-")[0]
    return {"eng": "en", "zho": "zh", "cmn": "zh"}.get(tag, tag)


def protected(word, left, right, continuation, lang, only, term):
    """遇到实词、引用、其他语种或缺少可靠边界时给出保留原因。"""
    chinese = word.startswith("呃")
    if not chinese and not EN_PAUSE.fullmatch(word):
        return "可能是回应、语气、连接词或实词"
    if term and word.casefold() in term.casefold():
        return "标注术语"
    if left and left[-1] not in LEFT:
        return "左侧没有停顿边界"
    if left.rstrip().endswith(('"', "'", "“", "‘", "「", "『", "《", "（", "(", "[", "【")):
        return "引号或括号内"
    if METALANGUAGE.search(left[-24:] + " " + continuation[:24]):
        return "可能在讨论词语本身"
    if chinese:
        if lang and lang != "zh":
            return "当前轮非中文"
        if not HAN.search(continuation) or continuation.startswith(("逆", "气", "一声", "了")):
            return "缺少明确中文后文或可能是实词"
    else:
        if lang and lang != "en":
            return "当前轮非英文"
        if word.isupper() or (not word.islower() and not word.istitle()):
            return "可能是缩写"
        if (left.rstrip()[-1:].isdigit() or re.match(r"\s*(?:is|means|stands for|as a|as the)\b", right, re.I)
                or (word.lower() == "um" and UM_CONTEXT.search(left + " " + continuation))):
            return "可能是单位或被讨论的单词"
        if not lang and not EN_CUE.search(left + " " + continuation):
            return "缺少英文语种证据"
        if not re.search("[A-Za-z]", continuation):
            return "缺少明确英文后文"

    pause = PAUSE.match(right)
    if not pause and not only:
        # 不带停顿标点的英文限于由英文语境支撑的独立小写词。
        if (chinese or not word.islower() or not right.startswith((" ", "\t"))
                or not EN_CUE.search(left + " " + continuation)
                or (not lang and not EN_SUBJECT.search(left)) or continuation[:1].isdigit()):
            return "停顿证据不足"
    if not continuation or not continuation[0].isalnum():
        return "后接标点或没有后续正文"
    return None


def inspect_part(body, prev, following, lang, term, allow_wait, locked):
    """只编辑一个说话段内部，绝不跨音频轮搬运文字或移动换人标签。"""
    hits, edits = [], []
    for match in CANDIDATE.finditer(body):
        word = match[0]
        a, b = match.span()
        left = (prev + body[:a])[-CONTEXT:]
        right = body[b:]
        sep = PAUSE.match(right)
        end = b + (sep.end() if sep else len(right) - len(right.lstrip(" \t")))
        rest = body[end:]
        only = not body[:a].strip() and not rest.strip()
        continuation = (rest + following)[:CONTEXT].lstrip()
        reason = locked or protected(word, left, right, continuation, lang, only, term)
        if not reason and not rest.strip():
            # 不能把当前轮的末端误当作单词边界，如 "um" + "brella"。
            if not only:
                reason = "填充词位于有正文的轮末"
            elif not allow_wait or not following.strip():
                reason = "保护说话人边界或录音尾部"
            elif not any(c.isalnum() for c in CANDIDATE.sub("", following)):
                reason = "后续一轮没有明确正文"
            elif not word.startswith("呃") and not sep and not right and not following[0].isspace():
                reason = "英文可能跨轮连成单词"
            elif (prev and prev[-1].isascii() and prev[-1].isalnum()
                  and following[0].isascii() and following[0].isalnum()):
                reason = "删除会粘连前后英文"
        if not reason:
            # I, um, agree → I agree。普通分句左侧的逗号和原有空格仍归正文。
            replacement = ""
            if sep and not word.startswith("呃") and PRONOUN_COMMA.search(body[:a]):
                a = body.rindex(",", 0, a)
                replacement = " "
            elif a and body[a-1] in ",.;:!?" and rest and rest[0].isascii() and rest[0].isalnum():
                replacement = " "
            edits.append((a, end, replacement))
        hits.append(dict(word=word, remove=not reason, reason=reason or "独立犹豫音且后有正文"))

    after = body
    for a, end, replacement in reversed(edits):
        after = after[:a] + replacement + after[end:]
    if edits and not any(c.isalnum() for c in after):
        # 只允许完整的、无标记的犹豫音轮转 WAIT，不留下标点或空说话段。
        if allow_wait and not after.strip() and following.strip() and len(hits) == 1:
            return "", hits
        for hit in hits:
            if hit["remove"]:
                hit.update(remove=False, reason="保护独立说话段或残留标点")
        return body, hits
    return after, hits


def inspect_row(row, meta=None):
    """按音频轮给出可核对的修改。空白动作、系统指令和末尾 EOS 不参与匹配。"""
    meta = meta or {}
    messages = row["messages"]
    n = len(row["audios"])
    if (not n or len(messages) not in (1 + 2*n, 3 + 2*n)
            or messages[0].get("role") != "system"):
        raise ValueError("需要一条带 audios 和 messages 的 Fourth 训练记录")
    langs = meta.get("turn_languages")
    if langs is not None and (not isinstance(langs, list) or len(langs) != n):
        raise ValueError("turn_languages 与音频轮数不匹配")
    direct = []
    for t in range(1, n+1):
        msg = messages[2*t]
        if msg["role"] != "assistant":
            raise ValueError(f"第 {t} 轮缺少 assistant")
        reply = msg["content"]
        if reply != WAIT:
            direct.append((t, POLICY.parse_reply(reply)))

    changes = []
    for i, (turn, body) in enumerate(direct):
        if not CANDIDATE.search(body):
            continue
        prev = direct[i-1][1].rsplit(SPK_CHANGE, 1)[-1][-CONTEXT:] if i else ""
        following = direct[i+1][1].split(SPK_CHANGE, 1)[0][:CONTEXT] if i+1 < len(direct) else ""
        lang = language(langs[turn-1]) if langs else ""
        parts = body.split(SPK_CHANGE)
        hits, out = [], []
        locked = "保留干预历史对齐" if "history_intervention" in row else None
        if len(parts) > 2 or (len(parts) == 2 and parts[0].strip()):
            locked = "同轮包含多个说话段"
        for k, part in enumerate(parts):
            value, found = inspect_part(part, prev if k == 0 else "",
                                        following if k == len(parts)-1 else "",
                                        lang, meta.get("term"), len(parts) == 1 and turn < n, locked)
            hits.extend(found)
            out.append(value)
        if not hits:
            continue
        result = SPK_CHANGE.join(out)
        after = POLICY.format_text(result) if result.strip() else WAIT
        changes.append(dict(turn=turn, lang=lang or None, prev=prev, before=DIRECT + body, after=after,
                            next=following, hits=hits))
    return changes
