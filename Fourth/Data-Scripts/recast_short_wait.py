"""Plan one-turn holds on the 1 s grid without changing any source timestamps."""
from __future__ import annotations

import math
import re
import unicodedata

from filter_multilingual import language
from fourth_asr.semantic_preparation import TRAILING, closes_clause
from fourth_asr.timestamped_source import Unit


MAX_SPEECH_MS = 400
MAX_GAP_MS = 300

# Match a complete reply in its own language. In particular, Spanish sí and
# Italian sì are distinct from si, and Portuguese no is not an English answer.
_ANSWERS = {
    "zh": "好|好的|好吧|行|行啊|对|對|对的|没错|是|是的|不是|不|不行|能|可以|不可以|不用|嗯|嗯嗯|"
          "知道了|明白|明白了|收到|没问题|沒問題|谢谢|謝謝|你好|再见",
    "en": "yes|no|yeah|yep|yup|nope|right|sure|fine|correct|of course|all right|alright|"
          "got it|thanks|thank you|hi|hello|bye|goodbye|uh-huh",
    "ko": "네|예|응|아니|아뇨|아니요|맞아요|좋아요|알겠습니다|알았어요|감사합니다|고마워요|안녕하세요",
    "ja": "はい|ええ|うん|いいえ|いえ|そうです|そうですね|了解|わかりました|大丈夫|ありがとう|ありがとうございます",
    "ru": "да|нет|ага|ладно|верно|хорошо|конечно|понятно|спасибо|привет|пока",
    "fr": "oui|non|ouais|bien sûr|d'accord|merci|bonjour|salut|au revoir",
    "de": "ja|nein|doch|genau|klar|gut|richtig|alles klar|danke|danke schön|hallo|tschüss",
    "it": "sì|no|certo|bene|va bene|d'accordo|grazie|ciao|arrivederci",
    "es": "sí|no|vale|claro|bien|de acuerdo|gracias|hola|adiós",
    "pt": "sim|não|claro|certo|tá|tá bom|está bem|obrigado|obrigada|valeu|oi|olá|tchau",
    "ar": "نعم|أجل|لا|تمام|حسنا|صحيح|أكيد|حاضر|شكرا|شكرا لك|مرحبا|مع السلامة",
    "th": "ใช่|ไม่ใช่|ครับ|ค่ะ|ได้|ใช่ครับ|ใช่ค่ะ|ได้ครับ|ได้ค่ะ|ตกลง|โอเค|ขอบคุณ|ขอบคุณครับ|ขอบคุณค่ะ|สวัสดี",
}
_ARABIC_MARKS = re.compile(r"[\u0640\u064b-\u065f\u0670]")
_QUOTES = TRAILING + "“‘«‹「『【（([《》"


def _key(lang, text):
    value = unicodedata.normalize("NFKC", text).casefold().strip().strip(_QUOTES)
    if lang == "ar":
        value = _ARABIC_MARKS.sub("", value)
    return " ".join(value.replace("’", "'").split())


ANSWERS = {lang: frozenset(_key(lang, word) for word in words.split("|"))
           for lang, words in _ANSWERS.items()}


def _can_wait(units, first, stop, protected):
    """Test the entire newly ready prefix, never just its last short word."""
    left, following = units[first], units[stop]
    state = left.spans[0][:2]
    if first and (units[first-1].spans[-1][:2] != state or units[first-1].end_ms > left.start_ms):
        return False  # Includes an opening speaker marker or overlapping speech.
    if len(following.spans) != 1 or following.spans[0][:2] != state:
        return False
    speech = 0
    for i in range(first, stop):
        part, after = units[i], units[i+1]
        speech += part.end_ms - part.start_ms
        if (speech > MAX_SPEECH_MS + 1e-7 or len(part.spans) != 1 or part.spans[0][:2] != state
                or i+1 in protected or not 0 <= after.start_ms - part.end_ms <= MAX_GAP_MS + 1e-7):
            return False
        text = part.spans[0][2]
        if (closes_clause(text, after.text)
                or text.rstrip().rstrip(_QUOTES).rstrip().endswith(("—", "–", "۔", "ฯ", "๚", "๛"))):
            return False
    # A separately timed punctuation mark doesn't prove that speech continued.
    if not any(ch.isalnum() for ch in following.text):
        return False
    code = language(state[0])
    body = _key(code, "".join(units[i].spans[0][2] for i in range(first, stop)))
    return bool(body) and body not in ("ok", "okay") and body not in ANSWERS.get(code, ())


def short_wait_turns(units: list[Unit], switches, protected=()) -> list[int]:
    """Return one-based turns. A carried prefix must always leave on the next turn."""
    blocked = {t for turn in switches for t in (turn, turn+1)}
    held = []
    first = 0
    turn = 0
    for i in range(len(units)-1):
        # Prefix maximum mirrors build_sft_row even when a short interjection
        # ends before a preceding speaker. Only full seconds can be deferred.
        turn = max(turn, math.ceil(units[i].end_ms / 1000))
        following = units[i+1]
        if following.end_ms <= turn * 1000:
            continue
        if (turn not in blocked and following.start_ms < turn * 1000
                and _can_wait(units, first, i+1, protected)):
            held.append(turn)
            blocked.add(turn+1)
        first = i+1
    return held
