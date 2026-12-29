"""Read-only switch and end-of-recording review. No model, decoding or label edits."""
from __future__ import annotations

from collections import Counter
from itertools import groupby
from types import SimpleNamespace

import orjson

from .listen_signal import measure
from .sources import audio_name
from filter_multilingual import language
from fourth_asr.annotation_tail import simple_period_offset
from fourth_asr.semantic_preparation import numeric_continuation

# Identifiers are also used by /list, the browser and the point-level exports.
TOPICS = {
    "switch": "全部换语种位置", "overlap_switch": "交叠 < 0 ms", "zero": "恰好 0 ms",
    "gap80": "间隔 (0, 80] ms", "gap200": "间隔 (80, 200] ms",
    "gap400": "间隔 (200, 400] ms", "gap_long": "间隔 > 400 ms",
    "short_zero": "缩短过的录音中出现 0 ms", "zero_quiet": "0 ms 且低能量 ≥ 80 ms",
    "short_zero_hint": "缩短过的录音中，旧标注参考 200～400 ms，现为 0 ms",
    "period": "换语种前普通句号", "period_zh": "涉及中文的换语种句号",
    "period_fast": "换语种句号且间隔 0～200 ms", "period_zh_fast": "涉及中文的句号且间隔 0～200 ms",
    "tail": "全部录音末尾", "tail_over": "末段超出音频", "tail_close": "尾隙 0～160 ms",
    "tail_near": "尾隙 (160, 320] ms", "tail_safe": "尾隙 > 320 ms 对照",
    "tail_loud": "尾隙 0～160 ms 且末端仍有能量", "audio_error": "音频时长不可读",
}
GAPS = ("overlap_switch", "zero", "gap80", "gap200", "gap400", "gap_long")
TAILS = ("<0", "[0,80]", "(80,160]", "(160,320]", "(320,500]", "(500,1000)", ">=1000")
# Compact per-row blobs keep the review index small enough for millions of rows.
FIELDS = (
    "kind", "keys", "left", "right", "from_lang", "to_lang", "left_speaker", "right_speaker",
    "left_text", "right_text", "left_start_ms", "end_ms", "start_ms", "gap_ms",
    "play_start_ms", "play_end_ms", "period", "clip_gap_ms", "old_hint_gap_ms", "cue",
)
VERSION = 1


def _gap(value):
    if value < 0:
        return GAPS[0]
    if value == 0:
        return GAPS[1]
    return GAPS[2 if value <= 80 else 3 if value <= 200 else 4 if value <= 400 else 5]


def _tail_gap(value):
    if value < 0:
        return TAILS[0]
    if value >= 1000:
        return TAILS[-1]
    return TAILS[next((i for i, n in enumerate((80, 160, 320, 500), 1) if value <= n), 5)]


def _hints(entry, route):
    """Old projected search intervals, only when the entire language route agrees."""
    regions = (entry.get("check") or {}).get("regions") or []
    intervals = []
    for r in regions:
        if not isinstance(r, dict) or not isinstance(r.get("language"), str):
            return {}
        hint = r.get("hint_ms")
        if not (isinstance(hint, list) and len(hint) == 2
                and all(type(n) in (int, float) for n in hint) and 0 <= hint[0] < hint[1]):
            hint = (None, None)
        intervals.append((language(r["language"]), *hint))
    groups = [list(g) for _, g in groupby(intervals, key=lambda x: x[0])]
    if [g[0][0] for g in groups] != route:
        return {}
    return {i: b[0][1] - a[-1][2] for i, (a, b) in enumerate(zip(groups, groups[1:]))
            if b[0][1] is not None and a[-1][2] is not None}


def _clip_gaps(row, route, audio):
    # Use the exact same sample clock and route validation as the switch aligner.
    if not row.get("synthesis") or not audio["frames"]:
        return {}
    from bc_realign.switch_windows import _clips
    grouped = _clips(row, [SimpleNamespace(lang=code) for code in route],
                     audio["frames"], audio["rate"])
    if not grouped:
        return {}
    return {i: (min(t["start_frame"] for t in b) - max(t["end_frame"] for t in a))
            * 1000 / audio["rate"] for i, (a, b) in enumerate(zip(grouped, grouped[1:]))}


def _period(phrases, codes, i):
    # A period or closing quote can occupy its own timed span.
    begin = i
    while (begin and codes[begin-1] == codes[i]
           and phrases[begin-1]["speaker"] == phrases[i]["speaker"]):
        begin -= 1
    text = "".join(p["text"] for p in phrases[begin:i+1])
    following = phrases[i+1]["text"] if i+1 < len(phrases) else ""
    return simple_period_offset(text) is not None and not numeric_continuation(text, following)


def _point(keys, left, right, a, b, gap, duration, period, cue, clip=None, hint=None):
    end = left["end"]
    start = right["start"] if right else None
    if right:
        lo, hi = max(0, min(end, start)-2000), max(end, start)+2000
        if duration is not None:
            hi = min(hi, duration)
            lo = min(lo, max(0, hi-1))
    else:
        hi = duration if duration is not None else max(0, end)
        lo = max(0, hi-4000)
    return ("switch" if right else "tail", keys, left["id"], right["id"] if right else None,
            a, b, left["speaker"], right["speaker"] if right else None,
            left["text"][-120:], right["text"][:120] if right else "",
            left["start"], end, start, gap, lo, hi, period, clip, hint, cue)


def inspect(root, row, entry, phrases, stats):
    """Exactly one tail per usable transcript. Never bridge an unknown language."""
    codes = [language(p["lang"]) for p in phrases]
    valid = [0 <= p["start"] < p["end"] for p in phrases]
    if not all(codes):
        stats["unknown_language"] += 1
    if not all(valid):
        stats["invalid_interval"] += 1
    changes = [i for i in range(len(codes)-1) if codes[i] != codes[i+1]]
    indices = [i for i in changes if codes[i] and codes[i+1] and valid[i] and valid[i+1]]
    positions = [(phrases[i]["end"], phrases[i+1]["start"]) for i in indices]
    path = audio_name(row)
    audio = measure(root, path, entry.get("clean_audio"), positions, signal=True)
    duration = audio["frames"] * 1000 / audio["rate"] if audio["rate"] else None
    stats["track:" + (audio["track"] or "unavailable")] += 1
    if audio["warning"]:
        stats["audio_warning"] += 1
    shortened = entry.get("shortened")
    if type(shortened) is not bool:
        shortened = None
    clips, old = {}, {}
    if indices and len(indices) == len(changes):
        route = [code for code, _ in groupby(codes)]
        clips = _clip_gaps(row, route, audio)
        old = _hints(entry, route)
    points = []
    for j, i in enumerate(indices):
        left, right = phrases[i:i+2]
        a, b = codes[i:i+2]
        gap = right["start"] - left["end"]  # no rounding or epsilon before testing equality
        band = _gap(gap)
        keys = ["switch", band]
        pair = a + ">" + b
        stats["pair:" + pair] += 1
        stats["band:" + pair + ":" + band] += 1
        cue = audio["cues"][j]
        if gap == 0:
            if shortened:
                keys.append("short_zero")
                if j in old and 200 <= old[j] <= 400:
                    keys.append("short_zero_hint")
            if cue.get("quiet_ms", 0) >= 80:
                keys.append("zero_quiet")
            if clips.get(j, 0) > 0:
                stats["zero_clip_gap"] += 1
        period = _period(phrases, codes, i)
        if period:
            keys.append("period")
            stats["period_pair:" + pair] += 1
            stats["period_band:" + band] += 1
            if "zh" in (a, b):
                keys.append("period_zh")
            if 0 <= gap <= 200:
                keys.append("period_fast")
                if "period_zh" in keys:
                    keys.append("period_zh_fast")
        points.append(_point(keys, left, right, a, b, gap, duration, period, cue, clips.get(j), old.get(j)))

    last = phrases[-1]
    lang = codes[-1] or "?"
    gap = duration - last["end"] if duration is not None else None
    cue = audio["cues"][-1]
    keys = ["tail"]
    if len(phrases) == 1:
        stats["single_phrase"] += 1
    if any(p["end"] > last["start"] for p in phrases[:-1]):
        stats["tail_overlap"] += 1
    if gap is None:
        keys.append("audio_error")
    elif valid[-1]:
        bucket = _tail_gap(gap)
        stats["tail_bucket:" + bucket] += 1
        stats["tail_lang:" + lang + ":" + bucket] += 1
        if gap < 0:
            keys.append("tail_over")
        elif gap <= 160:
            keys.append("tail_close")
            if cue and cue["rms_dbfs"] > -45 and cue["relative_db"] >= -12:
                keys.append("tail_loud")
        elif gap <= 320:
            keys.append("tail_near")
        else:
            keys.append("tail_safe")
    else:
        stats["invalid_tail"] += 1
    if indices:
        stats.update("switch_rows:" + k for k in keys)
    points.append(_point(keys, last, None, lang, None, gap, duration,
                         _period(phrases, codes, len(phrases)-1), cue))
    topics = set()
    for p in points:
        topics.update(p[1])
        stats.update("event:" + k for k in p[1])
    stats.update("row:" + k for k in topics)
    shared = dict(duration_ms=duration, audio_ok=duration is not None, shortened=shortened,
                  track=audio["track"], audio_error=audio["error"], audio_warning=audio["warning"])
    if entry.get("clean_audio") and entry["clean_audio"] != path:
        shared["clean_audio"] = entry["clean_audio"]
    return orjson.dumps([shared, points]), sorted(topics)


def unpack(blob):
    if not blob:
        return []
    shared, points = orjson.loads(blob)
    return [dict(zip(FIELDS, p, strict=True), index=i, **shared) for i, p in enumerate(points, 1)]


class Batch:
    """Only compact results cross the process boundary. The parent owns SQLite."""
    def __init__(self):
        self.rows = []
        self.hits = []
        self.stats = Counter()

    def add(self, root, number, row, entry, phrases, grade):
        data, topics = inspect(root, row, entry, phrases, self.stats)
        self.rows.append((number, data))
        self.hits.extend((k, number) for k in topics)
        self.stats["grade:" + grade] += 1
        self.stats.update("grade_topic:" + grade + ":" + k for k in topics)
        self.stats["rows"] += 1
