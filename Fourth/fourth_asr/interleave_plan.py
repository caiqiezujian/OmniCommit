"""Identify likely parent recordings and plan interleaved runs of timed semantic units."""
from __future__ import annotations

from collections import Counter
from pathlib import PurePosixPath
import math
import re

from .semantic_preparation import STANDALONE, closes_clause, numeric_continuation, unfinished_tail


_DECIMAL_CLIP = re.compile(r"(.+)_([0-9]+(?:\.[0-9]+)?)_([0-9]+(?:\.[0-9]+)?)")
_EPISODE = re.compile(r"(.+)__s\d+__\d+_\d+", re.I)
_MEETING = re.compile(r"(R\d+)_M\d+_\d+", re.I)
_UUID = re.compile(r"([a-f\d]{8}(?:-[a-f\d]{4}){3}-[a-f\d]{12})(?:[-_].*)?", re.I)


def origin_key(path):
    """Conservative exclusion key across shards; never derive annotation times or speaker IDs from it."""
    stem = PurePosixPath(str(path).replace("\\", "/")).stem
    stem = re.sub(r"^acoustic_", "", stem, flags=re.I)
    stem = re.sub(r"\.aug_[a-f\d]+$", "", stem, flags=re.I)
    episode = _EPISODE.fullmatch(stem)
    if episode:
        # Some editions append a content hash before the segment number.
        return "episode:" + re.sub(r"__[a-f\d]{12}$", "", episode[1], flags=re.I).casefold()
    clip = _DECIMAL_CLIP.fullmatch(stem)
    if clip and ("." in clip[2] or "." in clip[3]):
        if float(clip[2]) >= float(clip[3]):
            return None
        # Example: videoID#01-26-56_5066.53_5094.76.wav. The clock belongs to
        # the extract, while the video identifier is case-sensitive.
        source = re.sub(r"#\d{2,}-[0-5]\d-[0-5]\d$", "", clip[1])
        return "recording:" + source if source else None
    meeting = _MEETING.fullmatch(stem)
    if meeting:
        # R may span multiple M tracks. Group them conservatively.
        return "meeting:" + meeting[1].upper()
    uuid = _UUID.fullmatch(stem)
    if uuid:
        return "uuid:" + uuid[1].lower()
    return None


def _boundary_quality(left, right, occupied_until):
    """Zero keeps neighboring units together. Prefer a sentence or a speaker turn."""
    if left.spans[-1][1] != right.spans[0][1]:
        return 4
    a, b = left.text, right.text
    if (numeric_continuation(a, b)
            or (a[-1:].isdigit() and (b[:1].isdigit() or b.startswith((".", ",", "٫", "٬", "，"))))
            or unfinished_tail(left, right)):
        return 0
    if left.phrase_end or closes_clause(a, b):
        return 4
    # Time between annotated units is evidence for a boundary, not a VAD result.
    # An overlapping earlier speaker may continue beyond left.end_ms.
    gap = right.start_ms - occupied_until
    if gap >= 500 or a.strip().casefold() in STANDALONE:
        return 3
    # A safe word boundary is explicitly written in space-separated scripts.
    # Where there is no evidence (e.g. adjacent unpunctuated Han characters),
    # keep the units together rather than inventing a cut.
    if a[-1:].isspace() or b[:1].isspace():
        return 2 if gap >= 200 else 1
    return 0


def _source_blocks(units, rng):
    """Partition a source into short contiguous runs, keeping overlap clusters indivisible."""
    boundaries = []
    occupied_until = 0.
    for i, unit in enumerate(units, 1):
        occupied_until = max(occupied_until, unit.end_ms)
        if i == len(units):
            boundaries.append((i, occupied_until, 4))
        elif units[i].start_ms >= occupied_until:
            quality = _boundary_quality(unit, units[i], occupied_until)
            if quality:
                boundaries.append((i, occupied_until, quality))

    blocks = []
    first = 0
    current = 0
    while current < len(boundaries):
        target = rng.uniform(1600, 6500)
        begin_ms = units[first].start_ms
        # Consider also the first boundary beyond the target when earlier options
        # are weak, but do not run to the end of a long recording for punctuation.
        best = current
        best_score = math.inf
        for j in range(current, len(boundaries)):
            _, end, quality = boundaries[j]
            duration = end - begin_ms
            if j > current and duration > target + 2800:
                break
            score = abs(duration - target) + (4 - quality) * 1300
            if score < best_score:
                best, best_score = j, score
        stop, finish_ms, _ = boundaries[best]
        blocks.append((first, stop, finish_ms - begin_ms))
        first, current = stop, best + 1
    # Short recordings with two meaningful parts may otherwise always be
    # consumed in one visit. Preserve the best marked internal boundary.
    if len(blocks) == 1 and len(boundaries) > 1:
        mid = (units[0].start_ms + occupied_until) / 2
        stop, end, _ = min(boundaries[:-1], key=lambda cut: (-cut[2], abs(cut[1] - mid)))
        blocks = [(0, stop, end - units[0].start_ms),
                  (stop, len(units), occupied_until - units[stop].start_ms)]
    return blocks


def plan_blocks(sources, rng, *, max_seconds=120):
    """Return (source index, first unit, exclusive stop) runs. Gaps are budgeted by the caller."""
    if not 2 <= len(sources) <= 6 or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("interleaving needs 2–6 sources and a positive duration limit")
    langs = []
    blocks = []
    for source in sources:
        languages = {lang for unit in source.units for lang, _, _ in unit.spans}
        if len(languages) != 1:
            raise ValueError("each source must contain exactly one annotated language")
        langs.append(languages.pop())
        blocks.append(_source_blocks(source.units, rng))
    language_count = len(set(langs))
    if language_count > 3:
        raise ValueError("too many languages")
    bilingual = language_count == 2
    # Two languages must both return (A B A B). Three languages need at
    # least one return (e.g. A B C A). A monolingual route has one entry.
    minimum_language_runs = 1 if language_count == 1 else 4

    for _ in range(8):
        visits = [0] * len(sources)
        lang_visits = Counter()
        sequence = []
        route = []
        time_left = max_seconds * 1000
        longest_ms = 0.
        previous = None
        while True:
            candidates = [i for i, n in enumerate(visits) if i != previous and n < len(blocks[i])
                          and blocks[i][n][2] <= time_left]
            if not candidates:
                break
            if previous is not None and all(visits):
                # A remaining indivisible monologue must not turn an already
                # interleaved conversation into mostly one last speaker.
                elapsed = max_seconds * 1000 - time_left
                candidates = [i for i in candidates if blocks[i][visits[i]][2] <= elapsed]
                if not candidates:
                    break
            # Give each source a first turn. In bilingual mixtures the opening
            # source may be short: another source of the same language can
            # supply its next turn.
            if previous is None and not bilingual:
                repeatable = [i for i in candidates if len(blocks[i]) > 1]
                candidates = repeatable or candidates
            elif previous is not None:
                different = [i for i in candidates if langs[i] != langs[previous]]
                if bilingual and not different:
                    break
                candidates = different or candidates
            pick = min(candidates, key=lambda i: (visits[i], lang_visits[langs[i]], rng.random()))
            left, right, duration = blocks[pick][visits[pick]]
            sequence.append((pick, left, right))
            time_left -= duration
            longest_ms = max(longest_ms, duration)
            visits[pick] += 1
            lang_visits[langs[pick]] += 1
            if not route or route[-1] != langs[pick]:
                route.append(langs[pick])
            previous = pick
        # Every selected source has to be heard; an actual return is mandatory.
        if min(visits) and max(visits) >= 2 and len(route) >= minimum_language_runs:
            if 2 * longest_ms <= max_seconds * 1000 - time_left:
                return sequence
    raise ValueError("sources cannot form a returning interleave within the duration limit")
