"""Reattach old user hints without importing old targets or guessing from filenames."""

from __future__ import annotations

import re
from collections import defaultdict

from migrate_entity_references import PAUSES, interval, match, source_path
from mix_chunk_lengths import merged_user

from fourth_asr.protocol import SPK_CHANGE
from fourth_asr.sft_fillers import POLICY, inspect_row
from fourth_asr.training_prompt import (
    ENTITY_PREFIX,
    ENTITY_SPEAKER_DIGITS,
    audio_user_prefix,
)

MAX_SHIFT_SECONDS = 2
CONTEXT = 4
UNSPACED = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u0e00-\u0e7f]")


def _word_extension(edge, outside):
    """Do not treat AI in chair, P2 in P20 or 5 in 12.5 as spoken hints."""
    if not edge.isalnum() or UNSPACED.match(edge) or not outside:
        return False
    ch = outside[0]
    if (ch.isalnum() and not UNSPACED.match(ch)) or ch in "_-+/#":
        return True
    if len(outside) < 2:
        return False
    return (ch == "." and outside[1].isalnum() and not UNSPACED.match(outside[1])) or (
        ch in ",，" and edge.isdigit() and outside[1].isdigit()
    )


def _canonical(text):
    """Collapse layout without changing 'a part' to 'apart' or '1 2' to '12'."""
    offsets = []
    previous = -1
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        if previous >= 0 and i > previous + 1:
            left = text[previous]
            if (
                left.isalnum()
                and ch.isalnum()
                and not (UNSPACED.match(left) or UNSPACED.match(ch))
            ):
                offsets.append(i - 1)
        offsets.append(i)
        previous = i
    return "".join(" " if text[i].isspace() else text[i] for i in offsets), offsets


def _context(text):
    return _canonical(PAUSES.sub("", text))[0]


class _Run:
    """Characters in one uninterrupted speaker/language run and their emission turns."""

    def __init__(self, parts):
        self.raw = "".join(text for _, text in parts)
        self.body, self.offsets = _canonical(self.raw)
        owners = [t for t, text in parts for _ in text]
        self.owners = [owners[i] for i in self.offsets]

    def hits(self, term):
        start = self.body.find(term)
        while start >= 0:
            end = start + len(term)
            left = self.raw[: self.offsets[start]]
            right = self.raw[self.offsets[end - 1] + 1 :]
            if not _word_extension(term[0], left[-1:-3:-1]) and not _word_extension(
                term[-1], right
            ):
                yield (start, end, _context(left)[-CONTEXT:], _context(right)[:CONTEXT])
            start = self.body.find(term, start + 1)


def _timeline(row, path):
    intervals, speakers = [], []
    runs = [[]]
    previous = 0
    for turn, ref in enumerate(row["audios"], 1):
        bounds = interval(ref, path)
        if abs(bounds[0] - previous) > 1e-8:
            raise ValueError("热词录音的音频切片不连续")
        intervals.append(bounds)
        previous = bounds[1]
        speakers.append(len(runs) - 1)
        reply = row["messages"][2 * turn]
        if reply["role"] != "assistant":
            raise ValueError("热词录音缺少对应的 assistant")
        for i, text in enumerate(
            POLICY.parse_reply(reply["content"]).split(SPK_CHANGE)
        ):
            if i:
                runs.append([])
            if text:
                runs[-1].append((turn, text.casefold()))
    return intervals, speakers, [_Run(parts) for parts in runs]


def _anchors(user, turn, runs):
    # Only a listed term actually emitted in this old turn may locate it. Negatives
    # remain in the original user string, but never vote for the new position.
    terms = {
        _canonical(s.casefold())[0]
        for s in user[len(ENTITY_PREFIX) : -len("\n<audio>")].split(", ")
    }
    for speaker, run in enumerate(runs):
        if turn not in run.owners:
            continue
        spans = {}
        for term in sorted(terms):
            if not any(c.isalnum() for c in term):
                continue
            for a, b, left, right in run.hits(term):
                if turn in run.owners[a:b]:
                    spans[a, b] = {
                        "speaker": speaker,
                        "term": term,
                        "left": left,
                        "right": right,
                        "cross": run.owners[a] != run.owners[b - 1],
                    }
        for (a, b), anchor in spans.items():
            # If both "Ascend P2" and "P2" are in the same list, use the longer match.
            if not any(x <= a and y >= b and (a, b) != (x, y) for x, y in spans):
                yield anchor


def extract_old(row):
    """Compact per-hint evidence. No audio reads, interpolation, or old prompt copying."""
    hints = []
    for t in range(1, len(row["audios"]) + 1):
        user = row["messages"][2 * t - 1]
        if user["role"] != "user":
            raise ValueError("旧录音缺少对应的 user")
        if audio_user_prefix(user["content"], ENTITY_SPEAKER_DIGITS):
            hints.append(
                {
                    "turn": t,
                    "user": user["content"],
                    "reply": row["messages"][2 * t]["content"],
                }
            )
    if not hints:
        return None
    path = source_path(row)
    times, speakers, runs = _timeline(row, path)
    clean = {
        e["turn"]: e["after"] for e in inspect_row(row) if e["before"] != e["after"]
    }
    for hint in hints:
        t = hint["turn"]
        hint.update(
            audio=times[t - 1],
            speaker=speakers[t - 1],
            clean=clean.get(t),
            anchors=list(_anchors(hint["user"], t, runs)),
        )
    return {"path": path, "hints": hints, "history": "history_intervention" in row}


def _relocate(hint, runs, times):
    if not hint["anchors"]:
        return None, "no_anchor"
    targets = set()
    for anchor in hint["anchors"]:
        speaker, term = anchor["speaker"], anchor["term"]
        if speaker >= len(runs):
            return None, "speaker_changed"
        run = runs[speaker]
        candidates = set()
        reason = "term_missing"
        for start, _, left, right in run.hits(term):
            t = run.owners[start]
            if abs(times[t - 1][0] - hint["audio"][0]) > MAX_SHIFT_SECONDS:
                reason = "too_far"
                continue
            # A short word alone is too weak to justify a new location.
            if sum(c.isalnum() for c in term + anchor["left"] + anchor["right"]) < 3:
                reason = "weak_anchor"
                continue
            if not left.endswith(anchor["left"]) or not right.startswith(
                anchor["right"]
            ):
                reason = "context_changed"
                continue
            candidates.add(t)
        if not candidates:
            return None, reason
        targets.update(candidates)
        if len(targets) > 1:
            return None, "ambiguous"
    return targets.pop(), "relocated"


def _locate(hint, row, lookup, times, speakers, runs):
    t = lookup.get(tuple(hint["audio"]))
    if t and speakers[t - 1] == hint["speaker"]:
        status = match(hint, row["messages"][2 * t]["content"])
        if status in ("exact", "punctuation", "filler") and not any(
            a["cross"] for a in hint["anchors"]
        ):
            return t, status
    if hint["audio"][1] > times[-1][1] + 1e-8:
        return None, "outside_cut"
    return _relocate(hint, runs, times)


def inject(row, old):
    """Modify only new user messages. Return one outcome for each old hint group."""
    path = source_path(row)
    if path != old["path"]:
        raise ValueError("新旧热词录音路径不符")
    times, speakers, runs = _timeline(row, path)
    lookup = {tuple(bounds): t for t, bounds in enumerate(times, 1)}
    by_turn = defaultdict(list)
    outcomes = []
    messages = row["messages"]
    for hint in old["hints"]:
        if old["history"] or "history_intervention" in row:
            t, status = None, "history_intervention"
        else:
            t, status = _locate(hint, row, lookup, times, speakers, runs)
        if t and messages[2 * t - 1]["content"] != "<audio>":
            t, status = None, "existing_hint"
        if t:
            by_turn[t].append({"role": "user", "content": hint["user"]})
        outcomes.append({"old_turn": hint["turn"], "new_turn": t, "status": status})
    for t, users in by_turn.items():
        messages[2 * t - 1]["content"] = merged_user(users, ENTITY_SPEAKER_DIGITS)[
            "content"
        ]
    return outcomes
