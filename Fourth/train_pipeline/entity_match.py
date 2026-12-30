"""Project old entity occurrences onto the first emitting turns of the new transcript."""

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

UNSPACED = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u0e00-\u0e7f]")
# Only for the comparison coordinates. Each actual term, including numbers and
# separators, must also occur verbatim in BOTH underlying transcripts.
HESITATION = re.compile(r"(?:呃+|(?<!\w)(?:u+m+|u+h+m*|erm+))(?=[ \t]*[,，])")
EXACT = {"exact", "punctuation", "filler"}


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


def _terms(user):
    return list(
        dict.fromkeys(
            s.strip()
            for s in user[len(ENTITY_PREFIX) : -len("\n<audio>")].split(", ")
            if s.strip()
        )
    )


def _layout(text):
    """Map characters back to raw positions. Keep lexical spaces (a part != apart)."""
    positions = [i for i, c in enumerate(text) if not c.isspace()]
    gaps = set()
    for k, (a, b) in enumerate(zip(positions, positions[1:]), 1):
        if (
            b > a + 1
            and text[a].isalnum()
            and text[b].isalnum()
            and not (UNSPACED.match(text[a]) or UNSPACED.match(text[b]))
        ):
            gaps.add(k)
    return "".join(text[i] for i in positions), positions, gaps


class _Run:
    """One uninterrupted speaker/language run, regardless of intervening WAITs."""

    def __init__(self, parts):
        self.raw = "".join(text for _, text in parts)
        self.body, self.offsets, self.gaps = _layout(self.raw)
        owners = [t for t, text in parts for _ in text]
        self.owners = [owners[i] for i in self.offsets]
        self.turns = set(self.owners)
        ignored = {
            i
            for pattern in (PAUSES, HESITATION)
            for m in pattern.finditer(self.raw)
            for i in range(*m.span())
        }
        chars = []
        self.positions = [0]
        for i in self.offsets:
            if i not in ignored:
                chars.append(self.raw[i])
            self.positions.append(len(chars))
        self.text = "".join(chars)
        self._hits = {}

    def hits(self, term):
        if term not in self._hits:
            self._hits[term] = list(self._find(term))
        return self._hits[term]

    def _find(self, term):
        needle, _, spaces = _layout(term)
        if not any(c.isalnum() for c in needle):
            return
        a = self.body.find(needle)
        while a >= 0:
            b = a + len(needle)
            first, last = self.offsets[a], self.offsets[b - 1]
            # E.g. "Mate 60" / "Pro" may lack the space at that chunk boundary.
            # Never insert a missing space in the middle of a lexical token.
            if (
                not _word_extension(
                    needle[0], self.raw[max(0, first - 2) : first][::-1]
                )
                and not _word_extension(needle[-1], self.raw[last + 1 : last + 3])
                and all(i - a in spaces for i in self.gaps if a < i < b)
                and all(
                    a + i in self.gaps or self.owners[a + i - 1] != self.owners[a + i]
                    for i in spaces
                )
            ):
                yield a, b
            a = self.body.find(needle, a + 1)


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
    # Only occurrences overlapping the hinted old answer are positives. The
    # remaining entries cannot vote for a location, even if spoken elsewhere.
    terms = [s.casefold() for s in _terms(user)]
    for speaker, run in enumerate(runs):
        if turn not in run.turns:
            continue
        spans = defaultdict(list)
        for i, term in enumerate(terms):
            for a, b in run.hits(term):
                spans[a, b].append(i)
        for a, b in sorted(spans):
            if turn not in run.owners[a:b]:
                continue
            # Nested aliases such as P2 within Ascend P2 travel with the full name.
            # Include aliases emitted in a *different* old turn of this occurrence.
            if any(x <= a and y >= b and (a, b) != (x, y) for x, y in spans):
                continue
            yield {
                "speaker": speaker,
                "term": spans[a, b][0],
                "ids": sorted(
                    {
                        i
                        for (x, y), ids in spans.items()
                        if a <= x and y <= b
                        for i in ids
                    }
                ),
                "span": [run.positions[a], run.positions[b]],
            }


def extract_old(row):
    """Store old comparison text once per recording, never copy it into new targets."""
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
    return {
        "path": path,
        "hints": hints,
        "runs": [r.text for r in runs],
        "history": "history_intervention" in row,
    }


def _project(anchor, term, old, runs, same_origin):
    """Match a specific old occurrence. Never use submission time as a veto or tie-break."""
    k = anchor["speaker"]
    if k >= len(runs):
        return None, "speaker_changed"
    if not same_origin[k]:
        return None, "speaker_changed"
    run = runs[k]
    before = old["runs"][k]
    after = run.text
    a, b = anchor["span"]
    if a == b:
        return None, "weak_anchor"
    candidates = []
    for x, y in run.hits(term.casefold()):
        lo, hi = run.positions[x], run.positions[y]
        if before[a:b] == after[lo:hi]:
            candidates.append((lo, hi, run.owners[x], run.owners[y - 1]))
    if not candidates:
        return None, "term_missing"

    if before.startswith(after):
        # Whole transcript or retained prefix: offsets disambiguate repeats even
        # if the old and new audio turns happen to contain identical replies.
        if b > len(after):
            return None, "outside_cut"
        candidates = [c for c in candidates if c[:2] == (a, b)]
        mode = "position"
    else:
        # When the transcript changed, require both available flanks, growing
        # them on repeats. Never jump to a different mention just because it
        # is closer in seconds. Identical target turns require only one hint.
        mode = "context"
        if sum(c.isalnum() for c in before[max(0, a - 4) : b + 4]) < 3:
            return None, "weak_anchor"
        width = 4
        while True:
            start = max(0, a - width)
            left, right = before[start:a], before[b : b + width]
            # If an occurrence disappeared, the remaining hit can be unique
            # in the new transcript yet belong to a different *old* mention.
            context = before[start : b + width]
            unique_old = before.find(context) == before.rfind(context)
            choices = [
                c
                for c in candidates
                if after[: c[0]].endswith(left) and after[c[1] :].startswith(right)
            ]
            if not choices:
                return None, "context_changed" if width == 4 else "ambiguous"
            candidates = choices
            if unique_old and len({c[2] for c in candidates}) == 1:
                break
            if width >= len(before):
                return None, "ambiguous"
            width *= 2
    if not candidates:
        return None, "context_changed"
    if len({c[2] for c in candidates}) != 1:
        return None, "ambiguous"
    return candidates[0], mode


def _same_turn(hint, row, lookup, speakers):
    t = lookup.get(tuple(hint["audio"]))
    if t and speakers[t - 1] == hint["speaker"]:
        status = match(hint, row["messages"][2 * t]["content"])
        if status in EXACT:
            return t, status
    return None, None


def _place(hint, old, row, times, speakers, runs, lookup, same_origin):
    """One old prompt can create several new prompts, or retain only some positives."""
    outcome = {"old_turn": hint["turn"], "new_turn": None, "new_turns": [], "terms": []}

    def finish(status, users=None):
        users = users or {}
        turns = sorted(users)
        outcome.update(
            status=status,
            new_turns=turns,
            new_turn=turns[0] if len(turns) == 1 else None,
        )
        return outcome, users

    if old["history"] or "history_intervention" in row:
        return finish("history_intervention")
    same, exact = _same_turn(hint, row, lookup, speakers)
    if not hint["anchors"]:
        # Negative-only and WAIT hints have no lexical location. Keep the old
        # exact-match policy; no speculative shifts to unrelated spoken words.
        if not same:
            return finish(
                "outside_cut" if hint["audio"][1] > times[-1][1] + 1e-8 else "no_anchor"
            )
        if row["messages"][2 * same - 1]["content"] != "<audio>":
            return finish("existing_hint")
        return finish(exact, {same: hint["user"]})

    words = _terms(hint["user"])
    positive = set()
    assigned = defaultdict(set)
    failed = []
    for anchor in hint["anchors"]:
        positive.update(anchor["ids"])
        term = words[anchor["term"]]
        point, reason = _project(anchor, term, old, runs, same_origin)
        entry = {
            "term": term,
            "run": anchor["speaker"],
            "old_span": anchor["span"],
        }
        outcome["terms"].append(entry)
        if point and row["messages"][2 * point[2] - 1]["content"] != "<audio>":
            point, reason = None, "existing_hint"
        entry["status"] = reason
        if not point:
            failed.append(reason)
            continue
        lo, hi, t, last = point
        assigned[t].update(anchor["ids"])
        entry.update(
            new_turn=t,
            end_turn=last,
            new_span=[lo, hi],
            shift_ms=round(1000 * (times[t - 1][0] - hint["audio"][0])),
        )
    if not assigned:
        return finish(failed[0])

    # Keep distractors exactly once per source group, distributed in source
    # order. Never reclassify a lost/trimmed positive as a distractor.
    targets = sorted(assigned)
    for j, i in enumerate(i for i in range(len(words)) if i not in positive):
        assigned[targets[j % len(targets)]].add(i)
    users = {}
    for t, ids in assigned.items():
        items = dict.fromkeys(words[i] for i in sorted(ids))
        users[t] = ENTITY_PREFIX + ", ".join(items) + "\n<audio>"
    if failed:
        return finish("partial", users)
    if len(users) > 1:
        return finish("split", users)
    return finish(exact if same in users else "relocated", users)


def _origins(old_runs, runs):
    # Identical/trimmed transcript with moved SPK_CHANGE markers: a run
    # number alone could now point to another speaker saying the same words.
    current = [r.text for r in runs]
    prefix = "".join(old_runs).startswith("".join(current))
    same = []
    offset = 0
    for before, after in zip(old_runs, current):
        same.append(offset == 0 if prefix or len(old_runs) != len(current) else True)
        offset += len(before) - len(after)
    return same


def inject(row, old):
    """Modify only user references after planning all old groups independently."""
    path = source_path(row)
    if path != old["path"]:
        raise ValueError("新旧热词录音路径不符")
    times, speakers, runs = _timeline(row, path)
    lookup = {tuple(bounds): t for t, bounds in enumerate(times, 1)}
    same_origin = _origins(old["runs"], runs)
    by_turn = defaultdict(list)
    outcomes = []
    for hint in old["hints"]:
        outcome, users = _place(
            hint, old, row, times, speakers, runs, lookup, same_origin
        )
        outcomes.append(outcome)
        for t, content in users.items():
            by_turn[t].append({"role": "user", "content": content})
    for t, users in by_turn.items():
        row["messages"][2 * t - 1]["content"] = merged_user(
            users, ENTITY_SPEAKER_DIGITS
        )["content"]
    return outcomes
