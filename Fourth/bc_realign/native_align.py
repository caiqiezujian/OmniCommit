"""Timestamp the accepted 27B phrases. No speech recognition or text rewriting."""
from __future__ import annotations

from itertools import groupby

from . import acoustic, ctc
from .batching import ExhaustedOOM, RATE

MAX_MS = 90000


def _owners(units):
    """Preserve every original ownership boundary, including same-language turns."""
    first = 0
    for _, group in groupby(units, key=lambda u: (u["block"], u["language"], u["speaker"])):
        items = list(group)
        yield first, items
        first += len(items)


def _windows(job, units, duration):
    """One joint clock for ordinary Qwen audio. Old hints locate local windows only."""
    whole = duration <= MAX_MS and all(u["lang"] in acoustic.QWEN for u in units)
    owners = list(_owners(units))
    if whole and (len(owners) == 1 or not (job.get("overlap") or job.get("suspected_overlap"))):
        return [(0, len(units), 0, duration)]
    if len(owners) == 1 and duration <= MAX_MS:
        return [(0, len(units), 0, duration)]

    # Never use an invented full-recording hint for one side of a language
    # switch. An old acoustic overlap may be real, so leave its windows separate.
    if any(not u.get("search_ms") or not 0 <= u["search_ms"][0] < u["search_ms"][1] <= duration+1
           for u in units):
        raise ValueError("local alignment requires a search interval for each phrase")
    regions = list(acoustic.ranges(units)) if duration > MAX_MS else owners
    bounds = [(min(u["start_ms"] for u in part), max(u["end_ms"] for u in part))
              for _, part in regions]
    result = []
    for i, ((first, part), (a, b)) in enumerate(zip(regions, bounds)):
        before = (a - bounds[i-1][1]) // 2 if i else a
        after = (bounds[i+1][0] - b) // 2 if i+1 < len(bounds) else duration-b
        left, right = a - min(320, max(0, before)), b + min(320, max(0, after))
        if not 40 <= right-left <= MAX_MS:
            raise ValueError(f"invalid local search window {left}..{right} ms")
        result.append((first, len(part), left, right))
    return result


def _request(samples, units, left, right, duration, qwen):
    scale = RATE // 1000
    audio = samples[left*scale:None if right == duration else right*scale]
    if qwen:
        return audio, [(acoustic.reading(u), acoustic.QWEN[u["lang"]]) for u in units], right-left
    return audio, " ".join(map(acoustic.reading, units)), units[0]["lang"]


def _record_clock(check, info, first, left):
    check["zero_words"] += info["zero_words"]
    check["max_move_ms"] = max(check["max_move_ms"], info["max_move_ms"])
    for number, raw, end in info.get("end_edits", []):
        raw, end = raw+left, end+left
        if (raw+999)//1000 != (end+999)//1000:
            check["turn_edits"].append([number+first, raw, end])
    if not info["valid"]:
        raise ValueError(info.get("error", "invalid native phrase timing"))


def _assign(ev, units, first, left, right, prediction, qwen):
    if isinstance(prediction, ValueError):
        raise prediction
    if qwen:
        intervals, info = prediction
        _record_clock(ev["native_check"], info, first, left)
        intervals = [(a+left, b+left) for a, b in intervals]
    else:
        groups = acoustic.project_run(units, prediction, left, right)
        intervals = [(g[0]["start_ms"], g[-1]["end_ms"]) for g in groups]
    if len(intervals) != len(units):
        raise ValueError("wrong number of aligned phrases")
    for j, (u, (start, end)) in enumerate(zip(units, intervals), first):
        if not left <= start < end <= right:
            raise ValueError(f"invalid phrase {j+1} in window {left}..{right} ms")
        # Transport exactly one phrase interval to precut.rebuild. Never export
        # the aligner's tokenization or pronunciation as the written transcript.
        ev["words"][j] = [dict(text=u["text"], start_ms=start, end_ms=end)]


def _complete(ev, units):
    check = ev["native_check"]
    check["changed_turns"] = len(check["turn_edits"])
    previous = 0
    for j, group in enumerate(ev["words"]):
        if group is None:
            raise ValueError(f"missing timestamp for phrase {j+1}")
        start, end = group[0]["start_ms"], group[0]["end_ms"]
        if start < previous:
            raise ValueError(f"overlapping phrase {j+1} starts at {start} before {previous} ms")
        if j and units[j]["block"] != units[j-1]["block"] and start-previous > 1000:
            check.setdefault("long_switch_gaps", []).append([j+1, start-previous])
        previous = end
    check["valid"] = True


def _fail(ev, code, detail):
    ev.update(issues=[code], detail=detail)
    ev.pop("words", None)


def align_rows(rows, models, prepared):
    out, ready = prepared
    work = {True: [], False: []}
    for job, ev in zip(rows, out):
        ev["granularity"] = "phrase"
        if job.get("issue"):
            ev["source_issue"] = True
    for i, (samples, units) in ready.items():
        ev = out[i]
        duration = ev["duration_ms"]
        if not units:
            _fail(ev, "invalid_source", "no accepted phrases")
            continue
        missing = set(ev["languages"]) - set(acoustic.QWEN)
        if any(not ctc.supports(lang) or models.ctc is None for lang in missing):
            _fail(ev, "unsupported_language", "no configured aligner for " + ", ".join(sorted(missing)))
            continue
        try:
            windows = _windows(rows[i], units, duration)
        except ValueError as exc:
            _fail(ev, "invalid_source", str(exc))
            continue
        route = "local" if len(windows) > 1 or windows[0][2:] != (0, duration) else "whole"
        ev.update(words=[None]*len(units), runs=[],
                  native_check=dict(valid=False, route=route, zero_words=0, max_move_ms=0,
                                    turn_edits=[], changed_turns=0))
        for first, count, left, right in windows:
            part = units[first:first+count]
            qwen = part[0]["lang"] in acoustic.QWEN
            for offset, group in _owners(part):
                ev["runs"].append(dict(first_unit=first+offset+1, unit_count=len(group),
                                       lang=group[0]["lang"], speaker=group[0]["speaker"],
                                       backend="qwen" if qwen else "ctc", window_ms=[left, right]))
            request = _request(samples, part, left, right, duration, qwen)
            work[qwen].append((i, first, part, left, right, request))

    for qwen, tasks in work.items():
        if not tasks:
            continue
        infer = models.align_joint if qwen else models.align
        results = infer([task[-1] for task in tasks])
        if len(results) != len(tasks):
            raise RuntimeError("alignment results do not match the scheduled windows")
        for (i, first, part, left, right, _), prediction in zip(tasks, results):
            ev = out[i]
            if ev["issues"]:
                continue
            try:
                _assign(ev, part, first, left, right, prediction, qwen)
            except (ValueError, IndexError, OverflowError) as exc:
                _fail(ev, "oom" if isinstance(exc, ExhaustedOOM) else "alignment_failed",
                      f"{'qwen' if qwen else 'ctc'} window {left}..{right} ms: {exc}")
    for i, (_, units) in ready.items():
        ev = out[i]
        if not ev["issues"]:
            try:
                _complete(ev, units)
            except ValueError as exc:
                _fail(ev, "alignment_failed", str(exc))
    return out
