"""Batch independent language ranges and resolve failures without inventing phrase times."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby

import numpy as np

from . import acoustic, ctc, native_align, precut, switch_source as source, switch_windows as windows
from .batching import ExhaustedOOM
from .switch_source import BAD_SOURCE


@dataclass
class Choice:
    units: list
    times: list
    origins: list
    mode: str
    bounds: tuple
    clock: dict | None = None

    @property
    def fresh(self):
        return self.clock is not None


@dataclass
class Recording:
    row: dict
    wave: object
    parts: list
    ev: dict


def _clock(route):
    return dict(valid=False, route=route, zero_words=0, max_move_ms=0, turn_edits=[], changed_turns=0)


def _pending(ev, code, detail):
    ev.update(issues=[code], detail=str(detail))
    ev["switch_check"]["outcome"] = "pending"


def _retain(row, ev, code, detail):
    """Restore the entire old layout only after checking text, attribution and time."""
    try:
        languages, durations = source.validate_original(row, ev["recording_ms"])
    except BAD_SOURCE as exc:
        _pending(ev, code, f"{detail}. 原标注不可复用，{exc}")
        return
    clock = _clock("original")
    clock["valid"] = True
    ev.update(native_check=clock, retained_row=True, issues=[], languages=languages, old_lengths=durations)
    for field in ("overlap_starts", "new_phrases", "old_phrases"):
        ev["switch_check"].pop(field, None)
    ev["switch_check"].update(outcome="original", reason=code, detail=str(detail))


def prepare_rows(rows, root, originals, readers=None):
    """Prefetch source rows, clean WAVs and any verified overlap donors before inference."""
    out = [dict(merged_line=j["merged_line"], issues=[], granularity="phrase",
                switch_check=dict(outcome="pending")) for j in rows]

    def prepare(args):
        i, row = args
        job, ev = rows[i], out[i]
        if originals.overlap(job):
            job = dict(job, overlap=True)
            ev["switch_check"]["overlap"] = True
        issue = job.get("issue")
        if issue:
            ev["switch_check"]["source_issue"] = issue
        if issue and issue != "semantic_failed":
            _pending(ev, issue, job["detail"])
            ev["source_issue"] = True
            return
        try:
            samples, _, frames, rate = acoustic.read_audio(job, root, with_clock=True)
        except (TypeError, OSError, ValueError, RuntimeError, AttributeError) as exc:
            _pending(ev, issue or "audio_error", exc)
            if issue:
                ev["source_issue"] = True
            return
        # Fractional last milliseconds may exist on old spans. Model intervals are integer ms.
        duration = frames*1000 // rate
        ev.update(duration_ms=duration, recording_ms=frames*1000/rate)
        if issue:
            _retain(row, ev, issue, job["detail"])
            if ev["issues"]:
                ev["source_issue"] = True
            return
        try:
            parts = windows.regions(job, row, duration, frames, rate, root)
        except BAD_SOURCE as exc:
            _retain(row, ev, "invalid_source", exc)
            return
        ev["languages"] = sorted({part.lang for part in parts})
        return Recording(row, samples, parts, ev)

    mapper = readers.map if readers else map
    ready = {i: rec for i, rec in enumerate(mapper(prepare, enumerate(originals.rows(rows)))) if rec}
    if len(ready) + sum(bool(e["issues"] or e.get("retained_row")) for e in out) != len(rows):
        raise ValueError("原始记录数量与短语清单不符")
    return out, ready


def _request(rec, part, mode, left, right):
    if not 0 <= left < right <= rec.ev["duration_ms"] or not 40 <= right-left <= native_align.MAX_MS:
        raise ValueError(f"invalid window {left}..{right} ms")
    qwen = part.lang in acoustic.QWEN
    if mode in ("donor", "clip"):
        samples = part.donor if mode == "donor" else rec.wave[slice(*part.sample_range)]
        req = native_align._request(samples, part.units, 0, right-left, right-left, qwen)
    else:
        req = native_align._request(rec.wave, part.units, left, right, rec.ev["duration_ms"], qwen)
    if not np.any(req[0]):
        raise ValueError("empty or silent window")
    return req


def _infer(models, tasks):
    """Only schedule independent windows here. The model's dynamic batching sorts by length."""
    queues = {True: [], False: []}
    for rec, part, (mode, a, b) in tasks:
        attempt = dict(mode=mode, window_ms=[a, b])
        part.attempts.append(attempt)
        qwen = part.lang in acoustic.QWEN
        if not qwen and (not ctc.supports(part.lang) or getattr(models, "ctc", None) is None):
            attempt.update(reason="unsupported_language", detail=part.lang)
            continue
        try:
            request = _request(rec, part, mode, a, b)
        except (ValueError, IndexError, OverflowError) as exc:
            attempt.update(reason="bad_window", detail=str(exc))
            continue
        queues[qwen].append((part, attempt, request))

    for qwen, queue in queues.items():
        if not queue:
            continue
        fn = models.align_joint if qwen else models.align
        outputs = fn([q[2] for q in queue])
        if len(outputs) != len(queue):
            raise RuntimeError("对齐返回数与语种窗口数不符")
        for (part, attempt, _), prediction in zip(queue, outputs):
            a, b = attempt["window_ms"]
            temp = dict(native_check=_clock("local"), words=[None]*len(part.units))
            try:
                native_align._assign(temp, part.units, 0, a, b, prediction, qwen)
                times = [(w[0]["start_ms"], w[0]["end_ms"]) for w in temp["words"]]
                if any(type(x) is not int or type(y) is not int or (j and x < times[j-1][1])
                       for j, (x, y) in enumerate(times)):
                    raise ValueError("non-monotone phrase times")
                attempt["aligned_ms"] = [times[0][0], times[-1][1]]
                mode = attempt["mode"]
                origins = ["qwen_new" if qwen else "ctc_new"]*len(times)
                candidate = Choice(part.units, times, origins, mode, (a, b), temp["native_check"])
                # On equal coverage prefer the two restricted re-queries to a
                # hybrid that still uses one of the conflicting padded edges.
                if mode == "bounded":
                    part.options.insert(0, candidate)
                else:
                    part.options.append(candidate)
            except (ValueError, IndexError, OverflowError) as exc:
                attempt.update(reason="oom" if isinstance(exc, ExhaustedOOM) else "alignment_failed",
                               detail=str(exc)[:300])


def _compatible(left, right, simultaneous):
    a, b = left.times[-1]
    start = right.times[0][0]
    return start >= b or (simultaneous and start >= a and
                          left.units[-1]["speaker"] != right.units[0]["speaker"])


def _best(parts):
    """Maximise newly measured text subject to legal seams. Prefer the finer original on ties."""
    states = [(0, [])]
    for part in parts:
        candidates = []
        for option in part.options:
            prev = max(((score, path) for score, path in states
                        if not path or _compatible(path[-1], option, part.overlap)),
                       key=lambda x: x[0], default=None)
            if prev is not None:
                gain = part.chars[1] - part.chars[0] if option.fresh else 0
                candidates.append((prev[0]+gain, prev[1]+[option]))
        if not candidates:
            return None
        states = candidates
    return max(states, key=lambda x: x[0])[1]


def _old_options(rec, job):
    mapping = source.original_map(rec.row, job["units"])
    for part in rec.parts:
        for parents in (False, True):
            saved = source.old_region(rec.row, mapping, *part.chars, rec.ev["recording_ms"], parents=parents)
            if not saved:
                continue
            units = [unit for unit, _ in saved]
            times = [tuple(u["search_ms"]) for u in units]
            if any(a[1] > b[0] for a, b in zip(times, times[1:])):
                continue
            origins = [kind for _, kind in saved]
            part.options.append(Choice(units, times, origins, "original", (times[0][0], times[-1][1])))
            if "original_span" not in origins:
                break


def _diagnostics(rec):
    rec.ev["switch_check"]["regions"] = [
        dict(first_unit=p.first+1, unit_count=len(p.units), language=p.lang,
             hint_ms=p.hint, notes=p.notes, attempts=p.attempts) for p in rec.parts]


def _emit(rec, choices):
    ev = rec.ev
    route = "whole" if choices[0].mode in ("whole", "joint") else "local"
    clock = _clock(route)
    words, runs, units, overlap_starts = [], [], [], []
    old = new = 0
    for choice in choices:
        first = len(words)
        if choice.fresh:
            new += len(choice.units)
            info = choice.clock
            clock["zero_words"] += info["zero_words"]
            clock["max_move_ms"] = max(clock["max_move_ms"], info["max_move_ms"])
            clock["turn_edits"].extend([idx+first, a, b] for idx, a, b in info["turn_edits"])
        else:
            old += len(choice.units)
        if words and choice.times[0][0] < words[-1][0]["end_ms"]:
            overlap_starts.append(first+1)
        for u, (a, b), origin in zip(choice.units, choice.times, choice.origins):
            if units and units[-1]["block"] != u["block"] and a-words[-1][0]["end_ms"] > 1000:
                clock.setdefault("long_switch_gaps", []).append([len(words)+1, a-words[-1][0]["end_ms"]])
            if not units or u["block"] != units[-1]["block"] or runs[-1]["origin"] != origin or len(units) == first:
                backend = {"qwen_new": "qwen", "ctc_new": "ctc"}.get(origin, origin)
                runs.append(dict(first_unit=len(units)+1, unit_count=0, speaker=u["speaker"], lang=u["language"],
                                 backend=backend, origin=origin, mode=choice.mode, window_ms=list(choice.bounds)))
            runs[-1]["unit_count"] += 1
            units.append(u)
            words.append([dict(text=u["text"], start_ms=a, end_ms=b)])
    if old:
        ev["resolved_units"] = [{k: v for k, v in u.items() if k not in ("lang", "start_ms", "end_ms")} for u in units]
    clock.update(valid=True, changed_turns=len(clock["turn_edits"]))
    ev.update(native_check=clock, runs=runs, words=words)
    ev["switch_check"].update(outcome="partial" if old and new else "new" if new else "recovered_cuts",
                              overlap_starts=overlap_starts, new_phrases=new, old_phrases=old)


def _retry(rec):
    """Re-query only failed/conflicting windows when a distinct, safe bound is available."""
    parts = rec.parts
    needed = {i for i, part in enumerate(parts) if not part.options}
    for i in range(1, len(parts)):
        a, b = parts[i-1:i+1]
        if a.options and b.options and not _compatible(a.options[0], b.options[0], b.overlap):
            needed.update((i-1, i))
            b.notes.append("predicted_conflict")
    for i in sorted(needed):
        part = parts[i]
        if not part.attempts:
            continue
        first = part.attempts[0]
        if first["mode"] == "donor" and not part.options:
            yield rec, part, ("clip", *part.clip)
        elif first["mode"] == "hint" and first.get("reason") != "unsupported_language":
            retry = windows.window(parts, i, rec.ev["duration_ms"], retry=True)
            if list(retry[1:]) != first["window_ms"]:
                yield rec, part, retry


def _schedule(ready, models):
    parallel, deferred = [], []
    for rec in ready.values():
        for i, part in enumerate(rec.parts):
            if i and not part.anchor:
                deferred.append((rec, i))
            else:
                window = windows.window(rec.parts, i, rec.ev["duration_ms"])
                if window:
                    parallel.append((rec, part, window))
    _infer(models, parallel)
    # Only missing anchors depend on previous predictions. Other rows still run in batches.
    for _, group in groupby(sorted(deferred, key=lambda t: t[1]), key=lambda t: t[1]):
        tasks = []
        for rec, i in group:
            window = windows.window(rec.parts, i, rec.ev["duration_ms"])
            if window:
                tasks.append((rec, rec.parts[i], window))
            else:
                rec.parts[i].notes.append("missing_anchor")
        _infer(models, tasks)
    _infer(models, (item for rec in ready.values() for item in _retry(rec)))


def align_rows(rows, models, prepared):
    out, ready = prepared
    _schedule(ready, models)
    rescue = {}
    for i, rec in ready.items():
        job, ev = rows[i], rec.ev
        _diagnostics(rec)
        choices = _best(rec.parts)
        if not choices:
            try:
                _old_options(rec, job)
            except BAD_SOURCE as exc:
                ev["switch_check"]["old_error"] = str(exc)
            choices = _best(rec.parts)
        if choices and any(c.fresh for c in choices):
            _emit(rec, choices)
            continue
        # Last acoustic attempt only if no local solution retains new evidence.
        # Never collapse overlapping speakers into one serial forced alignment.
        if (len(rec.parts) > 1 and ev["duration_ms"] <= native_align.MAX_MS
                and all(p.lang in acoustic.QWEN and not p.overlap for p in rec.parts)
                and not ev["switch_check"].get("overlap") and not job.get("suspected_overlap")):
            all_units = [u for p in rec.parts for u in p.units]
            rescue[i] = windows.Region(0, all_units, (0, rec.parts[-1].chars[1]), None)
    _infer(models, ((ready[i], joint, ("joint", 0, ready[i].ev["duration_ms"]))
                    for i, joint in rescue.items()))
    for i, rec in ready.items():
        ev = rec.ev
        if i in rescue:
            joint = rescue[i]
            ev["switch_check"]["joint_attempt"] = joint.attempts[0]
            if joint.options:
                _emit(rec, joint.options)
        if "words" not in ev:
            reasons = [a["reason"] for p in rec.parts for a in p.attempts if "reason" in a]
            reason = reasons[0] if reasons else "switch_conflict"
            _retain(rec.row, ev, reason, "没有覆盖全部原文的可靠新时间组合")
            # Some invalid parents still have complete valid children or vice versa.
            if ev["issues"] and (choices := _best(rec.parts)):
                ev.update(issues=[])
                ev.pop("detail", None)
                _emit(rec, choices)
        if "resolved_units" in ev:
            # Check both local fallback and repaired old layouts before accepting a checkpoint.
            try:
                precut.rebuild(rec.row, rows[i], ev)
            except BAD_SOURCE as exc:
                for key in ("resolved_units", "words", "runs", "native_check"):
                    ev.pop(key, None)
                _retain(rec.row, ev, "invalid_output", str(exc))
    return out
