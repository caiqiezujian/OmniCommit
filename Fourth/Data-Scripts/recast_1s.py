#!/usr/bin/env python3
"""Build 1 s SFT from timed spans with one-turn language and short-speech holds."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
import hashlib
from itertools import islice
import json
from pathlib import Path
import sys
from time import monotonic

from build_sft import checked_changes, json_line, normalize_source_record
from recast_short_wait import MAX_GAP_MS, MAX_SPEECH_MS, short_wait_turns
from fourth_asr.annotation_tail import project_open_tail
from fourth_asr.continuation_punctuation import revise_continuation_periods
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT, FourthProtocol
from fourth_asr.recast import build_sft_row, end_frame
from fourth_asr.semantic_preparation import prepare_units
from fourth_asr.timestamped_source import reference_spans, synthesis_boundaries
from fourth_asr.training_prompt import FOCUSED_SPEAKER_DIGITS


class RecastProtocol(FourthProtocol):
    def render_reply(self, spans, state=None):
        if not spans:
            return WAIT, state
        parts = []
        for lang, speaker, text in spans:
            if text.strip():
                current = (lang, speaker)
                if state is not None and current != state:
                    parts.append(SPK_CHANGE)
                state = current
            parts.append(text)
        return self.format_text("".join(parts)), state


POLICY = RecastProtocol("speaker", DIRECT, speaker_changes=True)


def span_units(units, stats):
    """Use every timed child as-is. A blank separator cannot be a DIRECT on its own."""
    result = []
    previous_start = 0
    for parent in units:
        parts = parent.children or (parent,)
        if parts[0].start_ms < previous_start:
            raise ValueError("Release timestamps are out of chronological order across segments")
        previous_start = parts[-1].start_ms
        if not parent.children:
            stats["fallback_segments"] += 1
            result.append(parent)
            continue
        stats["segments_with_spans"] += 1
        stats["timed_spans"] += len(parent.children)
        spaces = ""
        for i, child in enumerate(parent.children):
            lang, speaker, text = child.spans[0]
            if not text.strip():
                spaces += text
                # Keep a separator on the correct side of a speaker marker.
                if result and (i + 1 == len(parent.children)
                               or parent.children[i+1].spans[0][:2] != (lang, speaker)):
                    last = result[-1]
                    a, b, body = last.spans[-1]
                    result[-1] = replace(last, spans=(*last.spans[:-1], (a, b, body + spaces)))
                    spaces = ""
                continue
            if spaces:
                child = replace(child, spans=((lang, speaker, spaces + text),))
                spaces = ""
            result.append(child)
    stats["split_units"] = len(result) - len(units)
    stats["mixed_units_kept"] = sum(len(u.spans) > 1 for u in result)
    stats["overlapping_switches"] = sum(
        old.end_ms > new.start_ms and old.spans[-1][:2] != new.spans[0][:2]
        for old, new in zip(result, result[1:]))
    return result


def switch_onset_turns(units, language_only=False):
    """One entry per marker. Zero means a switch that must not be delayed."""
    previous = None
    for unit in units:
        for part in unit.children or (unit,):
            for index, (lang, speaker, text) in enumerate(part.spans):
                if not text.strip():
                    continue
                current = (lang, speaker)
                if previous is not None and current != previous:
                    # An internal marker in an untimed mixed segment has no known onset.
                    if language_only and (lang == previous[0] or index != 0):
                        yield 0
                    else:
                        yield int(part.start_ms // 1000) + 1
                previous = current


def defer_switches(units, replies, *, language_only=False):
    """Move only a newly started final span, never a previously held prefix."""
    onsets = iter(switch_onset_turns(units, language_only))
    deferred = []
    pending = ""
    for turn, reply in enumerate(replies, 1):
        raw = reply["content"]
        if not pending and SPK_CHANGE not in raw:
            continue
        body = "" if raw == WAIT else raw.removeprefix(DIRECT)
        hold = ""
        if SPK_CHANGE in body:
            # If several speakers have already finished, only the last can wait.
            for _ in range(body.count(SPK_CHANGE)):
                onset = next(onsets, None)
                if onset is None:
                    raise ValueError("Missing onset for speaker change")
            if onset == turn and turn < len(replies):
                body, marker, last = body.rpartition(SPK_CHANGE)
                hold = marker + last
                deferred.append(turn)
        # Even an otherwise silent turn must deliver the previous opening.
        outgoing = pending + body
        reply["content"] = POLICY.format_text(outgoing) if outgoing else WAIT
        pending = hold
    if next(onsets, None) is not None:
        raise ValueError("Missing speaker change for annotated onset")
    return deferred


def defer_short_speech(units, replies, switches, protected):
    """Switch decisions are final. Prepend each held reply to the very next audio turn."""
    turns = short_wait_turns(units, switches, protected)
    for turn in turns:
        current, following = replies[turn-1], replies[turn]
        body = POLICY.parse_reply(current["content"])
        if not body or SPK_CHANGE in body:
            raise ValueError("Short wait conflicts with a speaker boundary or an empty reply")
        following["content"] = POLICY.format_text(body + POLICY.parse_reply(following["content"]))
        current["content"] = WAIT
    return turns


def short_wait_settings(args):
    return dict(enabled=not (getattr(args, "legacy", False) or getattr(args, "no_short_wait", False)),
                max_speech_ms=MAX_SPEECH_MS, max_gap_ms=MAX_GAP_MS, max_delay_turns=1)


def committed_languages(reference, replies):
    """Walk checked markers in final reply order, including delayed speech."""
    states = iter(lang for lang, _, text in reference if text.strip())
    current = next(states, None)
    languages = []
    for msg in replies:
        body = POLICY.parse_reply(msg["content"])
        if not body:
            languages.append(None)
            continue
        parts = body.split(SPK_CHANGE)
        for _ in parts[1:]:
            current = next(states, None)
            if current is None:
                raise ValueError("Committed marker missing a reference language")
        # A leading marker starts a single speaker. An internal marker mixes turns.
        mixed = len(parts) > 2 or (len(parts) == 2 and parts[0].strip())
        languages.append(None if mixed else current)
    if next(states, None) is not None:
        raise ValueError("Unmatched language in the reference transcript")
    return languages


def recast_record(record, root, args, *, schedule=None, sidecar=None, span_first=False,
                  edit_transcript=None):
    record = normalize_source_record(record)
    # Term scheduling also needs the actual span ends before tail and punctuation edits.
    use_spans = (schedule is None or span_first) and not getattr(args, "legacy", False)
    if use_spans and any(t.get("spans") == [] for t in record["timestamps"]):
        # Empty arrays are equivalent to missing spans for this builder only.
        record = dict(record, timestamps=[dict(t, spans=None) if t.get("spans") == [] else t
                                          for t in record["timestamps"]])
    paths = record.get("audios")
    if not isinstance(paths, list) or len(paths) != 1 or not isinstance(paths[0], str) or not paths[0].strip():
        raise ValueError("expected exactly one source WAV in audios")
    # 仅重铸音频需要 soundfile，离线审查可单独复用纯文本处理函数。
    import soundfile as sf
    path = (root / paths[0]).resolve(strict=True)
    try:
        info = sf.info(str(path))
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"cannot read audio metadata for {path}: {exc}") from exc
    frames, rate = info.frames, info.samplerate
    if frames <= 0 or rate <= 0:
        raise ValueError("empty or invalid audio")
    duration = frames * 1000 / rate
    # A triaged row still points at the original WAV. Bound the grid before
    # applying tail punctuation and scheduling, even with --tail-policy keep.
    if "edge_triage" in record:
        decision = record["edge_triage"]
        if (not isinstance(decision, dict) or decision.get("bucket") != "usable"
                or decision.get("action") not in ("keep", "trim_tail")):
            raise ValueError("三分类结果中仅可用录音能进入训练")
        if decision["action"] == "trim_tail":
            lo, hi = decision["keep_audio_ms"]
            stamps = record["timestamps"]
            if (lo != 0 or type(hi) not in (int, float) or not 0 < hi <= duration
                    or not stamps or decision["keep_blocks"] != len(stamps)
                    or hi != max(t["end_ms"] for t in stamps)):
                raise ValueError("去尾的训练区间与标注或原音频不匹配")
            frames = end_frame(hi, frames, rate)
            duration = hi
    units, stats = prepare_units(record, duration, chunk_ms=1000, short_ms=0, release_on="source-segment")
    if use_spans:
        units = span_units(units, stats)
    reference = reference_spans(record)
    # Project reviewed text onto validated timing units before the usual tail,
    # continuation and WAIT rules. The final transcript check still runs.
    if edit_transcript is not None:
        units, reference = edit_transcript(units, reference, stats)
    expected = POLICY.parse_reply(POLICY.render_reply(reference)[0])
    last = max(u.end_ms for u in units)
    short_tail = frames - end_frame(last, frames, rate) < rate
    open_end = args.tail_policy == "annotated-prefix" or (args.tail_policy == "short-open" and short_tail)
    stripped = False
    if open_end:
        if short_tail:
            units, expected, stripped = project_open_tail(units, reference[-1][2], expected)
        frames = end_frame(max(u.end_ms for u in units), frames, rate)
    use_short_wait = schedule is None and use_spans and not getattr(args, "no_short_wait", False)
    barriers = synthesis_boundaries(record, units, stats) if args.continuation_gap_ms is not None or use_short_wait else ()
    if args.continuation_gap_ms is not None:
        revised, edits = revise_continuation_periods(units, args.continuation_gap_ms, protected=barriers)
        stats.update(edits)
        if revised is not units:
            before = [s for u in units for s in u.spans]
            if POLICY.parse_reply(POLICY.render_reply(before)[0]) != expected:
                raise ValueError("source text disagrees before punctuation edits")
            units = revised
            expected = POLICY.parse_reply(POLICY.render_reply([s for u in units for s in u.spans])[0])

    def render(release_units):
        return build_sft_row(release_units, path, frames, rate, 1000, args.number_format,
                             protocol=POLICY, release_completed=True, open_end=open_end)

    # Experiments may reschedule text, but share the audio grid, tail handling,
    # transcript checks, metadata and training protocol with the reference run.
    if schedule is None:
        row = render(units)
        deferred = defer_switches(units, row["messages"][2:2 + 2*len(row["audios"]):2],
                                  language_only=use_spans)
    else:
        row, deferred = schedule(units, render)
    n = len(row["audios"])
    replies = row["messages"][2:2 + 2*n:2]
    short = defer_short_speech(units, replies, deferred, barriers) if use_short_wait else []
    changes = checked_changes(expected, replies, POLICY)
    if sidecar is not None:
        sidecar.update(languages=sorted({lang for lang, _, _ in reference}),
                       turn_languages=committed_languages(reference, replies))
    waits = sum(m["content"] == WAIT for m in replies)
    events = [{"turn": t, "kind": "speaker_change"} for t in changes]
    events.extend({"turn": t, "kind": "switch_deferred"} for t in deferred)
    events.extend({"turn": t, "kind": "short_deferred"} for t in short)
    events.sort(key=lambda event: event["turn"])
    events.append({"turn": n, "kind": "annotation_end" if open_end else "audio_end"})
    meta = row["recast"] = dict(source_audio=str(path), chunk_ms=1000, merged_units=0, events=events)
    if args.tail_policy != "keep" or frames != info.frames:
        meta.update(source_frames=info.frames, supervised_frames=frames, terminal_period_removed=stripped)
    if args.continuation_gap_ms is not None:
        meta.update(internal_periods_removed=edits["internal_periods_removed"],
                    internal_periods_to_comma=edits["internal_periods_to_comma"])
    stats.update(audio_turns=n, wait_audio_turns=waits, direct_audio_turns=n-waits,
                 speaker_change_turns=len(changes), speaker_change_markers=expected.count(SPK_CHANGE),
                 open_ended_rows=int(open_end), terminal_periods_removed=int(stripped),
                 switch_deferred_turns=len(deferred), punctuation_deferred_turns=0,
                 short_deferred_turns=len(short), short_deferred_rows=int(bool(short)))
    covered = 0
    gaps = []
    stamps = record["timestamps"]
    if use_spans:
        stamps = (s for t in stamps for s in (t.get("spans") or (t,)))
    for stamp in sorted(stamps, key=lambda t: t["start_ms"]):
        gaps.append((covered, stamp["start_ms"]))
        covered = max(covered, stamp["end_ms"])
    gaps.append((covered, duration))
    return row, stats, max(gaps, key=lambda g: g[1] - g[0])


def process_line(raw, root, args, *, convert=recast_record):
    try:
        record = json.loads(raw)
        if not isinstance(record, dict):
            raise ValueError("expected a JSON object")
        sidecar = None if getattr(args, "legacy", False) else {}
        row, counts, gap = convert(record, root, args, sidecar=sidecar)
        if getattr(args, "focused_prompt", False):
            row["messages"][0]["content"] = FOCUSED_SPEAKER_DIGITS
        payload = json_line(row).encode("utf-8")
        if sidecar is not None:
            sidecar["train_sha256"] = hashlib.sha256(payload.rstrip(b"\r\n")).hexdigest()
        return payload, counts, gap, sidecar, None
    except (ValueError, KeyError, TypeError, OSError, OverflowError, RecursionError) as exc:
        return None, None, None, None, str(exc)


def process_batch(lines, root, args, processor=process_line):
    return [processor(raw, root, args) for raw in lines]


def ordered_results(source, root, args, processor=process_line):
    if args.workers == 1:
        for raw in source:
            yield processor(raw, root, args)
        return

    # Bound queued inputs and completed outputs even if an early WAV is slow.
    batches = iter(lambda: list(islice(source, 8)), [])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = deque(pool.submit(process_batch, batch, root, args, processor)
                        for batch in islice(batches, 2 * args.workers))
        while pending:
            results = pending.popleft().result()
            batch = next(batches, None)
            if batch is not None:
                pending.append(pool.submit(process_batch, batch, root, args, processor))
            yield from results


def parse_recast_args(parser, argv=None):
    """Keep production defaults identical for full, main-only and single-speaker term builds."""
    parser.add_argument("--no-short-wait", action="store_true",
                        help="主集关闭短片段等待，保留原有换语种等待和标点策略")
    parser.add_argument("--tail-policy", choices=("keep", "short-open", "annotated-prefix"),
                        help="默认 short-open，尾隙小于 1 秒时按标注截尾并移除普通句末句号")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--continuation-gap-ms", type=int, metavar="MS",
                       help="中英文相邻片段符合接续规则时处理内部句号，默认最大间隔 300 ms")
    group.add_argument("--no-continuation-punctuation", action="store_true",
                       help="保留所有内部句号")
    args = parser.parse_args(argv)
    legacy = getattr(args, "legacy", False)
    if args.tail_policy is None:
        args.tail_policy = "keep" if legacy else "short-open"
    if args.continuation_gap_ms is not None:
        if args.continuation_gap_ms < 0:
            parser.error("--continuation-gap-ms must be nonnegative")
    elif not legacy and not args.no_continuation_punctuation:
        args.continuation_gap_ms = 300
    print(f"[标点] 录音末尾 {args.tail_policy}，句中接续最大间隔 "
          + ("关闭" if args.continuation_gap_ms is None else f"{args.continuation_gap_ms} ms"),
          file=sys.stderr, flush=True)
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path)
    parser.add_argument("--workers", type=int, default=32, help="CPU processes for record conversion (default: 32)")
    parser.add_argument("--number-format", choices=("normalized", "verbatim"), default="normalized")
    parser.add_argument("--focused-prompt", action="store_true",
                        help="直接写入新版原语转录指令，同步计算 turns.jsonl 校验值")
    parser.add_argument("--legacy", action="store_true",
                        help="Use parent end times, defer both switch types and preserve punctuation by default")
    parser.add_argument("--protocol", choices=("speaker", "explicit"), default="speaker",
                        help="explicit is a legacy alias for speaker")
    args = parse_recast_args(parser, argv)
    if args.focused_prompt and args.number_format != "normalized":
        parser.error("--focused-prompt requires normalized numbers")
    return write_dataset(args, parser)


def append_records(src, root, args, dst, index, errors, *, processor=process_line, source=None):
    """Stream one input into an open training file and its matching turn index."""
    stats = Counter()
    kept = bad = 0
    longest = None
    started = monotonic()
    label = f"[{source}] " if source else ""
    for line, (payload, counts, gap, sidecar, error) in enumerate(ordered_results(src, root, args, processor), 1):
        if error is not None:
            rejected = {"line": line, "error": error}
            if source:
                rejected["source"] = source
            errors.write(json.dumps(rejected, ensure_ascii=False) + "\n")
            errors.flush()
            bad += 1
        else:
            dst.write(payload)
            if index is not None:
                entry = {"timestamp_line": line, **sidecar}
                if source:
                    entry.update(source=source, source_line=line)
                index.write(json_line(entry).encode("utf-8"))
            kept += 1
            stats.update(counts)
            if gap is not None:
                start, end = gap
                if end > start and (longest is None or end-start > longest["duration_ms"]):
                    longest = dict(line=line, start_ms=start, end_ms=end, duration_ms=end-start)
        if line == 1 or line % 1000 == 0:
            dst.flush()
            if index is not None:
                index.flush()
            speed = line / max(monotonic() - started, 0.001)
            print(f"{label}Rows {line} | kept {kept} | rejected {bad} | {speed:.1f} rows/s"
                  f" | 短片段等待 {stats['short_deferred_turns']:,} | 切换等待 {stats['switch_deferred_turns']:,}",
                  file=sys.stderr, flush=True)
    return kept, bad, stats, longest


def write_dataset(args, parser, *, processor=process_line, report_fields=None):
    """Share the 1 s training/turns writer, rejection log and bounded process pool."""
    if args.workers < 1 or (sys.platform == "win32" and args.workers > 61):
        parser.error("--workers must be positive (maximum 61 on Windows)")
    if not args.input.is_file():
        parser.error(f"missing input: {args.input}")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    train, rejected, summary = (out / s for s in ("train.1000ms.jsonl", "rejected.jsonl", "summary.json"))
    turns = out / "turns.jsonl"
    tokens = [out / "token.txt", out / "train.1000ms.jsonl.tokens.txt"]
    for target in (train, rejected, summary, turns, *tokens):
        if target.exists():
            parser.error(f"output exists: {target}; choose a fresh --output-dir")
    root = args.audio_root or args.input.parent
    started = monotonic()
    print(f"Recasting with {args.workers} worker(s)", file=sys.stderr, flush=True)
    with args.input.open("rb") as src, train.open("xb") as dst, rejected.open("x", encoding="utf-8") as errors, \
            (nullcontext() if args.legacy else turns.open("xb")) as index:
        kept, bad, stats, longest = append_records(src, root, args, dst, index, errors, processor=processor)
    for target in tokens:
        with target.open("x", encoding="utf-8", newline="\n") as f:
            f.write("".join(t + "\n" for t in POLICY.tokens))
    report = dict(input=str(args.input.resolve()), number_format=args.number_format, release_on="source-segment",
                  kept=kept, rejected=bad, chunk_ms=[1000], by_chunk_ms={"1000": stats},
                  longest_unannotated_gap=longest, protocol="speaker", tail_policy=args.tail_policy,
                  speaker_change_rule="language_or_speaker", switch_delay_from_onset_turns=1)
    if not args.legacy:
        report.update(release_on="span-or-segment", switch_delay_rule="language_only",
                      turn_index=turns.name)
    if processor is process_line:
        report["short_wait"] = short_wait_settings(args)
    if args.continuation_gap_ms is not None:
        report["continuation_gap_ms"] = args.continuation_gap_ms
    if args.focused_prompt:
        report["system_prompt"] = "FOCUSED_SPEAKER_DIGITS"
    if report_fields:
        report.update(report_fields)
    with summary.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    elapsed = monotonic() - started
    speed = (kept + bad) / max(elapsed, 0.001)
    print(f"Finished | kept {kept} | rejected {bad} | {elapsed:.1f}s | {speed:.1f} rows/s | {summary}",
          file=sys.stderr)
    return 0 if kept else 1


if __name__ == "__main__":
    raise SystemExit(main())
