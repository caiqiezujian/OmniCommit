#!/usr/bin/env python3
"""同一条时间戳录音同时对照原版和实验版 1 秒标签。仅实验版进入 train。"""
import argparse
from collections import Counter, defaultdict
from itertools import groupby, islice
import json
import math
from pathlib import Path
import sys

from recast_1s import POLICY, defer_switches, ordered_results, recast_record
from build_sft import checked_changes, json_line
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.semantic_preparation import CLAUSE_END, TRAILING, closes_clause
from fourth_asr.timestamped_source import Unit, synthesis_boundaries


def audio_replies(row):
    return row["messages"][2:2 + 2 * len(row["audios"]):2]


def changes(units):
    """Attribute each rendered marker independently of its eventual release."""
    previous = None
    for unit in units:
        for part in unit.children or (unit,):
            for index, (language, speaker, text) in enumerate(part.spans):
                if not text.strip():
                    continue
                current = language, speaker
                if previous is not None and current != previous:
                    # An internal tag on its own has no acoustic timestamp.
                    yield previous[0], language, part.start_ms if index == 0 else None
                previous = current


def delay_languages(units, replies, window_ms, stats, notes):
    markers = iter(changes(units))
    deferred, pending = [], ""
    for turn, msg in enumerate(replies, 1):
        body = POLICY.parse_reply(msg["content"])
        count = body.count(SPK_CHANGE)
        hold = ""
        for i in range(count):
            switch = next(markers, None)
            if switch is None:
                raise ValueError("切换标记缺少对应的原始标注")
            before, after, onset = switch
            if before == after:
                stats["speaker_only"] += 1
                notes[turn].append("同语种换人，直接发")
                continue
            stats["language_switches"] += 1
            if onset is None:
                reason = "起点未知"
                stats["unknown_language_onsets"] += 1
            elif i != count - 1:
                reason = "后面还有切换"
            elif turn == len(replies):
                reason = "末轮发完"
            elif onset < (turn - 1) * 1000:
                reason = "已自然跨轮"
            elif not window_ms or turn * 1000 - onset > window_ms:
                reason = "已达到观察时长"
            else:
                reason = "推迟到下一轮"
                body, tag, suffix = body.rpartition(SPK_CHANGE)
                hold = tag + suffix
                deferred.append(turn)
                notes[turn + 1].append("发出上一轮暂存")
            notes[turn].append(f"{before}→{after}，{reason}")
        # A pending prefix always leaves now, even on another switch or WAIT.
        outgoing = pending + body
        msg["content"] = POLICY.format_text(outgoing) if outgoing else WAIT
        pending = hold
    if pending or next(markers, None) is not None:
        raise ValueError("存在未提交的换语种正文或切换标记")
    return deferred


def safe_pieces(unit):
    """Only split at verified, disjoint clause ends or attribution boundaries."""
    parts = unit.children
    if (len(parts) < 2 or any(not p.text.strip() for p in parts)
            or any(a.end_ms > b.start_ms for a, b in zip(parts, parts[1:]))):
        return [unit]
    groups, start = [], 0
    for i, (left, right) in enumerate(zip(parts, parts[1:]), 1):
        if math.ceil(left.end_ms / 1000) >= math.ceil(unit.end_ms / 1000):
            break
        changed = left.spans[-1][:2] != right.spans[0][:2]
        tail = left.text.rstrip().rstrip(TRAILING).rstrip()
        if not changed and (not tail or tail[-1] not in CLAUSE_END):
            continue
        # Include earlier children, e.g. a number and its separate decimal dot.
        clause = "".join(p.text for p in parts[start:i])
        if not any(c.isalnum() for c in clause) or not any(c.isalnum() for c in right.text):
            continue
        if changed or closes_clause(clause, right.text):
            groups.append(parts[start:i])
            start = i
    if not groups:
        return [unit]
    groups.append(parts[start:])
    # Keep the authoritative end of the parent on the final piece.
    return [Unit(group[0].start_ms, unit.end_ms if group is groups[-1] else group[-1].end_ms,
                 tuple(span for p in group for span in p.spans), group) for group in groups]


def one_source_clip(record, interval):
    if "synthesis" not in record:
        return True
    clip_stats = Counter()
    synthesis_boundaries(record, [interval], clip_stats)
    return not (clip_stats["synthesis_rows_without_usable_clip_times"]
                or clip_stats["units_without_unique_synthesis_clip"])


def split_candidates(record, units, stats, notes, early):
    result, realign = [], []
    covered = 0
    for index, unit in enumerate(units):
        parts = [unit]
        if (len(unit.children) > 1 and covered <= unit.start_ms
                and (index + 1 == len(units) or unit.end_ms <= units[index+1].start_ms)
                and one_source_clip(record, unit)):
            parts = safe_pieces(unit)
        covered = max(covered, unit.end_ms)
        if len(parts) > 1:
            stats["safe_boundaries"] += len(parts) - 1
            if early:
                for piece in parts[:-1]:
                    notes[math.ceil(piece.end_ms / 1000)].append("按已结束的子段提前出字")
        elif unit.end_ms - unit.start_ms >= 3000:
            stats["long_without_cut"] += 1
            realign.append(dict(start_ms=unit.start_ms, end_ms=unit.end_ms, text=unit.text,
                                timed_children=len(unit.children)))
        result.extend(parts if early else [unit])
    return result, realign


def history_probe(record, units, labels, deferred):
    """One paired history per recording. Never insert a second target into SFT."""
    by_turn = defaultdict(list)
    last = 0
    for unit in units:
        last = max(last, math.ceil(unit.end_ms / 1000))
        by_turn[last].append(unit)
    blocked = set(deferred) | {t + 1 for t in deferred}
    candidates = []
    for t in range(1, len(labels) - 1):
        if t in blocked or t + 1 in blocked:
            continue
        first, second = by_turn[t], by_turn[t+1]
        if len(first) < 2 or not second:
            continue
        parts = first + second
        if (len({s[:2] for p in parts for s in p.spans}) != 1
                or any(a.end_ms > b.start_ms for a, b in zip(parts, parts[1:]))):
            continue
        prefix, moving = "".join(p.text for p in first[:-1]), first[-1].text
        suffix = "".join(p.text for p in second)
        if (not closes_clause(prefix, moving) or not any(c.isalnum() for c in moving)
                or not any(c.isalnum() for c in prefix)
                or labels[t-1:t+1] != [DIRECT + prefix + moving, DIRECT + suffix]):
            continue
        if not one_source_clip(record, Unit((t-1)*1000, (t+1)*1000, ())):
            continue
        # Prefer a change immediately after the controlled history.
        priority = any(SPK_CHANGE in r for r in labels[t+1:t+4])
        candidates.append((priority, len(moving.strip()), t, prefix, moving + suffix))
    if not candidates:
        return None
    _, _, t, short, long = max(candidates)
    a = {str(t): labels[t-1], str(t+1): labels[t]}
    b = {str(t): DIRECT + short, str(t+1): DIRECT + long}
    # Lab applies fixed to both arms, then edits only to the second arm.
    # Score the first unseen turn. Subsequent turns run freely rather than
    # condition the score on injected WAITs for the earlier target turns.
    request = dict(first=t+2, last=t+2, tail=min(2, len(labels)-t-2), score_action=True,
                   arms=["original", "edited"], fixed=a, edits=b)
    return dict(lab_request=request, reference=labels[t+1:t+4])


def metrics(labels, prefix):
    waits = labels.count(WAIT)
    lengths = [len(raw.removeprefix(DIRECT).replace(SPK_CHANGE, "").strip())
               if raw != WAIT else 0 for raw in labels]
    streaks = [sum(1 for _ in run) for is_wait, run in groupby(labels, lambda v: v == WAIT)
               if is_wait]
    counts = Counter({prefix + "_wait": waits, prefix + "_direct": len(labels) - waits,
                      prefix + "_wait_streaks_ge3": sum(n >= 3 for n in streaks),
                      prefix + "_direct_chars_ge20": sum(n >= 20 for n in lengths)})
    for length, following in zip(lengths, labels[1:]):
        if length:
            bucket = prefix + ("_after_long" if length >= 20 else "_after_short")
            counts[bucket] += 1
            counts[bucket + "_wait"] += int(following == WAIT)
    return counts


def explain_waits(units, labels, deferred, stats, notes):
    # An interval overlap is annotation evidence only. Never infer silence.
    covered = set()
    for unit in units:
        for part in unit.children or (unit,):
            covered.update(range(int(part.start_ms // 1000) + 1, math.ceil(part.end_ms / 1000) + 1))
    held = set(deferred)
    for turn, raw in enumerate(labels, 1):
        if raw != WAIT:
            continue
        if turn in held:
            stats["wait_deliberate"] += 1
        elif turn in covered:
            stats["wait_with_annotation"] += 1
            notes[turn].append("有标注覆盖，尚无完整可发前缀")
        else:
            stats["wait_without_annotation"] += 1
            notes[turn].append("无标注覆盖")


def experiment(record, root, args):
    stats, notes, audit = Counter(), defaultdict(list), {}

    def schedule(units, render):
        row = render(units)
        reference = [m.copy() for m in audio_replies(row)]
        old_deferred = defer_switches(units, reference)
        baseline = [m["content"] for m in reference]
        pieces, realign = split_candidates(record, units, stats, notes, args.early_clauses)
        if len(pieces) != len(units):
            revised = render(pieces)
            if revised["audios"] != row["audios"]:
                raise ValueError("实验改变了音频边界")
            row = revised
        replies = audio_replies(row)
        deferred = delay_languages(pieces, replies, args.language_window_ms, stats, notes)
        labels = [m["content"] for m in replies]
        checked_changes("".join(POLICY.parse_reply(v) for v in baseline), replies, POLICY)
        explain_waits(units, labels, deferred, stats, notes)
        stats.update(metrics(baseline, "old"))
        stats.update(metrics(labels, "new"))
        stats.update(turns=len(labels), old_deferred=len(old_deferred), new_deferred=len(deferred),
                     changed_rows=int(labels != baseline),
                     changed_turns=sum(a != b for a, b in zip(labels, baseline)))
        pair = history_probe(record, pieces, labels, deferred)
        stats["history_probe_rows"] += int(pair is not None)
        audit.update(old=baseline, new=labels, notes=dict(notes), realign=realign, probe=pair)
        return row, deferred

    row, _, _ = recast_record(record, root, args, schedule=schedule)
    audit["source_audio"] = row["recast"]["source_audio"]
    return row, stats, audit


def process(raw, root, args):
    try:
        record = json.loads(raw)
        if not isinstance(record, dict):
            raise ValueError("expected a JSON object")
        row, stats, audit = experiment(record, root, args)
        return json_line(row).encode("utf-8"), stats, audit, None
    except (ValueError, KeyError, TypeError, OSError, OverflowError, RecursionError) as exc:
        return None, None, None, str(exc)


def write_example(file, line, audit):
    def show(reply):
        text = "WAIT" if reply == WAIT else reply.removeprefix(DIRECT).replace(SPK_CHANGE, "【切换】")
        return text.replace("|", r"\|").replace("\n", " ")

    file.write(f"\n## 输入第 {line} 行\n\n`{audit['source_audio']}`\n\n")
    file.write("| 音频轮 | 原版 | 实验版 | 实验版处理 |\n|---:|---|---|---|\n")
    for i, (old, new) in enumerate(zip(audit["old"], audit["new"]), 1):
        note = "，".join(audit["notes"].get(i, []))
        file.write(f"| {i} | {show(old)} | {show(new)} | {note} |\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="原始时间戳 JSONL")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--audio-root", type=Path)
    p.add_argument("--number-format", choices=("normalized", "verbatim"), default="normalized")
    p.add_argument("--tail-policy", choices=("keep", "short-open", "annotated-prefix"), default="keep")
    p.add_argument("--continuation-gap-ms", type=int)
    p.add_argument("--language-window-ms", type=int, default=1000,
                   help="新语种起点距本轮末尾不超过此值时延后一轮，0 关闭，1000 覆盖整轮")
    p.add_argument("--early-clauses", action="store_true", help="用已核验的子时间戳提前释放完整分句")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, help="仅处理输入前 N 行，默认全部")
    p.add_argument("--examples", type=int, default=10, help="每类对比样本、回放对、待对齐段各最多保存多少条")
    args = p.parse_args(argv)
    if not args.input.is_file():
        p.error(f"找不到输入文件 {args.input}")
    if not 0 <= args.language_window_ms <= 1000:
        p.error("--language-window-ms 必须在 0 到 1000 之间")
    if (args.workers < 1 or (sys.platform == "win32" and args.workers > 61)
            or args.examples < 0 or (args.limit is not None and args.limit <= 0)
            or (args.continuation_gap_ms is not None and args.continuation_gap_ms < 0)):
        p.error("请检查进程数、样本数、输入行数及停顿参数")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    train = out / "train.1000ms.jsonl"
    tokens = [out / "token.txt", out / "train.1000ms.jsonl.tokens.txt"]
    for target in (train, *tokens, *(out / name for name in (
            "rejected.jsonl", "summary.json", "compare.md", "realign.jsonl", "history_probes.jsonl"))):
        if target.exists():
            p.error(f"输出已存在，请选择新目录 {target}")

    stats = Counter(dict.fromkeys((
        "language_switches", "speaker_only", "unknown_language_onsets", "safe_boundaries",
        "long_without_cut", "wait_deliberate", "wait_with_annotation", "wait_without_annotation",
        "old_after_long", "old_after_long_wait", "old_after_short", "old_after_short_wait",
        "new_after_long", "new_after_long_wait", "new_after_short", "new_after_short_wait",
    ), 0))
    examples = Counter()
    kept = bad = 0
    root = args.audio_root or args.input.parent
    print(f"[重铸] {args.workers} 进程，语种等待窗口 {args.language_window_ms} ms，"
          f"提前发分句 {args.early_clauses}", flush=True)
    with args.input.open("rb") as src, train.open("xb") as dst, \
            (out / "rejected.jsonl").open("x", encoding="utf-8") as errors, \
            (out / "compare.md").open("x", encoding="utf-8") as report, \
            (out / "realign.jsonl").open("x", encoding="utf-8") as queue, \
            (out / "history_probes.jsonl").open("x", encoding="utf-8") as pairs:
        report.write("# 同一段录音的两种训练标签\n\n正文代表 DIRECT。每轮 1 秒，尾轮可能不足 1 秒。"
                     "表内均为训练目标，未运行模型。\n")
        results = ordered_results(islice(src, args.limit), root, args, processor=process)
        for line, (payload, counts, audit, error) in enumerate(results, 1):
            if error is not None:
                errors.write(json_line(dict(line=line, error=error)))
                bad += 1
            else:
                kept += 1
                stats.update(counts)
                dst.write(payload)
                kind = ("language" if counts["language_switches"] else
                        "speaker" if counts["speaker_only"] else "single")
                key = kind + ("_changed" if counts["changed_rows"] else "_unchanged")
                if examples[key] < args.examples:
                    write_example(report, line, audit)
                    examples[key] += 1
                ident = dict(input_line=line, train_line=kept, source_audio=audit["source_audio"])
                if audit["probe"] and examples["probe"] < args.examples:
                    pairs.write(json_line({**ident, **audit["probe"]}))
                    examples["probe"] += 1
                for span in audit["realign"]:
                    if examples["realign"] >= args.examples:
                        break
                    queue.write(json_line({**ident, **span}))
                    examples["realign"] += 1
            if line == 1 or line % 1000 == 0:
                print(f"[进度] 输入 {line:,}，通过 {kept:,}，拒绝 {bad:,}，"
                      f"标签变化 {stats['changed_rows']:,}", flush=True)
    for path in tokens:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write("".join(token + "\n" for token in POLICY.tokens))
    summary = dict(input=str(args.input.resolve()), kept=kept, rejected=bad, limit=args.limit,
                   language_window_ms=args.language_window_ms, early_clauses=args.early_clauses,
                   tail_policy=args.tail_policy, continuation_gap_ms=args.continuation_gap_ms,
                   number_format=args.number_format, stats=stats, examples=examples)
    with (out / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"[完成] 通过 {kept:,}，拒绝 {bad:,}，变化 {stats['changed_rows']:,} 条录音，"
          f"额外推迟 {stats['old_deferred']:,} → {stats['new_deferred']:,} 轮，"
          f"连续 WAIT ≥3 轮 {stats['old_wait_streaks_ge3']:,} → {stats['new_wait_streaks_ge3']:,} 段，"
          f"单轮 ≥20 字符 {stats['old_direct_chars_ge20']:,} → {stats['new_direct_chars_ge20']:,} 轮")
    print(f"[实验版 WAIT] 主动等待 {stats['wait_deliberate']:,}，"
          f"有标注覆盖 {stats['wait_with_annotation']:,}，无标注覆盖 {stats['wait_without_annotation']:,}")
    for label, key in (("原版", "old"), ("实验版", "new")):
        print(f"[{label}标签] 长回复后下一轮 WAIT {stats[key+'_after_long_wait']:,}/{stats[key+'_after_long']:,}，"
              f"短回复后下一轮 WAIT {stats[key+'_after_short_wait']:,}/{stats[key+'_after_short']:,}")
    print(out / "compare.md")
    return 0 if kept else 1


if __name__ == "__main__":
    raise SystemExit(main())
