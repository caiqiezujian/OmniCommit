#!/usr/bin/env python3
"""在 B/C finish 后筛选 1 秒 SFT 主集。只读已有清单，不调用模型或改写正文。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from itertools import groupby
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import unicodedata

FOURTH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]
import classify_timestamps_abc as abc
from bc_realign import publish, resegment_text, text_screen
from bc_realign.records import normalized_language
from bc_realign.run import dump, load, validate_switch_checks
from fourth_asr.timestamped_source import Unit, parse_record, synthesis_boundaries
from recast_short_wait import MAX_GAP_MS, MAX_SPEECH_MS, short_wait_turns


KEEP, REVIEW, STRUCTURAL = 0, 1, 2
REASONS = {
    "other_schema": "单人术语或精简格式，应走对应的专用重铸流程",
    "overlap": "相邻标注重叠，无法确认先后",
    "mixed_unit": "同一时间区间有多种归属，缺少各自的时间",
    "long_span": "最细标注超过本轮时长上限",
    "held_word": "已有字词结束，短语结束却至少晚两个 1 秒轮次",
    "split_term": "数字、型号或明确术语跨了两个不同的提交轮次",
    "orphan": "孤立虚词单独占一轮，后面紧接同一人同语种",
    "multi_sentence": "同一个时间区间里仍有多句正文",
    "asr_start": "参考与识别在开头不一致",
    "asr_end": "参考与识别在末尾不一致",
    "asr_numbers": "数字或数字格式不一致",
    "asr_body": "参考与识别的正文不一致",
    "asr_spacing": "正文只在空格位置上有分歧",
}
NUMBER = re.compile(r"[+−-]?\d+(?:[.,:٫٬]\d+)*[%‰٪]?")


def comparison_text(text):
    """只用于比对。保留数字内部符号、音标、词间空格及型号中的符号。"""
    text = unicodedata.normalize("NFKC", text).casefold()
    body = []
    for i, c in enumerate(text):
        if c.isalnum() or c.isspace() or unicodedata.category(c).startswith("M"):
            body.append(c)
        elif c in "+-%‰٪−#@/=$€¥£&":
            body.append(c)
        elif (c in ".,:٫٬" and i and text[i-1].isdigit() and text[i+1:i+2].isdigit()):
            body.append(c)
        elif c in "'’" and i and text[i-1].isalpha() and text[i+1:i+2].isalpha():
            body.append("'")
    return " ".join("".join(body).split())


def mismatch(expected, observed):
    left, right = comparison_text(expected), comparison_text(observed)
    if left and left == right:
        return None
    if left and left.replace(" ", "") == right.replace(" ", ""):
        return "asr_spacing"
    if NUMBER.findall(left) != NUMBER.findall(right):
        return "asr_numbers"
    if left and right:
        if left.endswith(right) or right.endswith(left):
            return "asr_start"
        if left.startswith(right) or right.startswith(left):
            return "asr_end"
    return "asr_body"


def matches_runs(parts, actual):
    """Only the separator between independently corroborated runs is optional."""
    text = comparison_text(actual)
    offset = 0
    for part in parts:
        if not part or not text.startswith(part, offset):
            return False
        offset += len(part)
        if text[offset:offset+1] == " ":
            offset += 1
    return offset == len(text)


def excerpt(reference, hypothesis):
    """Include the differing edge even if the transcript is several hundred words long."""
    left, right = comparison_text(reference), comparison_text(hypothesis)
    offset = next((i for i, (x, y) in enumerate(zip(left, right)) if x != y), min(len(left), len(right)))
    start = max(0, offset-48)
    return dict(diff_offset=offset, reference=left[start:offset+80], asr=right[start:offset+80])


def phrases(row, ev=None):
    """Keep raw text for precut word checks. A needs the legacy line-break normalizer."""
    result = []
    if ev is not None:
        timed = parse_record(row, ev["duration_ms"], release_on="timed-span")
        records = ((unit.start_ms, unit.end_ms, unit.spans, None) for unit in timed)
    else:
        records = abc.read_units(row)
    for start, end, spans, _ in records:
        if len(spans) != 1:
            return []
        lang, speaker, body = spans[0]
        result.append(dict(language=lang, speaker=speaker, text=body, start_ms=start, end_ms=end))
    return result


def release_turns(units, row=None):
    """Project non-overlapping units onto the 1 s grid up to the last annotation.

    Apply the language holds before the same short-speech decision as recast_1s.
    This projection is only used to locate splits, never to write new labels.
    """
    turns = [math.ceil(u["end_ms"] / 1000) for u in units]
    switches = []
    start = 0
    for i, turn in enumerate(turns):
        if i+1 == len(turns) or turns[i+1] == turn:
            continue
        j = i
        while j > start and text_screen.boundary(units[j-1]) == text_screen.boundary(units[j]):
            j -= 1
        if (j and units[j]["language"] != units[j-1]["language"]
                and int(units[j]["start_ms"] // 1000)+1 == turn):
            turns[j:i+1] = [turn+1] * (i+1-j)
            switches.append(turn)
        start = i+1
    timed = [Unit(u["start_ms"], u["end_ms"], ((u["language"], u["speaker"], u["text"]),))
             for u in units]
    protected = synthesis_boundaries(row or {}, timed, Counter())
    short = set(short_wait_turns(timed, switches, protected))
    if short:
        turns = [t+1 if t in short else t for t in turns]
    return turns


def timing_issues(units, terms, max_span_ms, words=None, *, row=None):
    """Review already observed boundaries only. Gaps before speech never count."""
    reasons = {}
    for i, u in enumerate(units):
        a, b = u["start_ms"], u["end_ms"]
        if i and a < units[i-1]["end_ms"]:
            reasons.setdefault("overlap", i+1)
        if b - a > max_span_ms:
            reasons.setdefault("long_span", i+1)
        if abc.multiple_sentences(u["text"]):
            reasons.setdefault("multi_sentence", i+1)
        if words is not None:
            first = words[i][0]["end_ms"]
            if math.ceil(b / 1000) - math.ceil(first / 1000) >= 2:
                reasons.setdefault("held_word", i+1)
    if "overlap" in reasons:
        return reasons
    due = release_turns(units, row)
    offset = 0
    for (lang, _), group in groupby(units, key=text_screen.boundary):
        run = list(group)
        turns = due[offset:offset+len(run)]
        links = text_screen.LINKS.get(normalized_language(lang) or lang, ())
        body = "".join(u["text"] for u in run)
        blocked = resegment_text._protected(body, terms)
        for match in text_screen.MODEL.finditer(body):
            blocked.update(range(match.start()+1, match.end()))
        cursor = 0
        for j, (unit, following) in enumerate(zip(run, run[1:])):
            cursor += len(unit["text"])
            if turns[j] != turns[j+1] and cursor in blocked:
                reasons.setdefault("split_term", offset+j+1)
            if (unit["text"].strip().casefold() in links
                    and (j == 0 or turns[j] != turns[j-1]) and turns[j] != turns[j+1]
                    and 0 <= following["start_ms"] - unit["end_ms"] <= 300):
                reasons.setdefault("orphan", offset+j+1)
        offset += len(run)
    return reasons


def check_evidence(units, ev):
    """Stale/misordered word reports are fatal. ASR disagreements are review data."""
    words, runs = ev["words"], ev["runs"]
    if not units or len(words) != len(units) or not runs:
        raise ValueError("短语与字词证据数量不符")
    previous = 0
    for i, (u, group) in enumerate(zip(units, words), 1):
        if (not group or "".join(w["text"] for w in group) != u["text"]
                or group[0]["start_ms"] != u["start_ms"] or group[-1]["end_ms"] != u["end_ms"]):
            raise ValueError(f"第 {i} 片的字词、原文或时间不配套")
        for w in group:
            a, b = w["start_ms"], w["end_ms"]
            if type(a) is not int or type(b) is not int or not previous <= a < b <= ev["duration_ms"]:
                raise ValueError(f"第 {i} 片字词时间异常")
            previous = b

    issues = {}

    def compare(selected, check, origin, boundaries=()):
        expected = "".join(u["text"] for u in selected)
        actual = check["text"]
        reason = mismatch(expected, actual)
        if reason == "asr_spacing" and boundaries and matches_runs(boundaries, actual):
            return
        if reason:
            issues.setdefault(reason, dict(scope=origin, **excerpt(expected, actual)))

    # A global match can hide an error at a speaker change. Check each existing
    # local recognition too, without asking the aligner to transcribe anything.
    cursor, local_texts = 0, []
    for i, run in enumerate(runs, 1):
        count = run["unit_count"]
        subset = units[cursor:cursor+count]
        if (run["first_unit"] != cursor+1 or count < 1 or len(subset) != count
                or run["aligned_ms"] != [subset[0]["start_ms"], subset[-1]["end_ms"]]
                or any((normalized_language(u["language"]) or u["language"], u["speaker"])
                       != (run["lang"], run["speaker"]) for u in subset)):
            raise ValueError(f"第 {i} 个说话区间的归属或时间不符")
        if len(runs) > 1:
            compare(subset, run["local_asr"], f"run_{i}")
            local_texts.append(comparison_text("".join(u["text"] for u in subset)))
        cursor += count
    if cursor != len(units):
        raise ValueError("说话区间没有覆盖全部短语")
    if len({r["lang"] for r in runs}) == 1:
        compare(units, ev["asr"], "global", local_texts)
    else:
        # A whole-recording transcript may translate or omit a switch.
        # Only locally verified source speech can qualify the row.
        validate_switch_checks(ev)
    return issues


def assess(grade, pos, raw, audit, ok, max_span_ms):
    ev = json.loads(audit) if audit is not None else None
    if grade != "A":
        if ((ev["grade"], ev["grade_line"]) != (grade, pos)
                or not isinstance(ev["issues"], list) or bool(ev["issues"]) == bool(ok)):
            raise ValueError("字词清单与原重标状态或行号不匹配")
    if not ok:
        return None
    row = json.loads(raw)
    path = publish.audio.audio(row)
    if not path or not path.strip():
        raise ValueError("缺少唯一的音频路径")
    if not all(k in row for k in ("audios", "messages", "output")):
        return [], dict(grade=grade, grade_line=pos, audio=path, reasons={"other_schema": True})
    units = phrases(row, ev)
    if ev is not None:
        if ev["audio"] != row.get("audios", row.get("audio")) or (
                ev.get("original_line") != row.get("_bc_audio", {}).get("original_line")):
            raise ValueError("字词清单与重标录音不匹配")
        reasons = check_evidence(units, ev)
    else:
        reasons = {} if units else {"mixed_unit": True}
    reasons.update(timing_issues(units, text_screen.terms_for(row), max_span_ms,
                                 ev["words"] if ev is not None else None, row=row))
    langs = sorted({normalized_language(u["language"]) or u["language"] for u in units})
    if reasons:
        path = row.get("_bc_audio", {}).get("background_audio") or path
        details = dict(grade=grade, grade_line=pos, audio=path, languages=langs, reasons=reasons)
        index = next((i for i in reasons.values() if type(i) is int), None)
        if index:
            details["phrase"] = units[index-1]
            if ev is not None:
                details["first_word_end_ms"] = ev["words"][index-1][0]["end_ms"]
    else:
        details = None
    return langs, details


def batch(items, max_span_ms):
    results = []
    for grade, pos, raw, audit, ok in items:
        try:
            result = assess(grade, pos, raw, audit, ok, max_span_ms)
        except (ValueError, TypeError, IndexError, KeyError, AttributeError, OverflowError) as exc:
            raise ValueError(f"{grade} 第 {pos} 行，{exc}") from exc
        results.append((grade, pos, result))
    return results


def jobs(abc_dir, realigned, counts, flags, max_span_ms):
    items, size = [], 0
    expected = load(realigned / "summary.json").get("word_timestamps_sha256")
    digest = hashlib.sha256()
    with (realigned / "word_timestamps.jsonl").open("rb") as evidence:
        for grade in "ABC":
            root = abc_dir if grade == "A" else realigned
            with (root / f"{grade}.jsonl").open("rb") as src:
                for pos in range(1, counts[grade]+1):
                    raw = src.readline()
                    audit = None if grade == "A" else evidence.readline()
                    if not raw or audit == b"":
                        raise ValueError(f"{grade} 第 {pos} 行缺少标注或字词记录")
                    if audit is not None:
                        digest.update(audit)
                    ok = grade == "A" or flags[grade][pos-1]
                    items.append((grade, pos, raw, audit, ok))
                    size += len(raw) + len(audit or b"")
                    if size >= 1024 * 1024 or len(items) == 256:
                        yield items, max_span_ms
                        items, size = [], 0
                if src.readline():
                    raise ValueError(f"{grade} 多出标注行")
        if evidence.readline():
            raise ValueError("字词记录多出行")
        if expected and expected != digest.hexdigest():
            raise ValueError("字词记录与重标汇总的摘要不符")
    if items:
        yield items, max_span_ms


@dataclass
class Routes:
    decisions: dict
    summary: dict

    def writer(self, stage, stack, main):
        """Reorder the compact review logs together with the restored ABC rows."""
        structural = stack.enter_context((stage / "structural_only.jsonl").open("wb"))
        review = stack.enter_context((stage / "review.jsonl").open("wb"))
        log = stack.enter_context((stage / "review_reasons.jsonl").open("wb"))
        readers = {g: stack.enter_context((stage.parent / f"issues_{g}").open("rb")) for g in "ABC"}

        def route(line, grade, pos):
            code = self.decisions[grade][pos-1]
            if code == REVIEW:
                details = json.loads(readers[grade].readline())
                if (details["grade"], details["grade_line"]) != (grade, pos):
                    raise ValueError(f"复核记录与 {grade} 第 {pos} 行不符")
                log.write(dump(dict(line=line, **details)))
                return review
            return structural if code == STRUCTURAL else main

        return route

    def complete(self, report):
        report.update(self.summary)
        for grade, count in report["counts"].items():
            if count != sum(report[k][grade] for k in ("published", "pending", "review", "structural_only")):
                raise ValueError(f"{grade} 筛选分流总数与原始清单不符")


def screen(abc_dir, realigned, stage, counts, flags, workers, *, include_a=False, max_span_ms=2000):
    if load(realigned / "summary.json").get("segment", {}).get("mode") != "precut":
        raise ValueError("仅支持 align --segmented 后的 finish 结果")
    decisions = {g: bytearray(n) for g, n in counts.items()}
    reasons, languages = Counter(), defaultdict(Counter)
    done = 0
    total = sum(counts.values())
    print(f"[筛选] {total:,} 条，{workers} 进程，最细标注上限 {max_span_ms} ms", flush=True)
    tasks = jobs(abc_dir, realigned, counts, flags, max_span_ms)
    with ExitStack() as stack:
        logs = {g: stack.enter_context((stage.parent / f"issues_{g}").open("xb")) for g in "ABC"}
        for group in abc.audit.parallel(batch, tasks, workers):
            for grade, pos, result in group:
                if result is None:  # Already pending in the verified finish output.
                    continue
                langs, details = result
                code = KEEP
                if details:
                    code = REVIEW
                    logs[grade].write(dump(details))
                    reasons.update(details["reasons"].keys())
                elif grade == "A" and not include_a:
                    code = STRUCTURAL
                decisions[grade][pos-1] = code
                for lang in langs or ["unknown"]:
                    languages[lang][("selected", "review", "structural_only")[code]] += 1
            done += len(group)
            if done == total or done % 50000 < len(group):
                print(f"[筛选] {done:,}/{total:,}", flush=True)
    review = {g: rows.count(REVIEW) for g, rows in decisions.items()}
    structural = {g: rows.count(STRUCTURAL) for g, rows in decisions.items()}
    summary = dict(review=review, review_rows=sum(review.values()), structural_only=structural,
                   structural_only_rows=sum(structural.values()), include_a=include_a,
                   max_span_ms=max_span_ms, reasons=dict(reasons), languages=dict(languages),
                   short_wait=dict(max_speech_ms=MAX_SPEECH_MS, max_gap_ms=MAX_GAP_MS, max_delay_turns=1))
    report = ["# 1 秒 SFT 主集筛选", "", "每条录音可命中多条规则。分歧只用于分流，不改写原文。",
              "", "| 复核原因 | 录音数 |", "|---|---:|"]
    report.extend(f"| {REASONS[k]} | {v:,} |" for k, v in reasons.most_common())
    report += ["", "A 仅核对标注结构。B/C 复用既有识别结果，无法排除共同错误。",
               "单语核对整段及已有局部识别，多语只核对各局部识别与切换边界。",
               "多语录音计入涉及的每个语种。仅统计原流程通过的候选。",
               "", "| 语种 | 选中 | 复核 | 单独保留的 A |", "|---|---:|---:|---:|"]
    for lang, n in sorted(languages.items()):
        report.append(f"| {lang} | {n['selected']:,} | {n['review']:,} | {n['structural_only']:,} |")
    (stage / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return Routes(decisions, summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("abc", "prepared", "realigned", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-span-ms", type=int, default=2000)
    parser.add_argument("--include-a", action="store_true", help="同时纳入没有本轮 ASR 证据的结构合格 A")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.max_span_ms < 1:
        parser.error("workers 和 max-span-ms 必须为正数")
    try:
        check = partial(screen, include_a=args.include_a, max_span_ms=args.max_span_ms)
        summary = publish.publish(args.abc, args.prepared, args.realigned, args.output,
                                  args.workers, screen=check)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"[完成] 主集 {summary['timestamped_rows']:,}，单独保留 A {summary['structural_only_rows']:,}，"
          f"新增复核 {summary['review_rows']:,}，原待复核 {summary['pending_rows']:,}，{args.output}")


if __name__ == "__main__":
    main()
