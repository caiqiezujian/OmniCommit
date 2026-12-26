#!/usr/bin/env python3
"""将原始 timestamped JSONL 按录音分到 A/B/C。仅使用 CPU 和标注，不访问音频。"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_sft_quality as audit
from select_timestamp_rework import EXPECTED, LATIN_LANGS, LATIN_WORD, sparse, suspect_script

GRADES = {"A": "可直接保留的候选", "B": "建议重切分、重对齐", "C": "先核查正文、语种或标注"}
B_REASONS = {
    "long_unit": "最细单元超过 3000 ms",
    "short_ratio": "不超过 2000 ms 的单元不足 90%",
    "multi_sentence": "同一单元内部有明显句末标点",
}
C_REASONS = {
    "invalid_json": "空行、无效 UTF-8、非标准 JSON 或非对象",
    "audio_path": "缺少唯一的音频路径",
    "bad_timing": "时间缺失、越界、倒置、索引异常或起点乱序",
    "bad_annotation": "缺少有效标注或标注结构异常",
    "text_mismatch": "正文、副本或切分结果不一致",
    "attribution": "语种或说话人标记不一致",
    "script_mismatch": "语种与正文使用的文字系统明显冲突",
    "sparse_text": "长时间区间内的文字异常稀疏",
    "dense_fillers": "同一说话人连续至少 3 个独立语气词",
}
BATCH_BYTES = 1024 * 1024
SENTENCE = re.compile(r'[。!?؟।]+|(?<!\.)\.(?!\.)(?=\s|[”’」』"\x27])')
ABBR = re.compile(r'(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|vs|etc|fig|no|st|e\.g|i\.e)|\b[A-Z](?:\.[A-Z])*)$', re.I)
FILLER = re.compile(r"呃|嗯|啊|唔|哦|u+m+|u+h+|uhm+|erm+|hm+", re.I)
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
LANG_TAG = re.compile(r"<([a-zA-Z]{2,3}(?:[-_][a-zA-Z0-9]+)?)>")
SPEAKER_TAG = re.compile(r"<(spk[1-9]\d*)>")
SPACE = re.compile(r"\s+")
BOUNDS = (1000, 2000, 3000, 5000, 8000)
BINS = ("≤1s", "1–2s", "2–3s", "3–5s", "5–8s", ">8s")


def multiple_sentences(text):
    for match in SENTENCE.finditer(text):
        left = text[:match.start()].rstrip()
        if match[0] == "." and ABBR.search(left):
            continue
        if any(c.isalnum() for c in left) and any(c.isalnum() for c in text[match.end():]):
            return True
    return False


def filler_count(text):
    """只算整段均由独立语气词组成的情况，例如“呃，嗯”，不删语气词。"""
    if len(text) > 64 or any(c.isdigit() for c in text):
        return 0
    count = 0
    for token in WORD.findall(text):
        if all(c in "呃嗯啊唔哦" for c in token):
            count += len(token)
        elif FILLER.fullmatch(token):
            count += 1
        else:
            return 0
    return count


def compact(text):
    return SPACE.sub("", audit.TAG.sub("", text))


def simple_text(item):
    copies = [item[k] for k in ("text_plain", "text", "source_text") if k in item]
    if not copies or not all(isinstance(t, str) for t in copies):
        raise ValueError("missing text in annotation")
    if any(compact(t) != compact(copies[0]) for t in copies[1:]):
        raise ValueError("text copies differ")
    return copies[0]


def simple_units(row, stamps, bound):
    """无完整 messages/output 的单人术语数据，保留标点和数字，忽略排版空白。"""
    timed = audit.time_units(row, bound)
    attrs, parents = [], []
    for parent in stamps:
        children = parent.get("spans")
        combined = []
        for child in children or [parent]:
            body = simple_text(child)
            combined.append(body)
            marked = child.get("text") or child.get("source_text") or body
            lang = child.get("language") or parent.get("language") or ""
            speaker = child.get("speaker") or parent.get("speaker") or ""
            for field, pattern, current in (("language", LANG_TAG, lang), ("speaker", SPEAKER_TAG, speaker)):
                tag = pattern.search(marked)
                if tag and current and tag[1] != current:
                    raise ValueError("inconsistent attribution for " + field)
                if tag and not current:
                    if field == "language":
                        lang = tag[1]
                    else:
                        speaker = tag[1]
            attrs.append((lang, speaker))
        joined = compact("".join(combined))
        if children and any(k in parent for k in ("text", "text_plain", "source_text")):
            if joined != compact(simple_text(parent)):
                raise ValueError("span text differs from parent")
        parents.append(joined)
    for field in ("句子", "text", "split_text"):
        if field in row and (not isinstance(row[field], str) or compact(row[field]) != "".join(parents)):
            raise ValueError("timestamp text differs from " + field)
    if len(timed) != len(attrs):
        raise ValueError("annotation count mismatch")
    for (start, end, text, origin), (lang, speaker) in zip(timed, attrs):
        yield start, end, ((lang, speaker, text),), origin


def read_units(row):
    stamps = row.get("timestamps")
    if not isinstance(stamps, list) or not stamps or not all(isinstance(t, dict) for t in stamps):
        raise ValueError("missing or invalid timestamps")
    if any("index" in t for t in stamps):
        if any(type(t.get("index")) is not int for t in stamps):
            raise ValueError("invalid timestamp index")
        stamps = sorted(stamps, key=lambda t: t["index"])
    # 没有录音时长时只能验证标注内部边界，不能凭最后一段推断文件实际长度。
    bound = 0
    for s in stamps:
        start, end = s.get("start_ms"), s.get("end_ms")
        if (not all(type(x) in (float, int) and math.isfinite(x) for x in (start, end))
                or not 0 <= start < end):
            raise ValueError("invalid segment interval")
        bound = max(bound, end)
    for key, factor in (("duration_ms", 1), ("duration_s", 1000)):
        if key in row:
            d = row[key]
            if type(d) not in (int, float) or not math.isfinite(d) or d <= 0 or bound > d * factor + 1:
                raise ValueError("interval exceeds " + key)
    if "messages" not in row and "output" not in row:
        yield from simple_units(row, stamps, bound)
        return
    # 与 recast_1s 一致，先核对 assistant、output、父段及子段，再展开最细的真实边界。
    source = audit._empty_spans_to_none(audit.normalize_source_record(row))
    parents = audit.parse_record(source, bound)
    origins = ["span" if p.children else "segment" for p in parents
               for part in (p.children or (p,)) if not p.children or part.text.strip()]
    timed = audit.span_units(parents, Counter())
    if len(timed) != len(origins):
        raise ValueError("annotation count mismatch")
    for unit, origin in zip(timed, origins):
        yield unit.start_ms, unit.end_ms, unit.spans, origin


def invalid_reason(exc):
    msg = str(exc).lower()
    if any(s in msg for s in ("interval", "chronological", "index", "indices", "end_ms", "start_ms",
                               "乱序", "越界", "不连续")):
        return "bad_timing"
    if any(s in msg for s in ("speaker", "attribution", "language", "header", "speakers")):
        return "attribution"
    if any(s in msg for s in ("differ", "cover", "disagree", "reference", "mismatch")):
        return "text_mismatch"
    return "bad_annotation"


def script_conflict(code, text):
    if suspect_script(code, text):
        return True
    # 其他明显冲突，例如标为中文的整段韩文。保留夹杂术语的正常句子。
    expected = EXPECTED.get(code) or (LATIN_WORD if code in LATIN_LANGS else None)
    if not expected or expected.search(text) or text.isascii():
        return False
    return sum(ch.isalpha() and not ch.isascii() for ch in text) >= 10


def summarize_units(units):
    evidence, langs = {}, set()
    n_short = n = spans = 0
    longest, run, last_voice = 0, 0, None
    histogram = [0] * len(BINS)
    speech = []

    def check_speech():
        # 连续同一语种、同一说话人的短 span 可能各只有一两个词。
        if len(speech) > 1 and "script_mismatch" not in evidence:
            joined = " ".join(speech)
            if script_conflict(last_voice[0], joined):
                evidence["script_mismatch"] = joined[:120]
        speech.clear()

    for start, end, parts, origin in units:
        ms = round(end - start, 6)
        longest = max(longest, ms)
        n += 1
        n_short += ms <= 2000
        spans += origin == "span"
        histogram[sum(ms > b for b in BOUNDS)] += 1
        body = unicodedata.normalize("NFKC", "".join(t for _, _, t in parts)).strip()
        if not body:
            raise ValueError("empty annotation text")
        issues = []
        if ms > 3000:
            issues.append("long_unit")
        if multiple_sentences(body):
            issues.append("multi_sentence")
        if sparse(body, ms):
            issues.append("sparse_text")
        for lang, speaker, part in parts:
            code = lang.lower().replace("_", "-").split("-")[0]
            if code:
                langs.add(code)
            if (code, speaker) != last_voice:
                check_speech()
                run = 0
            last_voice = (code, speaker)
            speech.append(part)
            if script_conflict(code, part):
                issues.append("script_mismatch")
            k = filler_count(part)
            run = run + k if k else 0
            if run >= 3:
                issues.append("dense_fillers")
        for issue in issues:
            evidence.setdefault(issue, f"{start:g}–{end:g} ms {body[:100]}")
    check_speech()
    if not n:
        raise ValueError("missing transcript units")
    if n_short * 10 < n * 9:
        evidence["short_ratio"] = f"{n_short}/{n}，最长 {longest:g} ms"
    return dict(grade="C" if evidence.keys() & C_REASONS.keys() else "B" if evidence else "A",
                reasons=sorted(evidence), evidence=evidence,
                lang="多语种" if len(langs) > 1 else next(iter(langs), "未标语种"),
                histogram=histogram, spans=spans, units=n)


def classify(row):
    try:
        path = audit.annotation_path(row, Path("."))
    except audit.BAD_ROW as exc:
        return dict(grade="C", reasons=["audio_path"], example=str(exc), source="路径异常")
    source = audit.source_group(path, False)
    if "/meeting/" in path.replace("\\", "/").casefold():
        source = "会议"
    try:
        result = summarize_units(read_units(row))
    except audit.BAD_ROW as exc:
        result = dict(grade="C", reasons=[invalid_reason(exc)], example=str(exc)[:160])
    result["source"] = source
    result["format"] = ("单人或简化格式" if "messages" not in row and "output" not in row
                        else "带 tags" if "tags" in row else "无 tags")
    return result


def bad_constant(name):
    raise ValueError(f"非法 JSON 常数 {name}")


def scan_batch(batch):
    results = []
    for raw in batch:
        try:
            row = json.loads(raw.decode("utf-8-sig"), parse_constant=bad_constant)
            if not isinstance(row, dict):
                raise ValueError("JSON 行必须是对象")
        except (ValueError, RecursionError) as exc:
            results.append(dict(grade="C", reasons=["invalid_json"], example=str(exc)[:160],
                                   source="无效行"))
        else:
            results.append(classify(row))
    return results


def wrap_invalid(raw, line, error):
    # 无法解析的行也在 C 中保留一个可溯源的合法对象，避免后续读取整个文件失败。
    item = dict(_abc_line=line, _abc_error=error)
    try:
        item["_abc_raw"] = raw.decode("utf-8")
    except UnicodeDecodeError:
        item["_abc_base64"] = base64.b64encode(raw).decode("ascii")
    return json.dumps(item, ensure_ascii=False).encode("utf-8")


def percentage(n, total):
    return round(100 * n / total, 3) if total else 0


def scan(path, stage, size, workers):
    counts = dict.fromkeys(GRADES, 0)
    reasons, examples = Counter(), defaultdict(list)
    sources, languages, formats = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    histogram, span_count = [0] * len(BINS), 0
    pending = deque()
    consumed = rows = 0
    started = monotonic()
    with ExitStack() as stack:
        reader = stack.enter_context(path.open("rb", buffering=BATCH_BYTES))
        outputs = {key: stack.enter_context((stage/f"{key}.jsonl").open("wb", buffering=BATCH_BYTES))
                   for key in GRADES}
        index = stack.enter_context((stage/"index.tsv").open("w", encoding="utf-8", newline="\n"))
        index.write("line\tgrade\tgrade_line\treasons\n")

        def jobs():
            # parallel 最多保留 2 × workers 批。父进程持有原文，按提交先后写盘。
            while batch := reader.readlines(BATCH_BYTES):
                pending.append(batch)
                yield (batch,)

        for results in audit.parallel(scan_batch, jobs(), workers):
            batch = pending.popleft()
            if len(batch) != len(results):
                raise RuntimeError("分批处理返回行数异常")
            for data, result in zip(batch, results):
                rows += 1
                consumed += len(data)
                grade, why = result["grade"], result["reasons"]
                counts[grade] += 1
                sources[result["source"]][grade] += 1
                languages[result.get("lang", "无法解析")][grade] += 1
                formats[result.get("format", "无法解析")][grade] += 1
                if "histogram" in result:
                    span_count += result["spans"]
                    for i, value in enumerate(result["histogram"]):
                        histogram[i] += value
                reasons.update(why)
                for reason in why:
                    if len(examples[reason]) < 3:
                        detail = result.get("evidence", {}).get(reason, result.get("example", ""))
                        examples[reason].append(dict(line=rows, grade=grade, grade_line=counts[grade],
                                                     detail=detail))
                raw = data.removeprefix(b"\xef\xbb\xbf").rstrip(b"\r\n")
                if "invalid_json" in why:
                    raw = wrap_invalid(raw, rows, result["example"])
                outputs[grade].write(raw + b"\n")
                index.write(f"{rows}\t{grade}\t{counts[grade]}\t{','.join(why)}\n")
                if rows % 50000 == 0:
                    speed = rows / max(.001, monotonic() - started)
                    print(f"[进度] {rows:,} 行，已读 {consumed/size:.1%}，A {counts['A']:,}，"
                          f"B {counts['B']:,}，C {counts['C']:,}，{speed:,.0f} 行/秒", flush=True)
    if pending or not rows or rows != sum(counts.values()) or consumed != size:
        raise ValueError("输入为空或行数、读取字节数核对失败")
    for groups in (sources, languages, formats):
        for stats in groups.values():
            for grade in GRADES:
                stats.setdefault(grade, 0)
    return dict(input=str(path), bytes_read=consumed, rows=rows, workers=workers, counts=counts,
                percentages={k: percentage(v, rows) for k, v in counts.items()},
                labels=GRADES, rules={**B_REASONS, **C_REASONS}, examples=examples,
                reasons={k: reasons[k] for k in (*B_REASONS, *C_REASONS)},
                by_source=sources, by_language=languages, by_format=formats, span_units=span_count,
                fallback_units=sum(histogram)-span_count, unit_durations=dict(zip(BINS, histogram)),
                elapsed_s=round(monotonic()-started, 2))


def safe_text(value):
    return " ".join(str(value).split()).replace("|", "｜").replace("<", "＜").replace(">", "＞")


def report(summary):
    total = summary["rows"]
    lines = [
        "# 时间戳 ABC 筛查报告", "",
        f"输入 {total:,} 行，输出三组共 {sum(summary['counts'].values()):,} 行。"
        f"使用 {summary['workers']} 个 CPU 进程，用时 {summary['elapsed_s']:,.2f} 秒。", "",
        "| 等级 | 录音行数 | 占全部输入 | 建议 |", "|---|---:|---:|---|"]
    for k, text in GRADES.items():
        lines.append(f"| {k} | {summary['counts'][k]:,} | {summary['percentages'][k]:.3f}% | {text} |")
    lines.extend([
        "", "同一行只输出一次，优先级 C > B > A。A 代表通过标注检查，未验证音频内容及实际发声边界。",
        "语种检查只提示明显的文字系统冲突，不能区分同文字系统的语言。稀疏正文可能包含真实停顿。",
        "未声明音频时长时只能核对标注内的时间边界。空行、损坏 JSON 和非对象行由 C 类包装保留。",
        "用 index.tsv 的原行号、等级、组内行号和原因码回查。两种行号均从 1 开始。",
        "", "## 各规则命中情况", "",
        "每条录音每条规则只计一次。原因可重叠，包含因更高优先级进入 C 的记录。", "",
        "| 规则 | 录音行数 | 含义 | 原文件示例行号 |", "|---|---:|---|---|"])
    for reason, text in summary["rules"].items():
        nums = ", ".join(str(e["line"]) for e in summary["examples"].get(reason, ()))
        lines.append(f"| {reason} | {summary['reasons'].get(reason, 0):,} | {text} | {nums} |")
    for title, key in (("按标注格式分布", "by_format"), ("来源分布", "by_source"),
                       ("按标注语种分布", "by_language")):
        lines.extend(["", f"## {title}", "", "| 分组 | 总行数 | A | B | C | A 占本组 |",
                      "|---|---:|---:|---:|---:|---:|"])
        for name, counts in sorted(summary[key].items(), key=lambda pair: -sum(pair[1].values())):
            n = sum(counts.values())
            lines.append(f"| {safe_text(name)} | {n:,} | {counts['A']:,} | {counts['B']:,} | "
                         f"{counts['C']:,} | {percentage(counts['A'], n):.2f}% |")
    lines.extend(["", "## 最细时间标注", "",
                  f"可解析的子段 {summary['span_units']:,} 个，回退到父段 {summary['fallback_units']:,} 个。"
                  "各档包含右端点，最后一档为超过 8 秒。", "",
                  "| 时长 | 单元数 |", "|---|---:|"])
    for label, n in summary["unit_durations"].items():
        lines.append(f"| {label} | {n:,} |")
    return "\n".join(lines) + "\n"


def run(args):
    path = args.input.resolve(strict=True)
    out = args.output_dir.resolve()
    if not 1 <= args.workers <= 32:
        raise ValueError("进程数需在 1～32 之间")
    if out.exists():
        raise ValueError(f"请指定新的输出目录，已有目录不会覆盖。{out}")
    before = path.stat()
    if not path.is_file() or not before.st_size:
        raise ValueError("输入必须是非空的 timestamped JSONL 文件")
    print(f"[开始] {path}，{before.st_size/1024**3:.2f} GiB，{args.workers} 个 CPU 进程，只读 JSONL", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".abc-") as temp:
        stage = Path(temp)/"result"
        stage.mkdir()
        summary = scan(path, stage, before.st_size, args.workers)
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError("运行期间输入文件发生变化，未发布结果")
        (stage/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n",
                                          encoding="utf-8", errors="backslashreplace")
        (stage/"report.md").write_text(report(summary), encoding="utf-8", errors="replace")
        stage.rename(out)
    counts = summary["counts"]
    print(f"[完成] 共 {summary['rows']:,} 行，A {counts['A']:,}，B {counts['B']:,}，C {counts['C']:,}。"
          f"用时 {summary['elapsed_s']:.1f} 秒。", flush=True)
    print(f"[报告] {out/'report.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="原始全量 timestamped JSONL")
    parser.add_argument("output_dir", type=Path, help="新的结果目录")
    parser.add_argument("--workers", type=int, default=32, help="CPU 进程数，默认 32")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
