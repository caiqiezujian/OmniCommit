#!/usr/bin/env python3
"""全量筛查原始时间戳。只读 JSONL，按原行导出重切分候选、复核原因和未命中抽样。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
import json
import math
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_sft_quality as audit

# 均为候选筛查规则，不自动改语种、拆句或插值时间戳。
SENTENCE_BREAK = re.compile(r'[。！？!?؟]|\.(?=\s+[A-Z])')
LATIN_WORD = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
EAST = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7a3]")
EXPECTED = {
    "zh": re.compile(r"[\u3400-\u9fff\uf900-\ufaff]"),
    "ja": re.compile(r"[\u3040-\u30ff\u3400-\u9fff]"),
    "ko": re.compile(r"[\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3]"),
    "ru": re.compile(r"[\u0400-\u052f]"),
    "ar": re.compile(r"[\u0600-\u06ff]"),
    "th": re.compile(r"[\u0e00-\u0e7f]"),
}
LATIN_LANGS = {"en", "de", "fr", "es", "pt", "it", "id", "vi", "nl", "tr", "pl"}
REASONS = {
    "wait_match": "上次审查的单秒窗口命中",
    "long_unit": "单个最细标注达到时长门槛",
    "multi_sentence": "同一最细标注至少 3 秒且含内部句末标点",
    "sparse_text": "长标注正文很少，先核对停顿、漏标或时间边界",
    "script_mismatch": "正文文字系统与语种标签明显不符，先核对语种",
}
REVIEW_FIRST = {"script_mismatch", "sparse_text"}


def suspect_script(lang, text):
    """只提示强烈反例。无法区分英法德等同文字系统的语言。"""
    if lang in EXPECTED and not EXPECTED[lang].search(text):
        words = LATIN_WORD.findall(text)
        return len(words) >= 6 and sum(map(len, words)) >= 20
    if lang in LATIN_LANGS and not LATIN_WORD.search(text):
        return len(EAST.findall(text)) >= 10
    return False


def sparse(text, ms):
    if ms < 5000:
        return False
    # 单个术语、数字、缩写及较慢的语速也可能触发，因此只提示复核。
    if EAST.search(text):
        return sum(c.isalnum() for c in text) * 1000 <= 1.5 * ms
    if any(c.isspace() for c in text) or LATIN_WORD.search(text):
        return sum(any(c.isalnum() for c in w) for w in text.split()) * 1000 <= 0.65 * ms
    return sum(c.isalnum() for c in text) * 1000 <= ms


def units(row):
    """使用与长等待审查相同的子标注优先级，仅用标注上界，不推测 WAV 实际时长。"""
    stamps = row["timestamps"]
    if not isinstance(stamps, list) or not stamps:
        raise ValueError("缺少有效 timestamps")
    if any("index" in s for s in stamps):
        stamps = sorted(stamps, key=lambda s: s["index"])
    end = max(s["end_ms"] for s in stamps)
    if type(end) not in (int, float) or not math.isfinite(end):
        raise ValueError("无效的时间戳上界")
    timed = audit.time_units(row, end)
    # 重铸把纯空白子段并入相邻正文。这里保留原始段号，便于精准回查。
    attrs = []
    for i, parent in enumerate(stamps, 1):
        spans = parent.get("spans")
        for j, child in enumerate(spans or [parent], 1):
            raw = child.get("text_plain") or child.get("text") or child.get("source_text", "")
            if spans and not audit.TAG.sub("", raw).strip():
                continue
            lang = child.get("language") or parent.get("language")
            if not lang:
                tag = re.match(r"\s*<([a-zA-Z]{2,3}(?:[-_][a-zA-Z]+)?)>", child.get("text", ""))
                lang = tag.group(1) if tag else ""
            attrs.append((i, j if spans else None, lang.lower().replace("_", "-").split("-")[0]))
    if not timed or len(timed) != len(attrs):
        raise ValueError("有效时间戳与原始子段无法一一对应")
    for (start, stop, text, origin), (i, j, lang) in zip(timed, attrs):
        yield i, j, lang, start, stop, text, origin


def inspect(row, threshold):
    evidence, flags = [], set()
    for i, j, lang, start, stop, raw, origin in units(row):
        ms = stop - start
        text = unicodedata.normalize("NFKC", raw).strip()
        reasons = []
        if ms >= threshold:
            reasons.append("long_unit")
        if ms >= 3000 and any(any(c.isalpha() for c in text[m.end():])
                              for m in SENTENCE_BREAK.finditer(text)):
            reasons.append("multi_sentence")
        if sparse(text, ms):
            reasons.append("sparse_text")
        if suspect_script(lang, text):
            reasons.append("script_mismatch")
        if reasons:
            flags.update(reasons)
            evidence.append(dict(segment=i, span=j, origin=origin, start_ms=start, end_ms=stop,
                                 language=lang, text=raw, reasons=reasons))
    return flags, evidence


def load_matches(path, source):
    """按时间戳行定位，上次同一行的多个窗口可以对应多个训练行。"""
    if not path:
        return {}, 0
    meta = json.loads((path.parent/"summary.json").read_bytes())
    sources = [Path(s).resolve() for s in meta["timestamps"]]
    if sources.count(source) != 1:
        raise ValueError("上次审查中的时间戳路径与输入文件不唯一匹配，请核对版本")
    target = sources.index(source)
    linked = {}
    total = 0
    with path.open("rb") as f:
        for total, raw in enumerate(f, 1):
            hit = json.loads(raw)
            idx = hit["timestamp_source"]
            if type(idx) is not int or not 0 <= idx < len(sources):
                raise ValueError(f"matches 第 {total} 行时间戳文件索引无效")
            if idx != target:
                continue
            line, audio = hit["timestamp_line"], hit["audio"]
            if type(line) is not int or line <= 0 or not isinstance(audio, str) or not audio.strip():
                raise ValueError(f"matches 第 {total} 行缺少有效时间戳行号或路径")
            if line in linked and linked[line][0] != audio:
                raise ValueError(f"时间戳第 {line} 行在旧清单中有多个音频路径")
            # 一条录音可以有多个窗口。只要有过单秒窗口命中，就保留这一证据。
            single = hit.get("group") != "mixed" or (line in linked and linked[line][1])
            linked[line] = (audio, single)
    expected = meta.get("counts", {}).get("matches")
    if expected is not None and expected != total:
        raise ValueError("matches.jsonl 与原审查总数不符，可能未复制完整")
    print(f"[关联] 原清单 {total:,} 段，本文件命中 {len(linked):,} 行", flush=True)
    return linked, total


def scan_batch(root, first, batch, threshold, links):
    results = []
    for line, raw in enumerate(batch, first):
        prior = links.get(line)
        try:
            row = json.loads(raw)
            audio = audit.annotation_path(row, root)
            flags, evidence = inspect(row, threshold)
        except audit.BAD_ROW as exc:
            if prior:
                raise ValueError(f"原审查命中第 {line} 行，现在无法读取，请核对输入版本。{exc}") from exc
            results.append((None, dict(line=line, error=str(exc)[:320])))
            continue
        if prior and prior[0] != audio:
            raise ValueError(f"第 {line} 行音频路径与审查清单不同，请核对输入版本")
        if prior and prior[1]:
            flags.add("wait_match")
        group = audit.source_group(audio, False)
        if "/meeting/" in audio.replace("\\", "/").casefold():
            group = "会议"
        group += "/有tags" if "tags" in row else "/无tags"
        detail = None
        if flags:
            route = "review_first" if flags & REVIEW_FIRST else "resplit"
            detail = dict(line=line, audio=audio, reasons=sorted(flags), route=route, units=evidence)
        results.append((group, detail))
    return results


def dump(f, item):
    f.write(json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n")


def select(args, source, folder, links):
    # 单次顺序读。仅保留并发队列对应的原文及随机抽样，不将整份时间戳载入内存。
    pending = deque()
    groups = defaultdict(Counter)
    counts = Counter(rows=0, selected=0, unflagged=0, invalid=0, review_first=0, resplit=0,
                     mixed_only_selected=0, mixed_only_unflagged=0)
    reasons = Counter()
    rng = random.Random(args.seed)
    samples = []
    with ExitStack() as stack:
        reader = stack.enter_context(source.open("rb"))
        def output(name):
            return stack.enter_context((folder/name).open("wb"))

        selected, issues, invalid = map(output, ("selected.jsonl", "issues.jsonl", "invalid.jsonl"))

        def jobs():
            first = 1
            while batch := reader.readlines(1024**2):
                stop = first + len(batch)
                linked = {n: links.pop(n) for n in range(first, stop) if n in links}
                pending.append((batch, linked))
                yield source.parent, first, batch, args.long_ms, linked
                first = stop
            if links:
                raise ValueError(f"旧清单的第 {min(links)} 行超出输入文件，请核对版本")

        for results in audit.parallel(scan_batch, jobs(), args.workers):
            batch, linked = pending.popleft()
            if len(batch) != len(results):
                raise RuntimeError("返回行数错误")
            for raw, (group, item) in zip(batch, results):
                counts["rows"] += 1
                line = counts["rows"]
                if line % 50000 == 0:
                    print(f"[进度] 正在处理第 {line:,} 行，已选 {counts['selected']:,} 行，"
                          f"格式异常 {counts['invalid']:,} 行", flush=True)
                if group is None:
                    counts["invalid"] += 1
                    dump(invalid, item)
                    continue
                groups[group]["rows"] += 1
                if line in linked and not linked[line][1]:
                    counts["mixed_only_selected" if item else "mixed_only_unflagged"] += 1
                if item:
                    counts["selected"] += 1
                    counts[item["route"]] += 1
                    groups[group]["selected"] += 1
                    groups[group][item["route"]] += 1
                    reasons.update(item["reasons"])
                    item["selected_line"] = counts["selected"]
                    selected.write(raw.removeprefix(b"\xef\xbb\xbf").rstrip(b"\r\n")+b"\n")
                    dump(issues, item)
                else:
                    counts["unflagged"] += 1
                    # 无放回水塘抽样。只从未命中且可解析的行抽取。
                    if len(samples) < args.sample_size:
                        samples.append((line, raw))
                    elif args.sample_size:
                        k = rng.randrange(counts["unflagged"])
                        if k < args.sample_size:
                            samples[k] = (line, raw)
        if not counts["rows"]:
            raise ValueError("输入文件为空")
        with output("controls.jsonl") as f:
            for _, raw in sorted(samples):
                f.write(raw.removeprefix(b"\xef\xbb\xbf").rstrip(b"\r\n")+b"\n")
    return dict(**counts, groups=groups, reasons=reasons, controls=len(samples),
                control_lines=sorted(line for line, _ in samples))


def run(args):
    if not 1 <= args.workers <= 32 or args.long_ms < 1 or args.sample_size < 0:
        raise ValueError("进程数 1～32，长标注阈值须为正数，抽样数不能为负")
    source = args.input.resolve(strict=True)
    out = args.output_dir.resolve()
    if out.exists():
        raise ValueError(f"为保留旧结果，请指定新目录，{out}")
    inputs = [source]
    if args.matches:
        inputs.extend([args.matches, args.matches.parent/"summary.json"])
    snapshots = [p.stat() for p in inputs]
    print(f"[开始] {source}，{args.workers} 个 CPU 进程，长标注阈值 {args.long_ms} ms", flush=True)
    links, n = load_matches(args.matches, source)
    linked_rows = len(links)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rework-", dir=out.parent) as tmp:
        stage = Path(tmp)/"result"
        stage.mkdir()
        summary = select(args, source, stage, links)
        summary.update(source=str(source), long_ms=args.long_ms, seed=args.seed,
                       matches=str(args.matches.resolve()) if args.matches else None,
                       match_windows=n, linked_rows=linked_rows, rules=REASONS)
        for p, old in zip(inputs, snapshots):
            now = p.stat()
            if (now.st_ino, now.st_size, now.st_mtime_ns) != (old.st_ino, old.st_size, old.st_mtime_ns):
                raise ValueError(f"运行期间文件已变更，{p}")
        (stage/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", "utf-8")
        stage.rename(out)
    print(f"[完成] 共 {summary['rows']:,} 行，入选 {summary['selected']:,} 行"
          f"（建议重切 {summary['resplit']:,}，先复核 {summary['review_first']:,}），"
          f"未命中 {summary['unflagged']:,}，异常 {summary['invalid']:,}，对照 {summary['controls']:,}。")
    print(f"[输出] {out}，先查看 summary.json 和 issues.jsonl")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="原始完整的 timestamped JSONL，非 train.jsonl")
    p.add_argument("output_dir", type=Path, help="新的结果目录")
    p.add_argument("--matches", type=Path, help="可选，关联 long_wait_spans/matches.jsonl")
    p.add_argument("--long-ms", type=int, default=5000, help="最细标注时长阈值，默认 5000 毫秒")
    p.add_argument("--workers", type=int, default=4, help="默认 4 个 CPU 进程，最大 32")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample-size", type=int, default=300, help="随机保留多少条未命中样本供查漏")
    try:
        run(p.parse_args())
    except (OSError,) + audit.BAD_ROW as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
