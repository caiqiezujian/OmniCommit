#!/usr/bin/env python3
"""从 audit_wait_v2 找出连续 WAIT 后下一轮集中提交正文的样本。只读 JSONL。"""
from __future__ import annotations

import argparse
import heapq
from hashlib import blake2b
from array import array
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import groupby, islice
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_sft_quality as audit

BATCH = 32
INPUT_ERRORS = (OSError,) + audit.BAD_ROW


def offsets(path):
    """JSONL 每行只存一个字节偏移。原文仅在命中时解析。"""
    positions = array("Q", [0])
    print(f"[定位] {path}", flush=True)
    with path.open("rb", buffering=4*1024**2) as stream:
        for n, raw in enumerate(stream, 1):
            positions.append(positions[-1] + len(raw))
            if n % 500_000 == 0:
                print(f"[定位] {path.name} {n:,} 行", flush=True)
    return positions


def line_offset(index, number):
    if type(number) is not int or not 1 <= number < len(index):
        raise ValueError(f"文件与审查清单不一致，行号 {number} 越界")
    return index[number-1]


def tasks(manifest, summary, indexes, counts, min_chars):
    """V2 以训练行、等待起点排序。一条录音有多段等待时只读一次。"""
    previous = 0
    with manifest.open("rb") as f:
        for line, group in groupby(map(json.loads, f), key=lambda w: w["train_line"]):
            if line <= previous:
                raise ValueError("等待清单训练行号乱序，请使用同一份完整 V2 输出")
            previous = line
            selected = []
            last = 0
            for w in group:
                counts["windows"] += 1
                if not last < w["first_turn"] <= w["last_turn"]:
                    raise ValueError(f"训练行 {line} 的等待区间重复或乱序")
                last = w["last_turn"]
                if w.get("shape") == "uncut_dense":
                    counts["dense"] += 1
                    counts["dense_next"] += int(w["in_next"])
                if w["case"] in ("missing", "ambiguous", "timing_error"):
                    counts["no_stamp"] += 1
                if w.get("next_turn") != last+1:
                    continue
                dense = w.get("coverage_pct", 0) >= 80
                if dense and not w.get("text_aligned"):
                    counts["unaligned"] += 1
                # 保留纯标签候选。缺少时间戳、正文无法对齐时，仍然能核对等待轮次。
                eight = last-w["first_turn"] == 7 and w["end_ms"]-w["start_ms"] == 8000
                if eight or w["next_chars"] >= min_chars or (dense and w.get("in_next")):
                    selected.append(w)
            if selected:
                idx, number = selected[0]["timestamp_source"], selected[0]["timestamp_line"]
                if any((w["timestamp_source"], w["timestamp_line"]) != (idx, number) for w in selected):
                    raise ValueError(f"训练行 {line} 对应多个时间戳位置")
                ts_pos = None
                if any(w.get("in_next") and w.get("coverage_pct", 0) >= 80 for w in selected):
                    if type(idx) is not int or not 0 <= idx < len(indexes)-1:
                        raise ValueError(f"训练行 {line} 的时间戳文件索引越界")
                    ts_pos = line_offset(indexes[idx+1], number)
                yield line_offset(indexes[0], line), ts_pos, selected
    for field, key in (("windows", "ts.windows"), ("dense", "ts.uncut_dense"),
                       ("dense_next", "ts.uncut_dense_in_next")):
        if counts[field] != summary["counts"].get(key, 0):
            raise ValueError(f"清单与 summary.json 的 {key} 不一致，请检查是否截断或混用版本")


def matching_units(detail, lo, hi, direct_end):
    """只数完整提交到下一轮、结束时间不晚于该轮的单元，合计重叠时取并集。"""
    units = []
    if not detail.get("text_aligned") or hi-lo < audit.LONG_WAIT_US/1000:
        return units
    for u in detail["units"]:
        overlap = min(hi, u["end_ms"]) - max(lo, u["start_ms"])
        if u["in_next"] and overlap > 0 and u["end_ms"] <= direct_end + .0005:
            units.append(dict(u, overlap_ms=round(overlap, 3),
                              coverage_pct=round(100*overlap/(hi-lo), 4)))
    return units if audit.wait_coverage(units, lo, hi)["covered_ms"]*5 >= (hi-lo)*4 else []


def preview(root, limit):
    """仅查看已经导出的例子。即使大文件正在训练服务器上使用也无需打开。"""
    found = {}
    with (root/"examples.jsonl").open("rb") as src:
        for raw in src:
            item = json.loads(raw)
            timing = item.get("timing", {})
            if not timing.get("text_aligned") or not timing.get("next_turn"):
                continue
            start, stop = item["first_turn"], item["last_turn"]
            turns = [t for t in item["turns"] if start <= t["turn"] <= stop+1]
            if ([t["turn"] for t in turns] != list(range(start, stop+2))
                    or not all(t["reply"] == audit.WAIT for t in turns[:-1])
                    or not turns[-1]["reply"].startswith(audit.DIRECT)):
                continue
            lo, hi = timing["start_ms"], timing["end_ms"]
            units = matching_units(timing, lo, hi, turns[-1]["end"]*1000)
            if units:
                u = units[0]
                eight = len(turns) == 9 and all(round((t["end"]-t["start"])*1e6) == 1_000_000
                                                for t in turns[:-1]) and turns[-1]["end"]*1000-hi <= 1000.0005
                found[item["line"], start] = (eight, len(turns[-1]["reply"]), (
                    f"训练第 {item['line']} 行，第 {start}～{stop} 轮 WAIT（{lo/1000:g}～{hi/1000:g} 秒）\n"
                    f"下一轮提交了 {len(units)} 条相交标注，首条 {u['start_ms']/1000:g}～{u['end_ms']/1000:g} 秒　{u['text']}\n"
                    f"第 {stop+1} 轮　{turns[-1]['reply']}"))
    print(f"[仅预览原抽样] 匹配 {len(found)} 段，优先展示连续 8 个 1 秒 WAIT 的例子。")
    for _, _, text in sorted(found.values(), reverse=True)[:limit]:
        print("\n" + text)
    return len(found)


def match_window(w, grid, findings):
    """先复核真实训练标签，再区分整段长标注、若干已完结短标注以及仅有标签的候选。"""
    _, end, replies, runs = grid
    a, b = w["first_turn"]-1, w["last_turn"]
    if (a, b) not in runs or b >= len(replies):
        raise ValueError("等待轮次或时间与清单不一致")
    lo, hi = end[a]/1000, end[b]/1000
    if (lo, hi) != (w["start_ms"], w["end_ms"]):
        raise ValueError("等待轮次或时间与清单不一致")
    direct = replies[b]
    text = direct.removeprefix(audit.DIRECT)
    key = audit.transcript_key(text.replace(audit.SPK_CHANGE, ""))
    if not direct.startswith(audit.DIRECT) or len(key) != w["next_chars"]:
        raise ValueError("下一轮正文与清单不一致")
    units = []
    if w.get("in_next") and w.get("coverage_pct", 0) >= 80:
        _, _, case, detail = findings[a]
        if (case != w["case"] or not detail["text_aligned"] or detail.get("shape") != w.get("shape")
                or detail["coverage_pct"] != w["coverage_pct"] or not any(u["in_next"] for u in detail["units"])):
            raise ValueError("标注与清单不一致")
        units = matching_units(detail, lo, hi, end[b+1]/1000)
    widths = [end[i+1]-end[i] for i in range(a, b)]
    regular = all(d == 1_000_000 for d in widths) and end[b+1]-end[b] <= 1_000_000
    group = "mixed" if not regular else "eight" if b-a == 8 else "regular"
    if not units:
        evidence = "labels_only"
    elif any(u["end_ms"] > hi and u["coverage_pct"] >= 80 for u in units):
        evidence = "long_unit"
    else:
        evidence = "multiple_units" if len(units) > 1 else "already_ended"
    joined = "".join(u["text"] for u in units)
    whole = bool(units) and audit.transcript_key(joined) == key
    length = sum(ch.isalnum() for ch in joined)
    return dict(train_line=w["train_line"], audio=w["audio"], timestamp_source=w["timestamp_source"],
                timestamp_line=w["timestamp_line"], source=w["source"], group=group,
                first_turn=a+1, last_turn=b, wait_turns=b-a, wait_ms=round(hi-lo, 3),
                start_ms=lo, end_ms=hi, wait_chunks_ms=[v/1000 for v in widths],
                direct_turn=b+1, direct_end_ms=end[b+1]/1000, direct=direct,
                speaker_change=audit.SPK_CHANGE in text, whole_reply=whole, evidence=evidence, case=w["case"],
                direct_chars=sum(ch.isalnum() for ch in text.replace(audit.SPK_CHANGE, "")),
                matched_chars=length, coverage_pct=audit.wait_coverage(units, lo, hi)["coverage_pct"], units=units)


def find_batch(paths, batch, export_rows):
    results = []
    with ExitStack() as stack:
        files = [stack.enter_context(p.open("rb")) for p in paths]
        for pos, ts_pos, selected in batch:
            w = selected[0]
            line = w["train_line"]
            files[0].seek(pos)
            raw, ts_raw = files[0].readline(), None
            try:
                row = json.loads(raw)
                audio = audit.decode_chunk_ref(row["audios"][0])["path"]
                if any(x["audio"] != audio for x in selected):
                    raise ValueError("音频路径与原审查文件不一致")
                audit.validate_row(row, audit.TOKENS)
                grid = audit.timeline(row)
                if all(reply == audit.WAIT for reply in grid[2]):
                    raise ValueError("已审查为有正文的录音现在全为 WAIT，请核对训练集版本")
                by_turn = {}
                if ts_pos is not None:
                    idx = w["timestamp_source"]+1
                    files[idx].seek(ts_pos)
                    ts_raw = files[idx].readline()
                    stamp = json.loads(ts_raw)
                    if audio != audit.annotation_path(stamp, paths[idx].parent):
                        raise ValueError("时间戳音频路径与原审查文件不一致")
                    by_turn = {f[0]: f for f in audit.timing_findings(row, stamp, grid)}
                hits = [match_window(candidate, grid, by_turn) for candidate in selected]
                pair = (raw, ts_raw) if export_rows and any(h["units"] for h in hits) else None
                results.append((pos, hits, pair))
            except audit.BAD_ROW as exc:
                raise ValueError(f"训练第 {line} 行，时间戳第 {w['timestamp_line']} 行核对失败，{exc}") from exc
    return results


def write_summary(folder, counts, sources, paths, pools, examples, export_rows):
    details = dict(train=str(paths[0]), timestamps=[str(p) for p in paths[1:]],
                   export_rows=export_rows, counts=counts, sources=sources)
    (folder/"summary.json").write_text(json.dumps(details, ensure_ascii=False, indent=2)+"\n", "utf-8")
    lines = [
        f"审查时已排除全 WAIT 静音录音 {counts['silence']:,} 行。",
        f"清单共 {counts['windows']:,} 段长等待。复核 {counts['checked']:,} 段候选，"
        f"下一轮提交的标注覆盖等待至少 80% 的有 {counts['matches']:,} 段，涉及 {counts['matched_rows']:,} 条训练数据。",
        f"单条长标注跨过等待终点 {counts['long_unit']:,} 段，多条合计覆盖 {counts['multiple_units']:,} 段，"
        f"单条已提前结束 {counts['already_ended']:,} 段。",
        f"其中连续 8 个完整 1 秒 WAIT 后出字 {counts['eight']:,} 段，"
        f"其他单秒等待 {counts['regular']:,} 段，混合块长等其他情况 {counts['mixed']:,} 段。",
        f"优先检查 {counts['priority']:,} 段，其中连续 8 轮 {counts['priority_eight']:,} 段。",
        f"额外保留仅符合标签条件的候选 {counts['labels_only']:,} 段，其中连续 8 个 1 秒 WAIT 的有"
        f" {counts['labels_only_eight']:,} 段。未计入上面的命中。",
        "只核对训练标签与标注。无法确定真实发声起止，各秒正文也不能从整句时间戳推算。",
    ]
    print("[完成] " + "\n".join(lines[:-1]), flush=True)
    for group, title in (("eight", "连续 8 轮"), ("regular", "其他单秒等待"), ("mixed", "含合并块等")):
        # 各组每个训练行最多出现一次。
        pool = sorted(pools[group], reverse=True)[:examples]
        if pool:
            lines.extend(["", f"【{title}】"])
        for _, _, _, h in pool:
            lines.extend([
                f"训练第 {h['train_line']} 行，时间戳文件 {h['timestamp_source']+1} 第 {h['timestamp_line']} 行",
                f"音频 {h['audio']}",
                f"第 {h['first_turn']}～{h['last_turn']} 轮 WAIT（{h['start_ms']/1000:g}～{h['end_ms']/1000:g} 秒）",
                f"该轮提交的标注覆盖等待的 {h['coverage_pct']:g}%",
                *(f"  {u['origin']} {u['start_ms']/1000:g}～{u['end_ms']/1000:g} 秒　{u['text']}" for u in h['units']),
                f"第 {h['direct_turn']} 轮（至 {h['direct_end_ms']/1000:g} 秒）　{h['direct']}", "",
            ])
    (folder/"examples.txt").write_text("\n".join(lines)+"\n", "utf-8")


def extract(args, folder, summary, manifest, paths):
    indexes = [offsets(p) for p in paths]
    if len(indexes[0])-1 != summary["counts"]["lines"]:
        raise ValueError("训练行数与原审查不一致，请检查输入文件版本")
    counts = Counter(silence=summary["counts"].get("all_wait", 0), matches=0, matched_rows=0,
                     long_unit=0, multiple_units=0, already_ended=0, labels_only=0, labels_only_eight=0,
                     checked=0, eight=0, regular=0, mixed=0, priority=0, priority_eight=0)
    pools, sources = defaultdict(list), Counter()
    jobs = tasks(manifest, summary, indexes, counts, args.min_chars)
    batches = iter(lambda: list(islice(jobs, BATCH)), [])
    requests = ((paths, batch, args.export_rows) for batch in batches)
    print(f"[筛选] {args.workers} 个 CPU 进程，原数据只读，全 WAIT 静音行已排除", flush=True)
    with ExitStack() as stack:
        def output(name):
            return stack.enter_context((folder/name).open("wb", buffering=1024**2))

        matches = output("matches.jsonl")
        eight = output("eight_wait.jsonl")
        priority = output("priority.jsonl")
        labels_only = output("labels_only.jsonl")
        if args.export_rows:
            train_out, stamp_out = output("matched_train.jsonl"), output("matched_timestamps.jsonl")
        for batch in audit.parallel(find_batch, requests, args.workers):
            before = counts["checked"]
            for pos, candidates, pair in batch:
                counts["checked"] += len(candidates)
                hits = []
                for h in candidates:
                    if h["units"]:
                        hits.append(h)
                    elif h["group"] == "eight" or h["direct_chars"] >= args.min_chars:
                        counts["labels_only"] += 1
                        counts["labels_only_eight"] += int(h["group"] == "eight")
                        labels_only.write(json.dumps(h, ensure_ascii=False, separators=(",", ":")).encode()+b"\n")
                if not hits:
                    continue
                counts["matched_rows"] += 1
                if pair is not None:
                    for dest, raw in zip((train_out, stamp_out), pair):
                        dest.write(raw.removeprefix(b"\xef\xbb\xbf").rstrip(b"\r\n")+b"\n")
                best = {}
                for h in hits:
                    group = h["group"]
                    counts["matches"] += 1
                    counts[group] += 1
                    counts[h["evidence"]] += 1
                    counts["with_switch"] += int(h["speaker_change"])
                    counts["whole_reply"] += int(h["whole_reply"])
                    counts["with_span"] += int(any(u["origin"] == "span" for u in h["units"]))
                    sources[h["source"]] += 1
                    if pair is not None:
                        h["subset_line"] = counts["matched_rows"]
                    h["priority"] = group != "mixed" and h["matched_chars"] >= args.min_chars
                    data = json.dumps(h, ensure_ascii=False, separators=(",", ":")).encode()+b"\n"
                    matches.write(data)
                    if group == "eight":
                        eight.write(data)
                    if h["priority"]:
                        priority.write(data)
                        counts["priority"] += 1
                        counts["priority_eight"] += int(group == "eight")
                    # 第一优先级是整句长文本，其次是其他长文本，组内用原始行位置确定稳定抽样顺序。
                    score = (h["priority"], h["whole_reply"])
                    if group not in best or score > best[group][0]:
                        best[group] = score, h
                for group, (score, hit) in best.items():
                    rank = blake2b(str(pos).encode(), digest_size=8).digest()
                    item = (score, rank, pos, hit)
                    heapq.heappush(pools[group], item)
                    if len(pools[group]) > args.examples:
                        heapq.heappop(pools[group])
            if before//10000 != counts["checked"]//10000:
                print(f"[进度] 已复核 {counts['checked']:,} 段，命中 {counts['matches']:,} 段，"
                      f"连续 8 轮 {counts['eight']:,} 段", flush=True)
    counts["not_confirmed"] = counts["checked"] - counts["matches"]
    counts["priority_min_chars"] = args.min_chars
    counts["total_eight_labels"] = counts["eight"] + counts["labels_only_eight"]
    write_summary(folder, counts, sources, paths, pools, args.examples, args.export_rows)
    return counts


def run(args):
    if not 1 <= args.workers <= 32 or not 1 <= args.examples <= 100 or args.min_chars < 1:
        raise ValueError("进程数 1～32，每组示例数 1～100，优先筛选的字符数必须为正整数")
    root = args.audit_dir.resolve(strict=True)
    base = root/"summary.json"
    manifest = root/"wait_windows.jsonl"
    folder = (args.output_dir or root/"long_wait_spans").resolve()
    if folder.exists():
        raise ValueError(f"输出目录已存在，请换一个 --output-dir，{folder}")
    if not manifest.is_file():
        raise ValueError(f"没有找到 {manifest}，请使用前一步完整的 audit_wait_v2 目录")
    before = base.stat()
    summary = json.loads(base.read_bytes())
    if summary["partial"] or not summary["timestamps"] or "uncut_dense" not in summary["checks"]:
        raise ValueError("需要有 --timestamps 的全量 V2 审查目录")
    paths = [Path(p).resolve(strict=True) for p in [summary["train"], *summary["timestamps"]]]
    inputs = [base, manifest, *paths]
    stats = [before, *(p.stat() for p in inputs[1:])]
    if stats[2].st_size != summary["bytes_scanned"]:
        raise ValueError("训练文件大小与原审查不一致，不能按旧行号提取")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".long-wait-", dir=folder.parent) as tmp:
        stage = Path(tmp)/"result"
        stage.mkdir()
        counts = extract(args, stage, summary, manifest, paths)
        for p, old in zip(inputs, stats):
            new = p.stat()
            if not os.path.samestat(old, new) or (old.st_size, old.st_mtime_ns) != (new.st_size, new.st_mtime_ns):
                raise ValueError(f"处理期间文件发生变化，{p}")
        stage.rename(folder)
    print(f"[输出] {folder}，先看 examples.txt", flush=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir", type=Path, help="含 summary.json 和 wait_windows.jsonl 的 V2 结果目录")
    parser.add_argument("--output-dir", type=Path, help="新目录，默认在审查目录下生成 long_wait_spans")
    parser.add_argument("--workers", type=int, default=4, help="CPU 进程数，默认 4，最大 32")
    parser.add_argument("--examples", type=int, default=5, help="每组最多展示多少行，默认 5")
    parser.add_argument("--min-chars", type=int, default=20, help="优先清单与纯标签补充候选的长度门槛，默认 20 个文字或数字")
    parser.add_argument("--export-rows", action="store_true", help="另存完整训练行和时间戳，文件可能较大")
    parser.add_argument("--preview", action="store_true", help="只从 examples.jsonl 打印少量示例，不打开训练集")
    args = parser.parse_args()
    try:
        if args.preview:
            if args.output_dir or args.export_rows or not 1 <= args.examples <= 100:
                parser.error("预览仅打印 1～100 个样本，请勿指定输出目录或导出原行")
            preview(args.audit_dir, args.examples)
        else:
            run(args)
    except INPUT_ERRORS as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
