#!/usr/bin/env python3
"""二次筛选多语录音。任一换语种处的标注间隔严格超过阈值，整行原样保留一次。"""
from functools import partial
from itertools import groupby
import math
from pathlib import Path
import re

from filter_multilingual import (
    TAG, blank_part, filter_jsonl, has_source_pair, language, output_segments, part_languages,
)


# 已有第一轮结果时直接运行 python3 -u Data-Scripts/filter_codeswitch_gaps.py
INPUT_JSONL = Path("/data/yb/Code/OmniCommit/Fourth/datasets/codeswitch_review/multilingual.jsonl")
GAP_MS = 1000  # 严格大于 1 秒。改为 1500 或 2000 可筛选超过 1.5 秒或 2 秒的录音。
OUTPUT_JSONL = INPUT_JSONL.with_name(f"multilingual_gap_gt_{GAP_MS}ms.jsonl")
WORKERS = 32
UNKNOWN = (None, None, True)


def interval(part):
    if isinstance(part, dict):
        start, end = part.get("start_ms"), part.get("end_ms")
        if (type(start) in (int, float) and type(end) in (int, float)
                and 0 <= start < end and math.isfinite(end)):
            return start, end
    return None


def edge_languages(part, inherited=None):
    """混语段的 languages 是集合，不能按列表顺序猜测开头和结尾。"""
    if not isinstance(part, dict):
        return UNKNOWN
    codes = part_languages(part)
    for key in ("source_text", "text"):
        text = part.get(key)
        if not isinstance(text, str) or not text.strip():
            continue
        # 旧版 output 可能省略连续语种的重复标签，如“再见<en>Bye”。
        text = re.sub(r"<spk\d+>|\[\d+(?:\.\d+)?ms\](?=<)", "", text, flags=re.I)
        matches = list(TAG.finditer(text))
        if not matches:
            if not codes and inherited and text.strip():
                return inherited, inherited, False
            continue
        route = [language(m[1]) for m in matches if m[2].strip()]
        if text[:matches[0].start()].strip():
            route.insert(0, inherited)
        if route and codes.issubset(route):
            return route[0], route[-1], None in route or len(set(route)) > 1
        return UNKNOWN
    if len(codes) == 1:
        code, = codes
        return code, code, False
    return UNKNOWN


def legacy_edges(row, stamps):
    """只有一一对应的旧版 output 才能按 index 补齐缺失的语种。"""
    segments = output_segments(row)
    indices = [stamp.get("index", i) for i, stamp in enumerate(stamps, 1) if isinstance(stamp, dict)]
    if (len(segments) != len(stamps) or any(type(i) is not int for i in indices)
            or sorted(indices) != list(range(1, len(stamps) + 1))):
        return {}
    previous = None
    edges = {}
    for i, segment in enumerate(segments, 1):
        edges[i] = edge_languages(segment, previous)
        previous = edges[i][1]
    return edges


def timed_parts(row):
    """返回实际标注区间及其首尾语种，不跨过未知片段拼出虚假的长间隔。"""
    stamps = row.get("timestamps")
    if not isinstance(stamps, list):
        return
    fallback = None
    for position, stamp in enumerate(stamps, 1):
        if not isinstance(stamp, dict):
            yield None
            continue
        bounds = interval(stamp)
        spans = stamp.get("spans")
        if isinstance(spans, list) and spans:
            children = [(interval(c), c) for c in spans if not isinstance(c, dict) or not blank_part(c)]
            if not children:
                continue
            if all(t and (not bounds or bounds[0] <= t[0] < t[1] <= bounds[1]) for t, _ in children):
                for t, child in children:
                    yield (*t, *edge_languages(child))
            elif bounds and all(isinstance(c, dict) and "start_ms" not in c and "end_ms" not in c
                                for _, c in children):
                # 老数据只有子段语种时，仍可用父段的起止时间衡量对外间隔。
                edges = [edge_languages(c) for _, c in children]
                first, last = edges[0][0], edges[-1][1]
                yield (*bounds, first, last, any(e != (first, first, False) for e in edges))
            elif bounds:
                # 部分子段时间缺失或越界时，不能跨过它们误算间隔。
                yield (*bounds, *UNKNOWN)
            else:
                yield None
            continue
        if blank_part(stamp):
            continue
        if not bounds:
            yield None
            continue
        edges = edge_languages(stamp)
        if edges == UNKNOWN and not part_languages(stamp):
            if fallback is None:
                fallback = legacy_edges(row, stamps)
            index = stamp.get("index", position)
            if type(index) is int:
                edges = fallback.get(index, UNKNOWN)
        yield (*bounds, *edges)


def switch_intervals(row):
    """筛选和裁剪共用原始毫秒边界。重叠插话不能让仍在说话的区间提前结束。"""
    parts = list(timed_parts(row))
    if not parts or None in parts:
        # 无法定位的区间可能落在任意间隙内。
        return [], True
    parts.sort(key=lambda part: part[0])
    gaps = []
    incomplete = False
    covered_until = 0
    previous = None
    for start, same_start in groupby(parts, key=lambda part: part[0]):
        simultaneous = list(same_start)
        onsets = {part[2] for part in simultaneous}
        first = next(iter(onsets)) if len(onsets) == 1 else None
        if first is None:
            incomplete = True
        if start >= covered_until and previous and first and previous != first:
            gaps.append((covered_until, start))
        for _, end, _, last, uncertain in simultaneous:
            incomplete |= uncertain
            if end > covered_until:
                covered_until, previous = end, last
            elif end == covered_until and previous != last:
                previous = None
                incomplete = True
    return gaps, incomplete


def switch_gaps(row):
    intervals, incomplete = switch_intervals(row)
    return [end - start for start, end in intervals], incomplete


def select_gap(row, counts, *, gap_ms):
    gaps, incomplete = switch_gaps(row)
    hits = sum(gap > gap_ms for gap in gaps)
    if hits:
        counts["long_switches"] += hits
        counts["source_pair"] += int(has_source_pair(row))
        return True
    counts["uncertain" if incomplete else "other"] += 1
    return False


def run(source, destination, workers=WORKERS, gap_ms=GAP_MS):
    if type(gap_ms) is not int or gap_ms < 0:
        raise ValueError("GAP_MS 应为非负整数毫秒")
    print(f"[条件] 相邻语种不同，下一段开始时间减去上一段结束时间 > {gap_ms} ms", flush=True)
    scanned, counts = filter_jsonl(source, destination, workers, partial(select_gap, gap_ms=gap_ms))
    print(f"[完成] 扫描 {scanned:,} 行，命中 {counts['selected']:,} 条录音，"
          f"共 {counts['long_switches']:,} 处超阈值换语种间隔")
    print(f"[未入选] 未超阈值或无换语种间隔 {counts['other']:,} 条，"
          f"标注不足以完整判断 {counts['uncertain']:,} 条，空行 {counts['blank']:,}")
    print(f"[来源] 入选录音中有 {counts['source_pair']:,} 条记录了至少两个不同的原音频地址")
    print(f"[输出] {destination}")
    return counts


if __name__ == "__main__":
    try:
        run(INPUT_JSONL, OUTPUT_JSONL)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"筛选失败，{exc}") from exc
