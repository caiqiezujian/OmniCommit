#!/usr/bin/env python3
"""Recursively count HTTP audio uploads in event(s).jsonl and write one SVG."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys


LOG_NAMES = {"event.jsonl", "events.jsonl"}


def packet_seconds(row):
    """Return seconds for one received packet, independently of ASR turns or replies."""
    if not isinstance(row, dict):
        return None
    if row.get("事件") == "收包":
        span = row.get("录音区间_s")
        if not isinstance(span, list) or len(span) != 2:
            return None
        start, end = span
        rate = 1
    elif row.get("event") == "packet_audio":
        # Older debug journals store the original packet boundaries in PCM samples.
        start, end, rate = (row.get(key) for key in ("start_sample", "end_sample", "sample_rate"))
    else:
        return None
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in (start, end, rate)):
        return None
    if start < 0 or end <= start or rate <= 0:
        return None
    seconds = (end - start) / rate
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def length_bin(seconds):
    # The journal subtracts two recording-clock values. Allow float noise well
    # below one 16 kHz sample, without turning e.g. 1.999 s into a 2 s packet.
    nearest = round(seconds)
    if 1 <= nearest <= 8 and abs(seconds - nearest) < 1e-7:
        return f"{nearest} s"
    if seconds > 8:
        return "> 8 s"
    low = int(seconds)
    return f"({low}, {low + 1}) s"


def scan(root):
    counts = Counter()
    stats = Counter()

    def record_io_error(_error):
        stats["io_errors"] += 1

    for directory, _, names in os.walk(root, onerror=record_io_error):
        for name in names:
            if name.lower() not in LOG_NAMES:
                continue
            stats["files"] += 1
            try:
                with (Path(directory) / name).open("rb") as stream:
                    for line in stream:
                        try:
                            row = json.loads(line)
                            seconds = packet_seconds(row)
                        except (ValueError, OverflowError, RecursionError):
                            stats["invalid_lines"] += 1
                            continue
                        if seconds is not None:
                            counts[length_bin(seconds)] += 1
                        elif isinstance(row, dict) and (
                            row.get("事件") == "收包" or row.get("event") == "packet_audio"
                        ):
                            stats["invalid_packets"] += 1
            except OSError as exc:
                record_io_error(exc)
    return counts, stats


def render_chart(counts, stats):
    total = sum(counts.values())
    labels = []
    for second in range(1, 9):
        partial = f"({second - 1}, {second}) s"
        if counts[partial]:
            labels.append(partial)
        labels.append(f"{second} s")
    if counts["> 8 s"]:
        labels.append("> 8 s")

    height = 160 + 42 * len(labels) if total else 200
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{height}" viewBox="0 0 900 {height}">',
        '<title>HTTP 上传音频包时长分布</title>',
        '<style>text{font:16px "Noto Sans CJK SC","Microsoft YaHei",sans-serif;fill:#182e42}'
        '.title{font-size:26px;font-weight:bold}.muted{font-size:14px;fill:#50677a}</style>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text class="title" x="28" y="42">HTTP 上传音频包时长分布</text>',
        f'<text x="28" y="73">有效音频包 {total:,} 个 · 匹配日志 {stats["files"]:,} 份</text>',
    ]
    if total:
        maximum = max(counts.values())
        svg.extend(['<text class="muted" x="28" y="110">时长</text>',
                    '<text class="muted" x="715" y="110">包数（占比）</text>'])
        for index, label in enumerate(labels):
            count = counts[label]
            y = 137 + index * 42
            width = 565 * count / maximum
            svg.append(f'<text x="28" y="{y + 5}">{label}</text>')
            svg.append(f'<rect x="125" y="{y - 12}" width="{width:.3f}" height="22" fill="#207491"/>')
            svg.append(f'<text x="715" y="{y + 5}">{count:,}（{100 * count / total:.2f}%）</text>')
    else:
        svg.append('<text x="28" y="122">没有找到包含有效音频时长的收包记录。</text>')
    skipped = stats["invalid_lines"] + stats["invalid_packets"]
    svg.append(f'<text class="muted" x="28" y="{height - 17}">跳过无效记录 {skipped:,} 条 · '
               f'文件或目录读取异常 {stats["io_errors"]:,} 次</text>')
    return "\n".join([*svg, "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path, help="http-debug 根目录")
    parser.add_argument("--output", type=Path, default=Path("http_packet_duration_distribution.svg"),
                        help="输出 SVG 路径，默认写到当前目录")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".svg":
        parser.error("--output 需要使用 .svg 扩展名")
    counts, stats = scan(args.log_dir)
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(render_chart(counts, stats), encoding="utf-8")
    except OSError as exc:
        print(f"无法写入分布图：{exc}", file=sys.stderr)
        return 1
    print(f"已生成 {args.output}（{stats['files']} 份日志，{sum(counts.values())} 个有效音频包）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
