#!/usr/bin/env python3
"""将已筛过间隔的多语录音按原音频地址数量拆成两份。只读 JSONL，不打开音频。"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from filter_multilingual import has_source_pair


# 直接运行 python3 -u Fourth/Data-Scripts/split_codeswitch_sources.py
INPUT_JSONL = Path("/data/yb/Code/OmniCommit/Fourth/datasets/1221/codeswitch_review/multilingual_gap_gt_1000ms.jsonl")
OUTPUT_DIR = INPUT_JSONL.parent / "source_split"
WORKERS = 32
PRINT_EVERY = 50_000
WITH_PAIR = "with_source_pair.jsonl"
WITHOUT_PAIR = "without_source_pair.jsonl"


def classify(first, lines):
    """沿用前两轮的来源判断。子进程只返回分类标记，不回传整批录音标注。"""
    flags = []
    for number, raw in enumerate(lines, first):
        if not raw.strip():
            flags.append(None)
            continue
        try:
            row = json.loads(raw.decode("utf-8"))
            if not isinstance(row, dict):
                raise ValueError("需要 JSON 对象")
        except ValueError as exc:
            raise ValueError(f"输入第 {number} 行解析失败，{exc}") from exc
        flags.append(has_source_pair(row))
    return flags


def ordered_batches(stream, workers):
    pending = deque()
    first = 1
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while lines := stream.readlines(1024 * 1024):
            if first == 1:
                lines[0] = lines[0].removeprefix(b"\xef\xbb\xbf")
            pending.append((lines, pool.submit(classify, first, lines)))
            first += len(lines)
            if len(pending) >= 2 * workers:
                batch, job = pending.popleft()
                yield batch, job.result()
        for batch, job in pending:
            yield batch, job.result()


def run(source, destination, workers=WORKERS):
    if destination.exists():
        raise FileExistsError(f"输出目录已存在，请更换 OUTPUT_DIR 以保留原结果。{destination}")
    print(f"[开始] {source}，{workers} 进程", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    total = paired = blank = 0
    with TemporaryDirectory(dir=destination.parent, prefix=".source-split-") as tmp:
        # 两份全部写完才一起发布，避免中途中断后留下半份结果。
        stage = Path(tmp) / "split"
        stage.mkdir()
        with source.open("rb") as stream, (stage / WITH_PAIR).open("wb") as yes, \
                (stage / WITHOUT_PAIR).open("wb") as no:
            for lines, flags in ordered_batches(stream, workers):
                for raw, pair in zip(lines, flags):
                    if pair is None:
                        blank += 1
                        continue
                    (yes if pair else no).write(raw.rstrip(b"\r\n") + b"\n")
                    paired += pair
                    total += 1
                    if total % PRINT_EVERY == 0:
                        print(f"[进度] 已拆分 {total:,} 条，至少两个地址 {paired:,} 条，"
                              f"不足两个地址 {total - paired:,} 条", flush=True)
        stage.rename(destination)
    print(f"[完成] 共 {total:,} 条，跳过空行 {blank:,} 行")
    print(f"[至少两个不同原音频地址] {paired:,} 条  {destination / WITH_PAIR}")
    print(f"[不足两个不同原音频地址] {total - paired:,} 条  {destination / WITHOUT_PAIR}")
    return paired, total - paired


if __name__ == "__main__":
    try:
        run(INPUT_JSONL, OUTPUT_DIR)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"拆分失败，{exc}") from exc
