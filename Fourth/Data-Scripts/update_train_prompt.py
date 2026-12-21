#!/usr/bin/env python3
"""将 train.jsonl 中所有非最新版的首条 system 指令原地更新，默认 32 进程。

python3 -u Data-Scripts/update_train_prompt.py datasets/1221/sft_full/train.jsonl

不读取音频。全是新版时不重写文件。有改动时需在同一文件系统留出一份新文件的空间。
"""
import argparse
from codecs import BOM_UTF8
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import islice
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from replace_sft_prompt import FOCUSED_SPEAKER_DIGITS, publish_in_place, row_hash, verify_inputs


PROMPT = json.dumps(FOCUSED_SPEAKER_DIGITS, ensure_ascii=False).encode("utf-8")
BLOCK = 8 * 1024 * 1024
DECODER = json.JSONDecoder()


def skip_space(text, pos):
    while text[pos] in " \t\r\n":
        pos += 1
    return pos


def field_start(text, start, name):
    """在指定 JSON 对象内定位字段，跳过同名嵌套字段和字符串中的伪键名。"""
    pos = skip_space(text, start) + 1
    while True:
        key, end = DECODER.raw_decode(text, skip_space(text, pos))
        pos = skip_space(text, skip_space(text, end) + 1)
        if key == name:
            return pos
        _, end = DECODER.raw_decode(text, pos)
        pos = skip_space(text, end) + 1


def prompt_span(raw):
    """只定位 JSON 字符串本身，保留数字原写法、缩进、转义和换行。"""
    text = raw.decode("utf-8")
    row = json.loads(text)
    messages = row.get("messages") if isinstance(row, dict) else None
    first = messages[0] if isinstance(messages, list) and messages else None
    if not isinstance(first, dict) or first.get("role") != "system" or not isinstance(first.get("content"), str):
        raise ValueError("需要 messages[0] 为含字符串 content 的 system 消息")
    if first["content"] == FOCUSED_SPEAKER_DIGITS:
        return None
    start = field_start(text, 0, "messages")
    pos = field_start(text, start + 1, "content")
    value, end = DECODER.raw_decode(text, pos)
    if value != first["content"]:
        raise ValueError("system 指令存在歧义，请检查重复键")
    begin = len(text[:pos].encode("utf-8"))
    return begin, begin + len(text[pos:end].encode("utf-8"))


def scan_block(source, start, stop, indexed):
    # 每行归属行首所在的块。子进程只返回字节位置和可选校验值，不传送整行音频引用。
    edits, hashes = [], []
    lines = rows = 0
    with source.open("rb", buffering=256 * 1024) as stream:
        if start:
            stream.seek(start - 1)
            stream.readline()
        offset = stream.tell()
        while offset < stop:
            raw = stream.readline()
            if not raw:
                break
            lines += 1
            prefix = len(BOM_UTF8) if offset == 0 and raw.startswith(BOM_UTF8) else 0
            try:
                if raw[prefix:].isspace() or len(raw) == prefix:
                    if indexed:
                        raise ValueError("空行无法对齐 turns.jsonl")
                    offset += len(raw)
                    continue
                span = prompt_span(raw[prefix:])
            except (ValueError, RecursionError, IndexError) as exc:
                return lines, rows, edits, hashes, str(exc)
            rows += 1
            updated = None
            if span is not None:
                a, b = prefix + span[0], prefix + span[1]
                edits.append((offset + a, offset + b))
                if indexed:
                    updated = row_hash(raw[:a] + PROMPT + raw[b:])
            if indexed:
                hashes.append((row_hash(raw), updated))
            offset += len(raw)
    return lines, rows, edits, hashes, None


def blocks(source, size, workers, indexed):
    starts = iter(range(0, size, BLOCK))
    if workers == 1 or size <= BLOCK:
        for start in starts:
            yield scan_block(source, start, start + BLOCK, indexed)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def submit(start):
            return pool.submit(scan_block, source, start, start + BLOCK, indexed)

        pending = deque(submit(start) for start in islice(starts, workers * 2))
        while pending:
            yield pending.popleft().result()
            start = next(starts, None)
            if start is not None:
                pending.append(submit(start))


def copy_until(src, dst, end):
    remaining = end - src.tell()
    while remaining > 0:
        buf = src.read(min(remaining, BLOCK))
        if not buf:
            raise ValueError("读取时输入文件变短")
        dst.write(buf)
        remaining -= len(buf)


def sync_hashes(src, dst, hashes, first_line):
    writing = dst.tell() != 0
    for number, (previous, updated) in enumerate(hashes, first_line):
        raw = src.readline()
        try:
            entry = json.loads(raw) if raw else None
        except ValueError as exc:
            raise ValueError(f"turns.jsonl 第 {number} 行无效，{exc}") from exc
        if not isinstance(entry, dict) or entry.get("train_sha256") != previous:
            raise ValueError(f"第 {number} 行和 turns.jsonl 不匹配。若为独立拼接的训练集，可加 --no-turns")
        if updated:
            if not writing:
                # 首次发现修改才复制之前的索引。全是新版时不写入任何数据。
                end = src.tell()
                src.seek(0)
                copy_until(src, dst, end - len(raw))
                src.seek(end)
                writing = True
            if raw.count(previous.encode()) == 1:
                raw = raw.replace(previous.encode(), updated.encode(), 1)
            else:
                entry["train_sha256"] = updated
                raw = json.dumps(entry, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
        if writing:
            dst.write(raw)


def update(source, workers=32, sync_turns=True):
    source = source.resolve(strict=True)
    index = source.with_name("turns.jsonl")
    if source == index:
        raise ValueError("请指定训练 JSONL 文件")
    indexed = sync_turns and index.is_file()
    inputs = {p: p.stat() for p in ([source, index] if indexed else [source])}
    size = inputs[source].st_size
    began = last = monotonic()
    lines = rows = changed = 0
    print(f"[开始] {source}，{size / 2**30:.2f} GiB，最多 {workers} 进程，同步索引 {indexed}", flush=True)
    with TemporaryDirectory(prefix=".train-prompt-", dir=source.parent) as temp:
        pending, paired = Path(temp) / "train", Path(temp) / "turns"
        with source.open("rb", buffering=BLOCK) as src, pending.open("wb", buffering=BLOCK) as dst, \
                (index.open("rb") if indexed else nullcontext()) as meta, \
                (paired.open("wb") if indexed else nullcontext()) as updated:
            for part, result in enumerate(blocks(source, size, workers, indexed), 1):
                count, valid, edits, hashes, error = result
                if error is not None:
                    raise ValueError(f"第 {lines + count} 行，{error}")
                if indexed:
                    sync_hashes(meta, updated, hashes, lines + 1)
                for a, b in edits:
                    copy_until(src, dst, a)
                    dst.write(PROMPT)
                    src.seek(b)
                lines += count
                rows += valid
                changed += len(edits)
                if changed:
                    # 及时写出已检查的连续区间，避免稀疏更新时把绝大多数复制推迟至最后。
                    copy_until(src, dst, min(size, part * BLOCK))
                now = monotonic()
                if now - last >= 5:
                    print(f"[进度] 已读 {rows:,} 条，需更新 {changed:,} 条，{rows/(now-began):,.0f} 条/秒", flush=True)
                    last = now
            if not rows:
                raise ValueError("没有训练行")
            if indexed and meta.readline():
                raise ValueError("turns.jsonl 比训练集多行，若为独立拼接的训练集，可加 --no-turns")
        verify_inputs(inputs)
        if changed:
            publish_in_place(source, pending, index if indexed else None, paired)
    print(f"[完成] 共 {rows:,} 条，原地更新 {changed:,} 条，已是最新 {rows-changed:,} 条，"
          f"耗时 {monotonic()-began:.1f} 秒", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("train", type=Path)
    parser.add_argument("--workers", type=int, default=32, help="最大扫描进程数，默认 32")
    parser.add_argument("--no-turns", action="store_true", help="仅用于同目录索引与本训练集无关的情况，保留该索引原样")
    args = parser.parse_args()
    if args.workers < 1 or (sys.platform == "win32" and args.workers > 61):
        parser.error("--workers 必须为正整数，Windows 上最多 61")
    try:
        update(args.train, args.workers, not args.no_turns)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"更新失败，未发布新训练文件。{exc}\n")


if __name__ == "__main__":
    main()
