#!/usr/bin/env python3
"""查询 train.jsonl 引用的指定目录及任意层子目录中的 WAV。只读，不加载音频。

python3 -u Data-Scripts/find_train_audio.py /data/train.jsonl /data/录音目录

按完整路径匹配，相对路径以 JSONL 所在目录为准。标准输出只打印命中行和路径，
进度、缺失文件和汇总写入标准错误。退出码 0 表示扫描完成，1 表示存在无法解析的行。
"""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.chunk_refs import PREFIX, decode_chunk_ref

BLOCK = 8 * 1024 * 1024


def wav_paths(row, base):
    if not isinstance(row, dict):
        raise ValueError("需要 JSON 对象")
    refs = row.get("audios")
    if not refs:
        recast = row.get("recast")
        refs = row.get("audio") or (recast.get("source_audio") if isinstance(recast, dict) else None)
    if isinstance(refs, str):
        refs = [refs]
    if not isinstance(refs, list) or not refs:
        raise ValueError("缺少音频引用")
    # 一条录音可能对应几十个虚拟分块，同一行的同一文件只打印一次。
    paths = {}
    for ref in refs:
        if not isinstance(ref, str) or not ref or "\0" in ref:
            raise ValueError("音频引用不是有效路径")
        path = decode_chunk_ref(ref)["path"] if ref.startswith(PREFIX) else ref
        if path.lower().endswith(".wav"):
            paths[path] = None
    result = {}
    for path in paths:
        full = os.path.abspath(os.path.join(base, path))
        result.setdefault(os.path.normcase(full), full)
    return result


def scan_block(train, prefix, start, stop):
    lines = rows = errors = 0
    matches, examples = [], []
    with train.open("rb") as stream:
        if start:
            stream.seek(start - 1)
            stream.readline()
        while stream.tell() < stop:
            raw = stream.readline()
            if not raw:
                break
            lines += 1
            if not raw.strip():
                continue
            rows += 1
            try:
                paths = wav_paths(json.loads(raw), train.parent)
            except (ValueError, RecursionError, OverflowError) as exc:
                errors += 1
                if len(examples) < 5:
                    examples.append((lines, str(exc)))
                continue
            # 带分隔符的目录前缀覆盖任意深度，并排除 audio_old 之类的同名前缀。
            for key, path in paths.items():
                if key.startswith(prefix):
                    matches.append((lines, key, path, os.path.isfile(path)))
    return lines, rows, matches, errors, examples


def scan(train, prefix, size):
    workers = min(32, os.cpu_count() or 1, (size + BLOCK - 1) // BLOCK)
    if workers <= 1:
        yield scan_block(train, prefix, 0, size)
        return
    # 子进程只读取各自负责的字节区间，按原顺序汇总才能得到真实的物理行号。
    pending = deque()
    with ProcessPoolExecutor(workers) as pool:
        for start in range(0, size, BLOCK):
            pending.append(pool.submit(scan_block, train, prefix, start, min(start + BLOCK, size)))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def run(train, folder):
    train, folder = train.absolute(), folder.absolute()
    if not train.is_file() or not folder.is_dir():
        raise ValueError("第一个参数须为训练文件，第二个参数须为音频目录")
    prefix = os.path.join(os.path.normcase(os.path.abspath(folder)), "")
    lines = rows = hits = missing = errors = 0
    seen = set()
    size = train.stat().st_size
    print(f"[开始] {train}，查找 {folder} 及全部子目录", file=sys.stderr, flush=True)
    for count, valid, matches, bad, examples in scan(train, prefix, size):
        last = None
        for local, key, path, exists in matches:
            number = lines + local
            if not exists:
                missing += 1
                print(f"[路径命中但文件不可用] 第 {number} 行\t{path}", file=sys.stderr)
                continue
            if number != last:
                hits += 1
                last = number
            seen.add(key)
            print(f"第 {number} 行\t{path}")
        if matches:
            sys.stdout.flush()
        for local, reason in examples[:max(0, 5 - errors)]:
            print(f"[异常] 第 {lines+local} 行，{reason}", file=sys.stderr)
        lines += count
        errors += bad
        rows += valid
        if rows // 50000 != (rows - valid) // 50000:
            print(f"[进度] 已扫描 {rows:,} 条，命中 {hits:,} 条", file=sys.stderr, flush=True)
    print(f"[汇总] 扫描 {rows:,} 条，命中 {hits:,} 条，去重后 {len(seen):,} 个 WAV，"
          f"文件不可用 {missing:,} 条引用，解析异常 {errors:,} 条", file=sys.stderr)
    return int(errors > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("train", type=Path, help="训练 JSONL")
    parser.add_argument("folder", type=Path, help="要查找的音频根目录")
    args = parser.parse_args()
    try:
        return run(args.train, args.folder)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
