#!/usr/bin/env python3
"""递归读取两个已确认无人声的目录，按文件名排除原始时间戳已有录音，生成全 WAIT 的 SFT JSONL。"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from itertools import islice
import json
import os
from pathlib import Path
import random
from stat import S_ISREG
import sys
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.chunk_refs import PREFIX
from fourth_asr.protocol import get_protocol
from fourth_asr.recast import build_sft_row, validate_chunk_ms


AUDIO_SUFFIXES = {".wav", ".wave", ".flac", ".ogg", ".oga", ".opus", ".mp3", ".aif", ".aiff", ".au", ".caf"}


def audio_dimensions(path):
    """Check that the training reader can seek and decode this file, bounded in memory."""
    with sf.SoundFile(str(path)) as audio:
        frames, rate = audio.frames, audio.samplerate
        if frames < 1 or rate < 1 or not audio.seekable():
            raise ValueError("expected nonempty, seekable audio")
        decoded = 0
        for block in audio.blocks(blocksize=65536, dtype="float32", always_2d=True):
            if not np.isfinite(block).all():
                raise ValueError("non-finite audio samples")
            decoded += len(block)
        if decoded != frames:
            raise ValueError(f"decoded {decoded} frames, header declares {frames}")
    return frames, rate


def ordered_map(pool, workers, func, items):
    """Keep queued JSONL bytes and completed training rows bounded on large datasets."""
    if pool is None:
        yield from map(func, items)
        return
    pending = deque()
    for item in items:
        pending.append(pool.submit(func, item))
        if len(pending) >= 2 * workers:
            yield pending.popleft().result()
    for future in pending:
        yield future.result()


def timestamp_names(batch):
    names = set()
    rows = 0
    for line, raw in batch:
        if not raw.strip():
            continue
        try:
            paths = json.loads(raw)["audios"]
            if not isinstance(paths, list) or not paths:
                raise ValueError("audios 应为非空路径列表")
            for path in paths:
                if not isinstance(path, str) or not path.strip() or path.startswith(PREFIX):
                    raise ValueError("请使用原始 timestamped.jsonl 中的音频路径")
                # The timestamp host and the training host can use different separators.
                name = path.replace("\\", "/").rsplit("/", 1)[-1]
                if name in ("", ".", ".."):
                    raise ValueError("音频路径缺少文件名")
                names.add(name)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"原始时间戳第 {line} 行无法读取 audios: {exc}") from exc
        rows += 1
    return rows, names


def exclude_timestamped(groups, timestamps, pool, workers):
    # Keep only the two-directory inventory in memory. Never open the labelled WAVs.
    rows = excluded = 0
    with timestamps.open("rb") as stream:
        source = enumerate(stream, 1)
        batches = iter(lambda: list(islice(source, 64)), [])
        for n, names in ordered_map(pool, workers, timestamp_names, batches):
            for name in names:
                excluded += len(groups.pop(name, ()))
            rows += n
            if rows // 100000 != (rows - n) // 100000:
                print(f"[时间戳] 已读 {rows:,} 行，已排除 {excluded:,} 个文件", flush=True)
    if not rows:
        raise ValueError("原始时间戳没有有效行，请核对输入文件")
    print(f"[排重] 原始时间戳 {rows:,} 行，排除 {excluded:,} 个文件，剩余 {len(groups):,} 个文件名", flush=True)


def prepare_recording(candidates, *, chunk_ms, number_format):
    """Prefer the first decodable copy, even if an earlier same-name file is broken."""
    errors = []
    for candidate in candidates:
        try:
            path = candidate.resolve(strict=True)
            stat = path.stat()
            if not S_ISREG(stat.st_mode):
                raise ValueError("expected a regular audio file")
            frames, rate = audio_dimensions(path)
            row = build_sft_row([], path, frames, rate, chunk_ms, number_format,
                                protocol=get_protocol("speaker"), silence_only=True)
            identity = (stat.st_dev, stat.st_ino) if stat.st_ino else path
            line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            return identity, line, len(row["audios"]), frames / rate, errors
        except (ValueError, OSError, RuntimeError) as exc:
            errors.append(f"{candidate}: {exc}")
    return None, None, 0, 0, errors


def write_dataset(groups, output, chunk_ms, number_format, *, pool=None, workers=1, count=None):
    """Only the old single-directory sampling command also publishes token inventories."""
    output_dir = output.parent
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    prepare = partial(prepare_recording, chunk_ms=chunk_ms, number_format=number_format)

    seen = set()
    kept = rejected = audio_turns = aliases = 0
    seconds = 0.0
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir, prefix=".silence-sft-") as staging:
        dataset = Path(staging) / "dataset"
        with dataset.open("w", encoding="utf-8", newline="\n") as writer:
            for identity, line, turns, duration, errors in ordered_map(pool, workers, prepare, groups):
                for error in errors:
                    rejected += 1
                    if rejected <= 10:
                        print(f"[跳过] {error}", file=sys.stderr)
                if line is None:
                    continue
                if identity in seen:
                    aliases += 1
                    continue
                seen.add(identity)
                writer.write(line)
                kept += 1
                audio_turns += turns
                seconds += duration
                if kept % 500 == 0:
                    print(f"[构建] 已写入 {kept:,} 条，音频 {seconds:,.1f} 秒", flush=True)
                if kept == count:
                    break
        if kept == 0:
            raise ValueError(f"No usable audio recordings after exclusions ({rejected} invalid)")

        if count is not None:
            protocol = get_protocol("speaker")
            inventory = ("\n".join(protocol.tokens) + "\n").encode("utf-8")
            for destination in (output_dir / "token.txt", Path(str(output) + ".tokens.txt")):
                pending = Path(staging) / destination.name
                pending.write_bytes(inventory)
                try:
                    os.link(pending, destination)
                except FileExistsError:
                    if destination.read_text(encoding="utf-8-sig").splitlines() != list(protocol.tokens):
                        raise ValueError(f"Existing token inventory differs from Fourth speaker protocol: {destination}")
        os.link(dataset, output)
    print(f"[完成] {kept:,} 条，{seconds:,.2f} 秒，{audio_turns:,} 个音频 WAIT，{kept:,} 个结束 WAIT，"
          f"跳过 {rejected:,} 个无效文件、{aliases:,} 个重复链接 | {output}", flush=True)
    return output


def generate(folder, output_dir, count, seed, chunk_ms, number_format):
    """Legacy single-directory sampling with the original seeded ordering."""
    validate_chunk_ms(chunk_ms)
    if count < 1 or not folder.is_dir():
        raise ValueError("provide an existing audio directory and a positive --count")
    candidates = [Path(root) / name for root, _, files in os.walk(folder)
                  for name in files if Path(name).suffix.lower() in AUDIO_SUFFIXES]
    candidates.sort(key=Path.as_posix)
    random.Random(seed).shuffle(candidates)
    print(f"[silence] {len(candidates)} candidate files under {folder} | limit {count} | seed {seed}", flush=True)
    return write_dataset(((p,) for p in candidates), output_dir / f"train.{chunk_ms}ms.jsonl",
                         chunk_ms, number_format, count=count)


def walk_error(exc):
    raise exc


def generate_all(folders, timestamps, output, *, workers=1, chunk_ms=1000, number_format="normalized"):
    validate_chunk_ms(chunk_ms)
    if len(folders) != 2 or not all(p.is_dir() for p in folders):
        raise ValueError("请提供两个存在的静音音频目录")
    if not timestamps.is_file():
        raise ValueError(f"找不到原始时间戳文件: {timestamps}")
    if output.exists():
        raise FileExistsError(f"输出文件已存在，未覆盖: {output}")
    if workers < 1:
        raise ValueError("--workers 必须为正整数")

    groups = {}
    total = 0
    for folder in folders:
        scanned = 0
        for root, dirs, files in os.walk(folder, onerror=walk_error):
            dirs.sort()
            for name in sorted(files):
                # Let the training decoder identify audio, including uncommon suffixes.
                groups.setdefault(name, []).append(Path(root) / name)
                scanned += 1
        print(f"[扫描] {folder} 共 {scanned:,} 个文件", flush=True)
        total += scanned
    if not total:
        raise ValueError("两个输入目录中都没有文件")
    print(f"[扫描] 按完整文件名合并 {total - len(groups):,} 个同名项，使用 {workers} 个进程", flush=True)
    with (ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()) as pool:
        exclude_timestamped(groups, timestamps, pool, workers)
        if not groups:
            raise ValueError("全部文件都已在原始时间戳中，未生成空训练集")
        return write_dataset(groups.values(), output, chunk_ms, number_format, pool=pool, workers=workers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_dir", nargs="+", type=Path, help="两个已筛选的无人声目录，递归读取全部子目录")
    parser.add_argument("--timestamps", type=Path, help="划分前的原始 timestamped.jsonl，匹配 audios 内的文件名")
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--output", type=Path, help="双目录全量构建，仅写入这一个 JSONL 文件")
    dest.add_argument("--output-dir", type=Path, help="旧版单目录抽样输出目录，附带 token 文件")
    parser.add_argument("--workers", type=int, default=32, help="双目录全量构建的 CPU 进程数，默认 32")
    parser.add_argument("--count", type=int, help="仅旧版单目录抽样使用，默认 3000")
    parser.add_argument("--seed", type=int, help="仅旧版单目录抽样使用，默认 42")
    parser.add_argument("--chunk-ms", type=int, default=1000)
    parser.add_argument("--number-format", choices=("normalized", "verbatim"), default="normalized")
    args = parser.parse_args(argv)
    try:
        if args.output is not None:
            if len(args.audio_dir) != 2 or args.timestamps is None:
                parser.error("全量构建需要两个音频目录、--timestamps 和 --output")
            if args.count is not None or args.seed is not None:
                parser.error("全量构建不抽样，请去掉 --count 和 --seed")
            generate_all(args.audio_dir, args.timestamps, args.output, workers=args.workers,
                         chunk_ms=args.chunk_ms, number_format=args.number_format)
        else:
            if len(args.audio_dir) != 1 or args.timestamps is not None:
                parser.error("双目录全量构建请使用 --output 指定一个 JSONL 文件")
            generate(args.audio_dir[0], args.output_dir, 3000 if args.count is None else args.count,
                     42 if args.seed is None else args.seed, args.chunk_ms, args.number_format)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"[silence] {exc}\n")


if __name__ == "__main__":
    main()
