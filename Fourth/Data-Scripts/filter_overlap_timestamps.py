#!/usr/bin/env python3
"""从时间戳 JSONL 提取指定目录（含子目录）中 WAV 对应的全部原始记录。

python3 -u Data-Scripts/filter_overlap_timestamps.py timestamped.jsonl /data/overlap

相对路径以 JSONL 所在目录为准。仅检查文件和路径，不读取音频，不判断说话是否重叠。
输出与输入同目录。*.overlap.jsonl 为整条录音路径命中，*.overlap.candidates.jsonl
为仅同名或仅拼接来源命中，*.overlap.unmatched.txt 列出未命中整条录音的 WAV。
若混音改写了文件名且未保存原路径，请使用混音前的时间戳清单。
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from find_train_audio import wav_paths


BATCH_BYTES = 1024 * 1024
PRINT_EVERY = 50_000


def raise_walk_error(error):
    raise error


def index_wavs(folder):
    files = {}
    for base, _, names in os.walk(folder, onerror=raise_walk_error):
        for name in names:
            if not name.lower().endswith(".wav"):
                continue
            path = os.path.join(base, name)
            if os.path.isfile(path):
                files[os.path.normcase(path)] = path
                if len(files) % PRINT_EVERY == 0:
                    print(f"[目录] 已找到 {len(files):,} 个 WAV", flush=True)
    if not files:
        raise ValueError(f"目录及子目录中没有 WAV 文件 {folder}")
    return files


def references(row, base):
    if not isinstance(row, dict):
        raise ValueError("需要 JSON 对象")
    direct = set(wav_paths(row, base)) if row.get("audios") or row.get("audio") else set()
    # restore_bc_audio.prepare 保存的是同一条录音的混音路径。
    marker = row.get("_bc_audio")
    if isinstance(marker, dict) and marker.get("background_audio"):
        direct.update(wav_paths({"audio": marker["background_audio"]}, base))
    # 拼接素材的时间轴与成品不同。即使路径相同也只能作为单独的复核线索。
    clips = set()
    for field in ("synthesis", "original_synthesis"):
        meta = row.get(field)
        if isinstance(meta, dict) and isinstance(meta.get("clips"), list):
            for clip in meta["clips"]:
                if isinstance(clip, dict) and isinstance(clip.get("audio"), str) and clip["audio"]:
                    clips.update(wav_paths({"audio": clip["audio"]}, base))
    return direct, clips


def parse_batch(first, lines, base):
    result = []
    for number, raw in enumerate(lines, first):
        try:
            result.append(references(json.loads(raw), base) if raw.strip() else None)
        except (ValueError, RecursionError, OverflowError) as exc:
            raise ValueError(f"输入第 {number} 行解析失败，{exc}") from exc
    return result


def batches(source, workers):
    # WAV 索引只在主进程保存一份。子进程只回传路径，原行在主进程按顺序写出。
    pending = deque()
    first = 1
    with source.open("rb") as stream, ProcessPoolExecutor(workers) as pool:
        while lines := stream.readlines(BATCH_BYTES):
            if first == 1:
                lines[0] = lines[0].removeprefix(b"\xef\xbb\xbf")
            if workers == 1:
                yield lines, parse_batch(first, lines, source.parent)
            else:
                pending.append((lines, pool.submit(parse_batch, first, lines, source.parent)))
                if len(pending) >= 2 * workers:
                    block, job = pending.popleft()
                    yield block, job.result()
            first += len(lines)
        for block, job in pending:
            yield block, job.result()


def run(source, folder, workers=32):
    source, folder = Path(os.path.abspath(source)), Path(os.path.abspath(folder))
    if not source.is_file() or not folder.is_dir() or workers < 1:
        raise ValueError("需要时间戳 JSONL 文件、WAV 目录和正整数进程数")
    selected = source.with_suffix(".overlap.jsonl")
    candidates = source.with_suffix(".overlap.candidates.jsonl")
    unmatched = source.with_suffix(".overlap.unmatched.txt")
    outputs = (unmatched, candidates, selected)
    for path in outputs:
        if path.is_symlink() or (path.exists() and (not path.is_file() or path.samefile(source))):
            raise ValueError(f"输出路径与输入冲突或不可用 {path}")
    print(f"[目录] 递归查找 {folder}", flush=True)
    files = index_wavs(folder)
    names = {os.path.basename(key) for key in files}
    seen = set()
    counts = Counter(wavs=len(files))
    print(f"[开始] {source}，目录内 {len(files):,} 个 WAV，{workers} 进程", flush=True)
    before = source.stat()
    with TemporaryDirectory(dir=source.parent, prefix=".overlap-") as tmp:
        stage = Path(tmp)
        with (stage / selected.name).open("wb") as yes, (stage / candidates.name).open("wb") as maybe:
            for lines, refs in batches(source, workers):
                for raw, paths in zip(lines, refs):
                    if paths is None:
                        counts["blank"] += 1
                        continue
                    counts["rows"] += 1
                    direct, clips = paths
                    hits = [key for key in direct if key in files]
                    if hits:
                        seen.update(hits)
                        counts["matched"] += 1
                        yes.write(raw.rstrip(b"\r\n") + b"\n")
                    elif any(key in files for key in clips):
                        counts["clip_only"] += 1
                        maybe.write(raw.rstrip(b"\r\n") + b"\n")
                    elif any(os.path.basename(key) in names for key in direct):
                        counts["name_only"] += 1
                        maybe.write(raw.rstrip(b"\r\n") + b"\n")
                    elif not direct:
                        counts["no_wav"] += 1
                    if counts["rows"] % PRINT_EVERY == 0:
                        print(f"[进度] 扫描 {counts['rows']:,} 条，命中 {counts['matched']:,} 条，"
                              f"覆盖 {len(seen):,}/{len(files):,} 个 WAV", flush=True)
        after = source.stat()
        if not os.path.samestat(before, after) or (before.st_size, before.st_mtime_ns) != (
                after.st_size, after.st_mtime_ns):
            raise ValueError("扫描期间输入清单发生变化，请重新运行")
        counts["covered"] = len(seen)
        with (stage / unmatched.name).open("w", encoding="utf-8", newline="\n") as out:
            for key in sorted(files.keys() - seen):
                out.write(files[key] + "\n")
        for path in outputs:
            (stage / path.name).replace(path)
    print(f"[完成] 扫描 {counts['rows']:,} 条，空行 {counts['blank']:,}，"
          f"无 WAV 引用 {counts['no_wav']:,}，覆盖 {len(seen):,}/{len(files):,} 个 WAV")
    print(f"[命中] {counts['matched']:,} 条  {selected}")
    print(f"[候选] 仅拼接来源 {counts['clip_only']:,} 条，仅同名 {counts['name_only']:,} 条  {candidates}")
    print(f"[未命中] {len(files)-len(seen):,} 个 WAV  {unmatched}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("timestamps", type=Path, help="时间戳 JSONL 文件")
    parser.add_argument("folder", type=Path, help="overlap WAV 根目录")
    parser.add_argument("--workers", type=int, default=32, help="解析进程数，默认 32")
    args = parser.parse_args()
    try:
        run(args.timestamps, args.folder, args.workers)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
