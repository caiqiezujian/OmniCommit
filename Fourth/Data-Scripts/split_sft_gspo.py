#!/usr/bin/env python3
"""在重铸、加噪前按原始录音划分 timestamped.jsonl，保留两份原始标注。"""
import argparse
from array import array
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory


def records(stream, digest):
    for line, raw in enumerate(stream, 1):
        digest.update(raw)
        if line == 1:
            raw = raw.removeprefix(b"\xef\xbb\xbf")
        if raw.strip():
            yield line, raw


def audio_keys(batch, root):
    result = []
    for line, raw in batch:
        try:
            audio = json.loads(raw)["audios"]
            if not (isinstance(audio, list) and len(audio) == 1 and
                    isinstance(audio[0], str) and audio[0].strip()):
                raise ValueError("audios 应恰好包含一个音频路径")
            # Resolve relative paths lexically without millions of network filesystem lookups.
            path = os.path.normcase(os.path.normpath(os.path.join(root, audio[0])))
            result.append(hashlib.blake2b(path.encode(), digest_size=16).digest())
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"原始时间戳第 {line} 行无法识别音频: {exc}") from exc
    return result


def ordered_keys(rows, root, workers):
    batches = iter(lambda: list(islice(rows, 64)), [])
    if workers == 1:
        for batch in batches:
            yield from audio_keys(batch, root)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for batch in batches:
            pending.append(pool.submit(audio_keys, batch, root))
            if len(pending) >= 2 * workers:
                yield from pending.popleft().result()
        while pending:
            yield from pending.popleft().result()


def select_groups(counts, target, seed):
    """Randomly reserve whole recordings. Never split repeated paths to fill a quota."""
    rng = random.Random(seed)
    selected = bytearray(len(counts))
    if not target:
        return selected
    if max(counts) == 1:
        for group in rng.sample(range(len(counts)), target):
            selected[group] = 1
        return selected

    order = array("I", range(len(counts)))
    rng.shuffle(order)
    remaining = target
    for group in order:
        if counts[group] <= remaining:
            selected[group] = 1
            remaining -= counts[group]
            if not remaining:
                return selected
    # Rare case with very few singleton WAVs. Find an exact subset by multiplicity
    # rather than splitting a recording. Binary bundles keep repeated sizes cheap.
    by_size = {}
    for group in order:
        if counts[group] <= target:
            by_size.setdefault(counts[group], array("I")).append(group)
    mask = (1 << (target + 1)) - 1
    reachable, steps = 1, []
    for size, groups in by_size.items():
        offset, n = 0, 1
        while offset < len(groups):
            take = min(n, len(groups) - offset)
            weight = take * size
            if weight <= target:
                steps.append((reachable, groups, offset, take, weight))
                reachable |= (reachable << weight) & mask
                if reachable >> target:
                    break
            offset += take
            n *= 2
        if reachable >> target:
            break
    if not reachable >> target:
        raise ValueError(f"相同音频路径不能分到两边，无法精确划出 {target} 行，请核对重复标注")
    selected = bytearray(len(counts))
    remaining = target
    for previous, groups, offset, take, weight in reversed(steps):
        if not (previous >> remaining) & 1:
            for group in groups[offset:offset + take]:
                selected[group] = 1
            remaining -= weight
    return selected


def split(source, output, *, seed=20261218, workers=32, audio_root=None):
    source = Path(source).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError(f"划分目录已存在，复用现有结果或选择新目录: {output}")
    if workers < 1:
        raise ValueError("workers 必须为正整数")
    root = Path(audio_root).resolve() if audio_root else source.parent
    ids, counts, group_ids = array("I"), array("I"), {}
    digest = hashlib.sha256()
    print(f"[扫描] {source}，{workers} 进程，随机种子 {seed}", flush=True)
    with source.open("rb") as stream:
        for key in ordered_keys(records(stream, digest), str(root), workers):
            group = group_ids.setdefault(key, len(counts))
            if group == len(counts):
                counts.append(0)
            counts[group] += 1
            ids.append(group)
            if len(ids) % 50000 == 0:
                print(f"[扫描] {len(ids):,} 条，独立音频路径 {len(counts):,}", flush=True)
    del group_ids
    total = len(ids)
    if not total:
        raise ValueError("没有非空时间戳记录")
    target = (total + 5) // 10
    selected = select_groups(counts, target, seed)
    print(f"[划分] 总计 {total:,} 条，GSPO {target:,} 条，SFT {total-target:,} 条", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".split-") as temp:
        stage = Path(temp) / "split"
        stage.mkdir()
        verify = hashlib.sha256()
        written = [0, 0]
        with source.open("rb") as stream, (stage / "sft.jsonl").open("wb") as sft, \
                (stage / "gspo.jsonl").open("wb") as gspo, \
                (stage / "sft.lines.txt").open("wb") as sft_lines, \
                (stage / "gspo.lines.txt").open("wb") as gspo_lines:
            for i, (line, raw) in enumerate(records(stream, verify)):
                if i >= total:
                    raise ValueError("划分过程中输入行数发生变化")
                side = selected[ids[i]]
                (sft, gspo)[side].write(raw.rstrip(b"\r\n") + b"\n")
                (sft_lines, gspo_lines)[side].write(f"{line}\n".encode("ascii"))
                written[side] += 1
                if (i+1) % 100000 == 0:
                    print(f"[写入] {i+1:,}/{total:,}", flush=True)
        if verify.digest() != digest.digest() or written != [total-target, target]:
            raise ValueError("输入文件变化或划分数量不符，未发布结果")
        report = dict(input=str(source), audio_root=str(root), input_sha256=digest.hexdigest(),
                      seed=seed, input_rows=total, sft_rows=written[0], gspo_rows=written[1],
                      unique_paths=len(counts), repeated_rows=total-len(counts),
                      gspo_paths=sum(selected), sft_paths=len(counts)-sum(selected))
        (stage / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
        stage.rename(output)
    print(f"[完成] {output / 'summary.json'}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, help="相对音频路径的根目录，默认是时间戳文件的原目录")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args(argv)
    try:
        split(args.source, args.output_dir, seed=args.seed, workers=args.workers, audio_root=args.audio_root)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
