"""Classify timestamped records in parallel without changing seeded sampling order."""
import codecs
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json
import os
from time import monotonic

from profile_monolingual_audio_names import assistant_languages

from .interleave_manifest import iter_records
from .interleave_plan import origin_key


def _candidate(raw, offset, languages, counts):
    try:
        row = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"输入清单在字节 {offset} 处包含无效 JSON") from exc

    try:
        codes = assistant_languages(row)
        if len(codes) != 1:
            counts["multi_or_untagged"] += 1
            return
        lang, = codes
        if lang not in languages:
            counts["unselected_language"] += 1
            return
        if row.get("synthesis"):
            counts["previously_synthesized"] += 1
            return
        audio = row.get("audios")
        if not isinstance(audio, list) or len(audio) != 1 or not isinstance(audio[0], str):
            raise ValueError("missing audio")
        if not audio[0].lower().endswith(".wav") or not origin_key(audio[0]):
            counts["unrecognized_name_or_non_wav"] += 1
            return
        if not isinstance(row.get("timestamps"), list) or not row["timestamps"]:
            raise ValueError("missing timestamps")
    except (ValueError, TypeError, KeyError, RecursionError):
        counts["invalid_candidate"] += 1
        return
    return lang


def _classify(records, languages):
    counts = Counter()
    candidates = []
    for offset, raw in records:
        counts["input_lines"] += 1
        lang = _candidate(raw, offset, languages, counts)
        if lang is not None:
            candidates.append((languages[lang], offset))
    return counts, candidates


def _jsonl_range(source, start, stop):
    # The worker owning a line's first physical byte reads that entire line.
    if start:
        source.seek(start - 1)
        if source.read(1) != b"\n":
            source.readline(stop - start)
    pos = source.tell()
    while pos < stop:
        line = source.readline()
        if not line:
            break
        skip = len(codecs.BOM_UTF8) if pos == 0 and line.startswith(codecs.BOM_UTF8) else 0
        raw = line[skip:].lstrip(b" \t\r\n")
        if raw:
            yield pos + len(line) - len(raw), raw
        pos += len(line)


def _read_range(path, start, stop, languages):
    with open(path, "rb") as source:
        return _classify(_jsonl_range(source, start, stop), languages)


def _parallel_batches(path, size, block_bytes, workers, languages):
    starts = iter(range(0, size, block_bytes))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def submit(start):
            return pool.submit(_read_range, path, start, min(size, start + block_bytes), languages)

        # Consume results in physical file order, with bounded work ahead even if
        # a later range completes first. Workers exchange offsets, never WAV or JSON bodies.
        waiting = deque(submit(start) for start in islice(starts, 2 * workers))
        while waiting:
            yield waiting.popleft().result()
            start = next(starts, None)
            if start is not None:
                waiting.append(submit(start))


def _serial_batches(source, fmt, languages):
    records = iter_records(source, fmt)
    while True:
        counts, candidates = _classify(islice(records, 4096), languages)
        if not counts:
            return
        yield counts, candidates


def scan(source, fmt, languages, capacity, rng, counts, workers=1, *, block_bytes=16 * 1024 * 1024):
    """Scan a seekable manifest, preserving the same reservoirs and RNG state for all worker counts."""
    if workers < 1 or block_bytes < 1 or capacity < 1:
        raise ValueError("扫描进程数、分块字节数和语种池容量必须为正数")
    pools = {lang: [] for lang in languages}
    languages = tuple(pools)
    ids = {lang: index for index, lang in enumerate(languages)}
    path = getattr(source, "name", None)
    size = 0
    if fmt == "jsonl" and workers > 1 and isinstance(path, (str, os.PathLike)):
        size = os.fstat(source.fileno()).st_size
    if size > block_bytes:
        workers = min(workers, (size + block_bytes - 1) // block_bytes)
        print(f"[扫描] JSONL 分块读取，{workers} 个进程", flush=True)
        batches = _parallel_batches(path, size, block_bytes, workers, ids)
    else:
        print(f"[扫描] {'JSON 数组' if fmt == 'array' else 'JSONL'} 顺序读取", flush=True)
        batches = _serial_batches(source, fmt, ids)

    seen = Counter()
    next_report = 100000
    started = monotonic()
    for stats, candidates in batches:
        counts.update(stats)
        for code, offset in candidates:
            lang = languages[code]
            seen[lang] += 1
            pool = pools[lang]
            if len(pool) < capacity:
                pool.append(offset)
            else:
                index = rng.randrange(seen[lang])
                if index < capacity:
                    pool[index] = offset
        if counts["input_lines"] >= next_report:
            rows = counts["input_lines"]
            rate = rows / max(monotonic() - started, 0.001)
            print(f"[扫描] {rows:,} 行，候选 {sum(seen.values()):,}，{rate:,.0f} 行/秒", flush=True)
            next_report = (rows // 100000 + 1) * 100000
    for pool in pools.values():
        rng.shuffle(pool)
    return pools, seen
