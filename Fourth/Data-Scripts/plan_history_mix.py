#!/usr/bin/env python3
"""从 recast_1s.py 的结果规划互斥的 Token、整句、段落干预，按原始时间戳行数定配额。"""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
from itertools import islice, zip_longest
import json
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.protocol import DIRECT, SPK_CHANGE, WAIT
from fourth_asr.history_intervention import V3_TURN_LIMITS
from translate_vllm import NAMES, dump

MODES = ("token", "sentence", "paragraph")
SPLITS = 16
DEFAULT_PERCENT = (3, 5, 7)
# A comma never ends a sentence. Ignore decimal points and runs of punctuation.
TERMINATOR = re.compile(r'(?:[。！？!?…]+|(?<!\d)\.+|\.+(?!\d))[\s”’」』》）)\]"\']*')
ALIASES = {"ara": "ar", "arb": "ar", "tha": "th", "zho": "zh", "cmn": "zh", "eng": "en",
           "jpn": "ja", "kor": "ko", "rus": "ru", "fra": "fr", "deu": "de", "spa": "es",
           "por": "pt", "ita": "it"}


def language(tag):
    code = tag.lower().split("-")[0] if tag else None
    return ALIASES.get(code, code)


def quota(rows, percentages):
    if len(percentages) != 3 or any(type(p) is not int or p < 0 for p in percentages) or not 0 < sum(percentages) <= 100:
        raise ValueError("三项百分比需为非负整数，合计应在 1 到 100 之间")
    result = [rows * p // 100 for p in percentages]
    total = (rows * sum(percentages) + 50) // 100
    for i in sorted(range(3), key=lambda i: -(rows * percentages[i] % 100))[:total-sum(result)]:
        result[i] += 1
    return result


def target_language(source, rng):
    if source in ("zh", "en"):
        pair = ("en" if source == "zh" else "zh", "ru")
        others = ("fr", "de", "ja")
    else:
        pair = ("zh", "en")
        others = tuple(x for x in ("ja", "ko", "ru", "th", "ar", "es", "pt") if x != source)
    n = rng.randrange(100)
    return pair[n // 45] if n < 90 else rng.choice(others)


def candidates(row, index):
    """Return inclusive intervals of DIRECT indices. WAITs never become translation jobs."""
    if ("history_intervention" in row or len(row["audios"]) != len(index["turn_languages"])
            or row["recast"]["chunk_ms"] != 1000):
        raise ValueError("需要原始 1 秒训练行及其对应的 turns.jsonl")
    direct = []
    choices = [[], [], []]
    languages = {language(tag) for tag in index["languages"]}
    if languages & {"ar", "th"}:
        return direct, choices
    for turn, lang in enumerate(index["turn_languages"], 1):
        lang = language(lang)
        content = row["messages"][2 * turn]["content"]
        if content == WAIT:
            continue
        if not content.startswith(DIRECT):
            raise ValueError(f"第 {turn} 轮动作不合法")
        body = content[len(DIRECT):]
        # Every change, including a delayed or mid-turn language onset, is a barrier.
        valid = (lang in NAMES and lang in languages and SPK_CHANGE not in body
                 and "<" not in body and ">" not in body and any(c.isalpha() for c in body))
        if direct and direct[-1][1] and direct[-1][1] != lang:
            valid = False
        direct.append((turn, lang, body, valid))
    start, completed = 0, []
    for i, (_, lang, body, valid) in enumerate(direct):
        marks = list(TERMINATOR.finditer(body))
        ends = bool(marks and marks[-1].end() == len(body))
        if not valid:
            start = i + 1 if ends else None
            completed.clear()
            continue
        recoverable = i + 1 < len(direct) and direct[i+1][3] and direct[i+1][1] == lang
        if recoverable and sum(c.isalpha() for c in body) >= 2:
            choices[0].append((i, i))
        if not marks:
            continue
        # Never cut a reply in half. A sentence straddling an unsafe turn is skipped.
        if start is not None and ends and len(marks) == 1 and i - start < V3_TURN_LIMITS["sentence"][1]:
            completed.append(start)
            if recoverable:
                choices[1].append((start, i))
                # Prefer long consecutive runs for the paragraph condition.
                left = next((a for a in completed[:-1] if i - a < V3_TURN_LIMITS["paragraph"][1]), None)
                if left is not None:
                    choices[2].append((left, i))
        else:
            completed.clear()
        start = i + 1 if ends else None
    return direct, choices


def inspect_batch(batch):
    result = []
    for number, raw, meta, selection, seed in batch:
        try:
            index, row = json.loads(meta), json.loads(raw)
            if hashlib.sha256(raw.rstrip(b"\r\n")).hexdigest() != index["train_sha256"]:
                raise ValueError("训练行和 turns.jsonl 校验不符")
            line = index["timestamp_line"]
            direct, choices = candidates(row, index)
            if selection == 0:
                result.append((line, sum(1 << i for i, group in enumerate(choices) if group)))
                continue
            rng = random.Random(f"{seed}:{line}")
            pool = choices[selection-1]
            if selection == 3:
                longest = max(b - a for a, b in pool)
                pool = [(a, b) for a, b in pool if b - a == longest]
            a, b = rng.choice(pool)
            lang = direct[a][1]
            result.append(dict(version=3, mode=MODES[selection-1], train_line=number,
                               timestamp_line=line, train_sha256=index["train_sha256"],
                               source_audio=row["recast"]["source_audio"],
                               languages=sorted({language(tag) for tag in index["languages"]}),
                               source_lang=lang, target_lang=target_language(lang, rng),
                               translation_turns=[t[0] for t in direct[a:b+1]], texts=[t[2] for t in direct[a:b+1]],
                               speaker_change_turns=[], recovery_turn=direct[b+1][0], recovery_text=direct[b+1][2]))
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"训练第 {number} 行: {exc}") from exc
    return result


def scan(paths, hashes, pool, workers, selections=None, seed=0):
    """Stream both files twice, keeping just one eligibility byte per recording."""
    def inputs():
        with paths[0].open("rb") as data, paths[1].open("rb") as meta:
            for n, (raw, index) in enumerate(zip_longest(data, meta), 1):
                if raw is None or index is None or (selections is not None and n > len(selections)):
                    raise ValueError(f"第 {n} 行训练文件和索引长度不一致或文件被改动")
                hashes[0].update(raw)
                hashes[1].update(index)
                if selections is None or selections[n-1]:
                    yield n, raw, index, selections[n-1] if selections is not None else 0, seed
    stream = inputs()
    pending = deque()
    while batch := list(islice(stream, 32)):
        if pool is None:
            yield from inspect_batch(batch)
        else:
            pending.append(pool.submit(inspect_batch, batch))
            if len(pending) >= 2 * workers:
                yield from pending.popleft().result()
    while pending:
        yield from pending.popleft().result()


def assign(masks, goals, seed):
    """Allocate at most one intervention per row. Use residual paths if categories compete."""
    counts = Counter(masks)
    # Tiny integral flow network. Nodes 1..7 are eligibility bitmasks, 8..10 are modes.
    capacity = [[0] * 12 for _ in range(12)]
    for mask in range(1, 8):
        capacity[0][mask] = counts[mask]
        for i, goal in enumerate(goals):
            if mask & (1 << i):
                capacity[mask][8+i] = goal
    for i, goal in enumerate(goals):
        capacity[8+i][11] = goal
    # Start with a proportional allocation, prioritising scarce modes. Otherwise
    # a max-flow alone could take every token sample from unpunctuated recordings.
    def available(i):
        return sum(capacity[0][m] for m in range(1, 8) if m & (1 << i))

    def send(u, v, n):
        capacity[u][v] -= n
        capacity[v][u] += n

    for i in sorted(range(3), key=lambda k: available(k) / max(1, goals[k])):
        left = available(i)
        for mask in range(1, 8):
            if not left or not mask & (1 << i):
                continue
            size = capacity[0][mask]
            n = min(size, (capacity[8+i][11] * size + left // 2) // left)
            send(0, mask, n)
            send(mask, 8+i, n)
            send(8+i, 11, n)
            left -= size
    while True:
        prev = {0: None}
        queue = deque([0])
        while queue and 11 not in prev:
            u = queue.popleft()
            for v, cap in enumerate(capacity[u]):
                if cap and v not in prev:
                    prev[v] = u
                    queue.append(v)
        if 11 not in prev:
            break
        edges = []
        v = 11
        while v:
            edges.append((prev[v], v))
            v = prev[v]
        delta = min(capacity[u][v] for u, v in edges)
        for u, v in edges:
            send(u, v, delta)
    # Randomly choose the allocated rows within each bucket, including which rows remain clean.
    rng = random.Random(seed)
    for j, mask in enumerate(masks):
        if not mask:
            continue
        draw = rng.randrange(counts[mask])
        counts[mask] -= 1
        masks[j] = 0
        for i in range(3):
            draw -= capacity[8+i][mask]
            if draw < 0:
                masks[j] = i + 1
                capacity[8+i][mask] -= 1
                break
    return [masks.count(i) for i in range(1, 4)]


def plan(root, output, *, workers=32, seed=20261217, percentages=DEFAULT_PERCENT):
    root, output = Path(root).resolve(), Path(output).resolve()
    if workers < 1:
        raise ValueError("workers 必须为正整数")
    if output.exists():
        raise FileExistsError(f"请使用新目录，已有计划不覆盖: {output}")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if summary.get("turn_index") != "turns.jsonl" or summary.get("release_on") != "span-or-segment":
        raise ValueError("请使用默认新版 recast_1s.py 的输出目录")
    total = summary["kept"] + summary["rejected"]
    goals = quota(total, percentages)
    paths = [root / name for name in ("train.1000ms.jsonl", "turns.jsonl")]
    fingerprints = [[str(p), p.stat().st_mtime_ns, p.stat().st_size] for p in paths]
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as resources:
        stage = Path(resources.enter_context(TemporaryDirectory(dir=output.parent, prefix=".planning-"))) / "plan"
        stage.mkdir()
        pool = resources.enter_context(ProcessPoolExecutor(workers)) if workers > 1 else None
        hashes = [hashlib.sha256(), hashlib.sha256()]
        masks = bytearray()
        last = 0
        print(f"[抽样] 原始 {total:,} 行，有效 {summary['kept']:,} 行，目标 {dict(zip(MODES, goals))}", flush=True)
        for line, mask in scan(paths, hashes, pool, workers):
            if type(line) is not int or not last < line <= total:
                raise ValueError("时间戳行号重复、乱序或越界")
            last = line
            masks.append(mask)
            if len(masks) % 50000 == 0:
                print(f"[扫描] {len(masks):,} 行", flush=True)
        if len(masks) != summary["kept"]:
            raise ValueError("训练行数和 summary.json 不一致")
        counts = Counter(masks)
        eligible = [sum(n for m, n in counts.items() if m & (1 << i)) for i in range(3)]
        allocated = assign(masks, goals, seed)
        selected = sum(allocated)
        sizes = [selected // SPLITS + int(i < selected % SPLITS) for i in range(SPLITS)]
        print(f"[分组] 实际 {dict(zip(MODES, allocated))}，准备写入 {SPLITS} 份", flush=True)
        digests = [hashlib.sha256() for _ in range(SPLITS + 1)]
        verify = [hashlib.sha256(), hashlib.sha256()]
        samples = scan(paths, verify, pool, workers, masks, seed)
        idx = segments = 0
        with (stage / "input.txt").open("wb") as all_rows:
            for part, size in enumerate(sizes, 1):
                folder = stage / "shards" / f"part-{part-1:02d}"
                folder.mkdir(parents=True)
                with (folder / "input.txt").open("wb") as out:
                    for _ in range(size):
                        idx += 1
                        item = next(samples)
                        segments += len(item["texts"])
                        raw = (dump(dict(sample_id=idx, **item)) + "\n").encode("utf-8")
                        for stream, digest in ((all_rows, digests[0]), (out, digests[part])):
                            stream.write(raw)
                            digest.update(raw)
                print(f"[分片] {part}/{SPLITS}，累计 {idx:,} 行", flush=True)
        if next(samples, None) is not None or any(a.digest() != b.digest() for a, b in zip(hashes, verify)):
            raise ValueError("规划期间训练数据或索引发生变化")
        stats = dict(timestamp_rows=total, train_rows=len(masks), selected=selected, segments=segments,
                     percentages=dict(zip(MODES, percentages)), target=dict(zip(MODES, goals)),
                     eligible=dict(zip(MODES, eligible)), by_mode=dict(zip(MODES, allocated)),
                     shortfall={k: a-b for k, a, b in zip(MODES, goals, allocated)})
        manifest = dict(**stats, inputs=dict(version=3, seed=seed, fingerprints=fingerprints),
                        train_sha256=hashes[0].hexdigest(), turns_sha256=hashes[1].hexdigest(),
                        sizes=sizes, checksums=[d.hexdigest() for d in digests])
        for name, data in (("manifest", manifest), ("stats", stats)):
            (stage / (name + ".json")).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
        stage.rename(output)
    print(f"[完成] 共 {selected:,} 行，缺额 {stats['shortfall']}，详见 {output / 'stats.json'}", flush=True)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recast_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261217)
    for mode, value in zip(MODES, DEFAULT_PERCENT):
        parser.add_argument(f"--{mode}-percent", type=int, default=value)
    args = parser.parse_args(argv)
    try:
        plan(args.recast_dir, args.output, workers=args.workers, seed=args.seed,
             percentages=tuple(getattr(args, mode + "_percent") for mode in MODES))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
