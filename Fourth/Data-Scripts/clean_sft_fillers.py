#!/usr/bin/env python3
"""检查并清理 Fourth train.jsonl 的中英文犹豫音。两步均不读取 WAV，不修改原训练集。

python3 -u Data-Scripts/clean_sft_fillers.py scan datasets/1221/sft_full_v4/train.jsonl
python3 -u Data-Scripts/clean_sft_fillers.py clean datasets/1221/sft_full_v4/train.jsonl -o datasets/1221/sft_full_v5/train.jsonl
"""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from replace_sft_prompt import publish_new, row_hash, verify_inputs
from fourth_asr.sft_fillers import POLICY, WAIT, inspect_row
from fourth_asr.sft_checks import read_tokens, validate_row


def encode(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


def index_path(path):
    if path.name == "train.jsonl":
        return path.with_name("turns.jsonl")
    return Path(str(path) + ".turns.jsonl")


def rows(train, index, fingerprints):
    """文件摘要覆盖没有候选的训练行，避免拿另一版训练集套用检查结果。"""
    with ExitStack() as stack:
        src = stack.enter_context(train.open("rb"))
        meta = stack.enter_context(index.open("rb")) if index else None
        source_hash, meta_hash = sha256(), sha256()
        for line, raw in enumerate(src, 1):
            source_hash.update(raw)
            info = None
            if meta:
                info = meta.readline()
                if not info:
                    raise ValueError(f"{index.name} 缺少第 {line} 行")
                meta_hash.update(info)
            yield line, raw, info
        if meta and meta.readline():
            raise ValueError(f"{index.name} 比训练集多行")
    fingerprints.update(train_sha256=source_hash.hexdigest(), turns_sha256=meta_hash.hexdigest() if index else None)


def checked_row(raw, info):
    entry = json.loads(info) if info is not None else None
    if info is not None and (not isinstance(entry, dict) or entry.get("train_sha256") != row_hash(raw)):
        raise ValueError("turns 索引与训练行不匹配，请检查是否来自同一批构建")
    return json.loads(raw), entry


def scan_row(line, raw, info):
    row, entry = checked_row(raw, info)
    found = inspect_row(row, entry)
    for result in found:
        result.update(line=line, audio=row.get("recast", {}).get("source_audio"))
    return found


def clean_row(line, raw, info, actions):
    row, entry = checked_row(raw, info)
    # 只允许执行本版检查器仍然建议的编辑。手工修改 after 不能注入任意训练正文。
    proposed = {p["turn"]: p for p in inspect_row(row, entry) if p["before"] != p["after"]}
    for action in actions:
        turn = action["turn"]
        candidate = proposed.get(turn)
        if not candidate or any(candidate[k] != action[k] for k in ("before", "after")):
            raise ValueError(f"第 {turn} 轮与检查结果不匹配，请重新 scan")
        row["messages"][2*turn]["content"] = candidate["after"]
        if candidate["after"] == WAIT and entry and "turn_languages" in entry:
            entry["turn_languages"][turn-1] = None
    validate_row(row, POLICY.tokens)
    rewritten = encode(row)
    if entry is not None:
        entry["train_sha256"] = row_hash(rewritten)
        info = encode(entry)
    return rewritten, info


def process_batch(worker, tasks):
    results = {}
    for task in tasks:
        try:
            results[task[0]] = worker(*task)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError) as exc:
            raise ValueError(f"训练集第 {task[0]} 行，{exc}") from exc
    return results


def batched(iterator, workers, worker):
    """限制同时排队的原文量。清理时只把实际待改的行发给子进程。"""
    with ExitStack() as stack:
        pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers)) if workers > 1 else None
        pending = deque()
        while True:
            group = list(islice(iterator, 32))
            if group:
                tasks = group if worker is scan_row else [task for task in group if task[-1]]
                future = pool.submit(process_batch, worker, tasks) if pool and tasks else None
                pending.append((group, future, tasks))
                if pool and len(pending) < 2 * workers:
                    continue
            if not pending:
                break
            group, future, tasks = pending.popleft()
            yield group, future.result() if future else process_batch(worker, tasks)


def write_examples(path, samples):
    """把不同处理结果的样例放在小文件里，无需打开整份检查清单。"""
    with path.open("w", encoding="utf-8") as stream:
        for (proposed, word), items in sorted(samples.items(), reverse=True):
            stream.write(f"\n【{'建议清理' if proposed else '保留'}】{word}\n")
            for item, reason in items:
                stream.write(f"第 {item['line']} 行 第 {item['turn']} 轮  {reason}\n"
                             f"  前文  {item['prev']}\n  原文  {item['before']}\n"
                             f"  结果  {item['after']}\n  后文  {item['next']}\n")


def scan(source, folder, workers):
    counts = Counter(rows=0, candidate_rows=0, remove_turns=0, review_turns=0, to_wait=0)
    remove_words, review_words = Counter(), Counter()
    rng, samples = Random(42), {}
    with (folder / "remove.jsonl").open("wb") as remove, (folder / "review.jsonl").open("wb") as review:
        for group, results in batched(source, workers, scan_row):
            for line, found in results.items():
                counts["rows"] += 1
                counts["candidate_rows"] += bool(found)
                for item in found:
                    proposed = item["before"] != item["after"]
                    counts["remove_turns" if proposed else "review_turns"] += 1
                    counts["to_wait"] += item["after"] == WAIT
                    for hit in item["hits"]:
                        counter = remove_words if hit["remove"] else review_words
                        word = hit["word"].casefold()
                        counter[word] += 1
                        group_samples = samples.setdefault((hit["remove"], word), [])
                        slot = rng.randrange(counter[word])
                        if len(group_samples) < 3:
                            group_samples.append((item, hit["reason"]))
                        elif slot < 3:
                            group_samples[slot] = (item, hit["reason"])
                    (remove if proposed else review).write(encode(dict(apply=proposed, **item)))
                if line == 1 or line % 50000 == 0:
                    print(f"[检查] 已读 {line:,} 行，建议清理 {counts['remove_turns']:,} 轮，"
                          f"保留 {counts['review_turns']:,} 轮", flush=True)
    if not counts["rows"]:
        raise ValueError("训练集为空")
    write_examples(folder / "examples.txt", samples)
    return dict(counts, remove_words=dict(remove_words.most_common()), review_words=dict(review_words.most_common()))


def decisions(path, keep, keep_standalone, stats):
    position = (0, 0)
    with path.open("rb") as stream:
        for n, raw in enumerate(stream, 1):
            try:
                decision = json.loads(raw)
                line, turn = decision["line"], decision["turn"]
                if (type(line) is not int or type(turn) is not int or min(line, turn) < 1 or
                        (line, turn) <= position or type(decision["apply"]) is not bool):
                    raise ValueError("行号和轮次必须按原顺序，apply 只能是 true 或 false")
                position = (line, turn)
                stats["plans"] += 1
                if (not decision["apply"] or (keep_standalone and decision["after"] == WAIT)
                        or any(h["word"].casefold() in keep for h in decision["hits"] if h["remove"])):
                    stats["vetoed_turns"] += 1
                    continue
            except (KeyError, TypeError, AttributeError, ValueError) as exc:
                raise ValueError(f"remove.jsonl 第 {n} 行，{exc}") from exc
            yield decision


def with_actions(source, plans):
    current = next(plans, None)
    for line, raw, info in source:
        actions = []
        while current and current["line"] == line:
            actions.append(current)
            current = next(plans, None)
        yield line, raw, info, actions
    if current:
        raise ValueError("检查结果超出训练文件行数")


def clean(source, folder, index, plan, args):
    stats = Counter(rows=0, changed_rows=0, changed_turns=0, to_wait=0, vetoed_turns=0, plans=0)
    keep = {w.casefold() for w in args.keep}
    tasks = with_actions(source, decisions(plan, keep, args.keep_standalone, stats))
    with ExitStack() as stack:
        dst = stack.enter_context((folder / "train").open("wb"))
        if index:
            meta = stack.enter_context((folder / "turns").open("wb"))
        for group, replacements in batched(tasks, args.workers, clean_row):
            for line, raw, info, actions in group:
                stats["rows"] += 1
                if actions:
                    raw, info = replacements[line]
                    stats["changed_rows"] += 1
                    stats["changed_turns"] += len(actions)
                    stats["to_wait"] += sum(a["after"] == WAIT for a in actions)
                dst.write(raw)
                if index:
                    meta.write(info)
                if line == 1 or line % 50000 == 0:
                    print(f"[清理] 已读 {line:,} 行，已改 {stats['changed_turns']:,} 轮", flush=True)
    return dict(stats, keep=sorted(keep), keep_standalone=args.keep_standalone)


def run(args):
    train = args.train.resolve(strict=True)
    review = (args.review_dir or train.with_suffix(".fillers")).absolute()
    plan = review / "remove.jsonl"
    summary = review / "summary.json"
    scanning = args.stage == "scan"
    paths = [train]
    if scanning:
        indexed = not args.no_turns
        outputs = {"remove.jsonl": plan, "review.jsonl": review / "review.jsonl",
                   "examples.txt": review / "examples.txt", "report": summary}
    else:
        paths.extend([plan, summary])
        audit = json.loads(summary.read_bytes())
        indexed = audit["turns_sha256"] is not None
        out = args.output.absolute()
        if out.name in ("turns.jsonl", "token.txt") or index_path(out).exists():
            raise ValueError("新训练文件与配套文件冲突，请指定新的输出路径")
        outputs = {"tokens": Path(str(out) + ".tokens.txt"), "report": Path(str(out) + ".fillers.json")}
        if out.name == "train.jsonl":
            outputs["vocab"] = out.with_name("token.txt")
        if indexed:
            outputs["turns"] = index_path(out)
        outputs["train"] = out

    index = index_path(train)
    if not index.is_file():
        index = train.with_name("turns.jsonl")
    if not indexed or not index.is_file():
        index = None
    if not scanning and indexed and index is None:
        raise ValueError("缺少检查时使用的 turns 索引")
    if index:
        paths.append(index)
    tokens = Path(str(train) + ".tokens.txt")
    if not tokens.is_file():
        tokens = train.with_name("token.txt")
    if tokens.is_file():
        paths.append(tokens)
        if read_tokens(tokens) != set(POLICY.tokens):
            raise ValueError("只支持 Fourth 的 speaker 训练集")

    for path in outputs.values():
        if path.exists() or path.is_symlink():
            raise ValueError(f"输出已存在，请换新路径 {path}")
    snapshots = {p: p.stat() for p in paths}
    target = outputs["report"].parent
    target.mkdir(parents=True, exist_ok=True)
    print(f"[开始] {train}，最多 {args.workers} 进程，索引 {index or '无'}", flush=True)
    with TemporaryDirectory(prefix=".fillers-", dir=target) as temp:
        folder = Path(temp)
        fingerprints = {}
        source = rows(train, index, fingerprints)
        if scanning:
            stats = scan(source, folder, args.workers)
            stats.update(fingerprints)
        else:
            stats = clean(source, folder, index, plan, args)
            if any(audit[k] != v for k, v in fingerprints.items()) or stats["rows"] != audit["rows"]:
                raise ValueError("训练集或索引在检查后发生变化，请重新 scan")
            if stats["plans"] != audit["remove_turns"]:
                raise ValueError("计划条数不一致。请将不需处理的行改为 apply=false，保留原行")
            for name in ("tokens", "vocab"):
                if name in outputs:
                    (folder / name).write_bytes(("\n".join(POLICY.tokens) + "\n").encode("utf-8"))
        stats.update(train=str(train), turns=str(index) if index else None)
        (folder / "report").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        verify_inputs(snapshots)
        publish_new([(folder / name, dest) for name, dest in outputs.items()])

    if scanning:
        print(f"[完成] {stats['rows']:,} 行，建议清理 {stats['remove_turns']:,} 轮，"
              f"其中转 WAIT {stats['to_wait']:,} 轮。另有 {stats['review_turns']:,} 轮保留。\n{review}")
    else:
        print(f"[完成] {stats['rows']:,} 行，修改 {stats['changed_turns']:,} 轮，"
              f"其中转 WAIT {stats['to_wait']:,} 轮，人工保留 {stats['vetoed_turns']:,} 轮。\n{out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)
    first = stages.add_parser("scan", help="检查并写出建议，保留所有原始训练行")
    second = stages.add_parser("clean", help="根据上一次检查结果另存训练集")
    for sub in (first, second):
        sub.add_argument("train", type=Path, help="已构建的 train.jsonl")
        sub.add_argument("--review-dir", type=Path, help="默认是训练文件旁的 train.fillers 目录")
        sub.add_argument("--workers", type=int, default=32, help="进程数，默认 32")
    first.add_argument("--no-turns", action="store_true", help="独立训练集可忽略同目录无关索引")
    second.add_argument("--output", "-o", type=Path, required=True, help="新的 train.jsonl 完整路径")
    second.add_argument("--keep", nargs="+", default=[], help="额外保留含指定待删词的整轮，例如 --keep um uh")
    second.add_argument("--keep-standalone", action="store_true", help="保留独立成轮的犹豫音，不增加 WAIT")
    args = parser.parse_args(argv)
    if args.workers < 1 or (os.name == "nt" and args.workers > 61):
        parser.error("进程数须为正数，Windows 最多 61")
    try:
        run(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"[错误] {exc}\n")


if __name__ == "__main__":
    main()
