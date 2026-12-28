#!/usr/bin/env python3
"""按录音抽样合并 1 秒轮。全 WAIT 和普通录音合并 2–8 秒，带干预的录音合并 2–5 秒。

python3 -u Data-Scripts/mix_chunk_lengths.py sft_entity/train.jsonl sft_entity_mix/train.jsonl --workers 32
只改虚拟音频引用和对应轮次，输出新的训练文件与 token 清单，不复制原来的 turns.jsonl。
"""
from __future__ import annotations

import argparse
from array import array
import base64
from codecs import BOM_UTF8
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import islice
import json
import os
from pathlib import Path
import random
import secrets
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.chunk_refs import MAX_CHUNK_SECONDS, PREFIX, decode_chunk_ref, encode_chunk_ref
from fourth_asr.history_intervention import validate_intervention
from fourth_asr.protocol import EOS, SPK_CHANGE, WAIT, get_protocol, protocol_for_tokens
from fourth_asr.training_prompt import ENTITY_PREFIX, PROMPT_FORMATS, audio_user_prefix


# 只需改这里。RANDOM_SEED=None 时每次随机，填入上一次打印的种子即可复现。
DATA = Path(__file__).resolve().parents[1] / "datasets/1224"
INPUT_JSONL = DATA / "sft_entity/train.jsonl"
OUTPUT_JSONL = DATA / "sft_entity_mix/train.jsonl"
SELECT_PERCENT = 15
MIN_SECONDS, MAX_SECONDS, HINT_MAX_SECONDS = 2, MAX_CHUNK_SECONDS, 5
BLOCK = 2 * 1024 * 1024
KINDS = ("all_wait", "plain", "entity")
TURNS_PER_GROUP = 10  # 每条选中的录音允许 1 到 ceil(完整秒数 / 10) 组合并。
RANDOM_SEED = None

DEFERRED = {"switch_deferred", "punctuation_deferred", "short_deferred"}
STANDARD_FIELDS = {"path", "start", "end", "input_seconds"}
EPS = 1e-8


def full_seconds(row):
    """返回从零开始的完整 1 秒轮数；短尾留作独立轮。"""
    refs = row["audios"]
    meta = row.get("recast", {})
    if len(refs) < MIN_SECONDS or meta.get("chunk_ms", 1000) != 1000:
        return 0
    path = meta.get("source_audio")
    for i, encoded in enumerate(refs):
        ref = decode_chunk_ref(encoded)
        if path is None:
            path = ref["path"]
        if ref["path"] != path or abs(ref["start"] - i) > EPS:
            return 0
        if abs(ref["end"] - (i + 1)) <= EPS and abs(ref["input_seconds"] - 1) <= EPS:
            continue
        # 重采样后边界可能多出不足 1 ms，原引用仍原样保留。
        if i == len(refs) - 1 and ref["end"] <= i + 1.001:
            return i
        return 0
    return len(refs)


def protected_turns(row):
    """换人、短片段等待及补发、旧版翻译损失屏蔽区间均独立保留。"""
    protected = set()
    for event in row.get("recast", {}).get("events", []):
        if event["kind"] in ("speaker_change", "switch_deferred"):
            protected.add(event["turn"])
        elif event["kind"] == "short_deferred":
            protected.update((event["turn"], event["turn"]+1))
    for turn in range(1, len(row["audios"]) + 1):
        if SPK_CHANGE in row["messages"][2 * turn]["content"]:
            protected.add(turn)
    if "history_intervention" in row:
        meta = row["history_intervention"]
        masked = validate_intervention(meta, [m["content"] for m in row["messages"][2::2]], len(row["audios"]))
        protected.update(range(masked[0], meta["recovery_turn"] + 1))
    return protected


def hint_turns(row):
    messages = row["messages"]
    return {t for t in range(1, len(row["audios"]) + 1)
            if audio_user_prefix(messages[2*t-1]["content"], messages[0]["content"])}


def max_width(row, hints):
    return HINT_MAX_SECONDS if hints or "history_intervention" in row else MAX_SECONDS


def mergeable_runs(seconds, protected):
    """Zero-based half-open runs of full seconds between protected turns."""
    runs = []
    start = 0
    for turn in sorted(t for t in protected if 1 <= t <= seconds):
        if turn - 1 - start >= MIN_SECONDS:
            runs.append((start, turn - 1))
        start = turn
    if seconds - start >= MIN_SECONDS:
        runs.append((start, seconds))
    return runs


def group_widths(seconds, turns, rng, *, protected=(), hints=(), maximum=MAX_SECONDS):
    # 在可用连续区间里选长度，再选起点。每次扣除已选区间，优先覆盖可合并的提示轮。
    blocked = set(protected)
    widths = [1] * turns
    budget = (seconds + TURNS_PER_GROUP - 1) // TURNS_PER_GROUP
    for _ in range(rng.randint(1, budget) if budget else 0):
        runs = mergeable_runs(seconds, blocked)
        if not runs:
            break
        anchors = [(a, b, t - 1) for a, b in runs for t in sorted(hints) if a < t <= b]
        if anchors:
            a, b, anchor = rng.choice(anchors)
            width = rng.randint(MIN_SECONDS, min(maximum, b - a))
            start = rng.randint(max(a, anchor + 1 - width), min(anchor, b - width))
        else:
            width = rng.randint(MIN_SECONDS, min(maximum, max(b - a for a, b in runs)))
            start = rng.choice([i for a, b in runs for i in range(a, b - width + 1)])
        widths[start:start + width] = [width] + [0] * (width - 1)
        blocked.update(range(start + 1, start + width + 1))
    return [w for w in widths if w]


def merged_user(users, instruction):
    """只有一份词表时原样保留。多份词表按原顺序合并，干扰词也保留。"""
    prefixes = []
    for user in users:
        if user["role"] != "user" or dict(user, content="") != dict(users[0], content=""):
            raise ValueError("待合并的 user 轮带有不同的额外训练属性")
        prefix = audio_user_prefix(user["content"], instruction)
        if prefix and prefix not in prefixes:
            prefixes.append(prefix)
    if len(prefixes) <= 1:
        return dict(users[0], content="".join(prefixes) + "<audio>")
    terms = dict.fromkeys(term.strip() for prefix in prefixes
                          for term in prefix[len(ENTITY_PREFIX):-1].split(", ") if term.strip())
    if not terms:
        raise ValueError("合并后的热词表为空")
    return dict(users[0], content=ENTITY_PREFIX + ", ".join(terms) + "\n<audio>")


def joined_ref(values):
    refs = [decode_chunk_ref(value) for value in values]
    first, last = refs[0], refs[-1]
    span = last["end"] - first["start"]
    ref = encode_chunk_ref(first["path"], first["start"], last["end"], span)
    # 普通 Fourth 引用只有四个字段。旧引用可另带源文件大小、修改时间等校验信息。
    extra = {}
    for item in refs:
        for key in item.keys() - STANDARD_FIELDS:
            if key in extra and extra[key] != item[key]:
                raise ValueError(f"待合并音频引用的 {key} 不一致")
            extra[key] = item[key]
    if not extra:
        return ref
    payload = dict(decode_chunk_ref(ref), **extra)
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return PREFIX + base64.urlsafe_b64encode(data.encode("utf-8")).decode("ascii")


def remap_events(events, old_to_new, group_ends):
    result, seen = [], set()
    for event in events:
        old = event["turn"]
        if not 1 <= old <= len(old_to_new):
            raise ValueError(f"事件轮号越界: {old}")
        turn, kind = old_to_new[old - 1], event["kind"]
        # 只有仍然存在的轮末才能推迟到下一轮，组内已提交的推迟标记随之消失。
        if kind in DEFERRED and (old not in group_ends or turn == old_to_new[-1]):
            continue
        if (turn, kind) not in seen:
            result.append(dict(event, turn=turn))
            seen.add((turn, kind))
    return result


def mix_row(row, widths, profile):
    refs, messages = row["audios"], row["messages"]
    protected = protected_turns(row)
    maximum = max_width(row, hint_turns(row))
    if sum(widths) != len(refs) or any(not 1 <= w <= maximum for w in widths):
        raise ValueError(f"合并范围不完整或超过本条录音的 {maximum} 秒限制")
    seconds = full_seconds(row)
    end = 1 + 2 * len(refs)
    suffix = messages[end:]
    open_end = any(e["kind"] == "annotation_end" for e in row.get("recast", {}).get("events", []))
    if open_end:
        if suffix:
            raise ValueError("开放尾部多出了结束消息")
    elif [(m["role"], m["content"]) for m in suffix] != [("user", EOS), ("assistant", WAIT)]:
        raise ValueError("完整录音缺少原始结束轮")
    new_refs, new_messages = [], [messages[0]]
    old_to_new, group_ends = [], set()
    start = 0
    for turn, width in enumerate(widths, 1):
        stop = start + width
        pairs = messages[1 + 2 * start:1 + 2 * stop]
        if len(pairs) != 2 * width:
            raise ValueError("音频块数与训练轮次不一致")
        if width == 1:
            new_refs.append(refs[start])
            new_messages.extend(pairs)
        else:
            if stop > seconds:
                raise ValueError("只允许合并连续完整的 1 秒轮")
            if any(t in protected for t in range(start + 1, stop + 1)):
                raise ValueError("合并区间包含换人、短片段等待补发或历史屏蔽保护轮")
            user = merged_user(pairs[::2], messages[0]["content"])
            bodies = []
            for assistant in pairs[1::2]:
                if assistant["role"] != "assistant":
                    raise ValueError("待合并的音频轮消息不一致")
                if assistant.keys() != pairs[1].keys() or any(
                        assistant[k] != pairs[1][k] for k in assistant.keys() - {"content"}):
                    raise ValueError("待合并的 assistant 轮带有不同的额外训练属性")
                bodies.append(profile.parse_reply(assistant["content"]))
            text = "".join(bodies)
            reply = profile.format_text(text) if text else WAIT
            new_refs.append(joined_ref(refs[start:stop]))
            new_messages.extend((user, dict(pairs[1], content=reply)))
        old_to_new.extend([turn] * width)
        group_ends.add(stop)
        start = stop
    new_messages.extend(suffix)
    out = dict(row, audios=new_refs, messages=new_messages)
    if "recast" in row:
        meta = row["recast"]
        # chunk_ms 描述原始网格，merged_units 计语义段合并。新轮长由 audios 的区间给出。
        out["recast"] = dict(meta, events=remap_events(meta["events"], old_to_new, group_ends))
    if "history_intervention" in row:
        meta = row["history_intervention"]
        out["history_intervention"] = dict(meta, masked_turns=[old_to_new[t-1] for t in meta["masked_turns"]],
                                           recovery_turn=old_to_new[meta["recovery_turn"]-1])
    return out


def scan_block(source, start, size):
    # 每行归属行首所在的块，进程间只传类别和行号。
    classes = bytearray()
    name = None
    with source.open("rb") as stream:
        if start:
            stream.seek(start - 1)
            stream.readline()
        while stream.tell() < start + size:
            raw = stream.readline()
            if not raw:
                break
            classes.append(0)
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
                actual, _ = PROMPT_FORMATS[row["messages"][0]["content"]]
                if name and name != actual.name:
                    raise ValueError("同一训练集中的 Fourth 协议须一致")
                name = actual.name
                classes[-1] = 1  # 非空，但不可合并
                hints = hint_turns(row)
                seconds = full_seconds(row)
                if not mergeable_runs(seconds, protected_turns(row)):
                    continue
                if hints:
                    kind = "entity"
                elif all(m["content"] == WAIT for m in row["messages"][2::2]):
                    kind = "all_wait"
                else:
                    kind = "plain"
                classes[-1] = 2 + KINDS.index(kind)
            except (ValueError, TypeError, IndexError, KeyError, AttributeError) as exc:
                return classes, name, str(exc)
    return classes, name, None


def ordered(pool, func, jobs, workers):
    """限制在途批数，按原始行序写回。"""
    if pool is None:
        for args in jobs:
            yield func(*args)
        return
    jobs = iter(jobs)
    pending = deque(pool.submit(func, *args) for args in islice(jobs, workers * 2))
    while pending:
        yield pending.popleft().result()
        args = next(jobs, None)
        if args is not None:
            pending.append(pool.submit(func, *args))


def scan(source, size, profile, pool, workers):
    eligible = {k: array("Q") for k in KINDS}
    lines = rows = 0
    jobs = ((source, start, BLOCK) for start in range(0, size, BLOCK))
    for classes, name, error in ordered(pool, scan_block, jobs, workers):
        if error is not None:
            raise ValueError(f"输入第 {lines + len(classes)} 行: {error}")
        if name:
            if profile and name != profile.name:
                raise ValueError("同一训练集中的 Fourth 协议与 token 清单须一致")
            profile = get_protocol(name)
        for tag in classes:
            lines += 1
            if tag == 0:
                continue
            rows += 1
            if tag > 1:
                eligible[KINDS[tag - 2]].append(lines)
            if rows % 50000 == 0:
                print(f"[扫描] {rows:,} 条录音，可合并 {sum(map(len, eligible.values())):,} 条", flush=True)
    if not rows:
        raise ValueError("输入 JSONL 没有训练行")
    return rows, eligible, profile


def sample_rows(eligible, target, rng):
    """按可合并录音的类别占比分配总名额。名额足够时每个非空类别至少取一条。"""
    total = sum(map(len, eligible.values()))
    count = min(target, total)
    if not count:
        return set(), dict.fromkeys(KINDS, 0)
    exact = {k: count * len(ids) / total for k, ids in eligible.items()}
    minimum = int(count >= sum(bool(ids) for ids in eligible.values()))
    quota = {k: max(minimum if n else 0, int(n)) for k, n in exact.items()}
    while sum(quota.values()) > count:
        k = max((k for k in KINDS if quota[k] > minimum), key=lambda k: quota[k] - exact[k])
        quota[k] -= 1
    while sum(quota.values()) < count:
        k = max((k for k in KINDS if quota[k] < len(eligible[k])), key=lambda k: exact[k] - quota[k])
        quota[k] += 1
    selected = set()
    for k, ids in eligible.items():
        selected.update(ids[i] for i in rng.sample(range(len(ids)), quota[k]))
    return selected, quota


def mix_batch(batch, profile, seed):
    result, counts = [], Counter()
    for number, raw in batch:
        try:
            row = json.loads(raw)
            hints = hint_turns(row)
            widths = group_widths(full_seconds(row), len(row["audios"]), random.Random(seed + number),
                                  protected=protected_turns(row), hints=hints, maximum=max_width(row, hints))
            if max(widths) == 1:
                raise ValueError("选中的录音没有可合并区间")
            mixed = mix_row(row, widths, profile)
            for turn, width in enumerate(widths, 1):
                if width == 1:
                    continue
                messages = mixed["messages"]
                if messages[2*turn-1]["content"] != "<audio>":
                    kind = "entity"
                else:
                    kind = "all_wait" if messages[2*turn]["content"] == WAIT else "plain"
                counts[kind, width] += 1
            data = json.dumps(mixed, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
            result.append((number, (BOM_UTF8 if raw.startswith(BOM_UTF8) else b"") + data + b"\n"))
        except (ValueError, TypeError, IndexError, KeyError, AttributeError) as exc:
            raise ValueError(f"合并第 {number} 行失败: {exc}") from exc
    return result, counts


def write_rows(stream, writer, selected, profile, seed, pool, workers):
    # 仅发送选中的行，未选行逐字节保留。原始块随对应结果写出后即释放。
    blocks = deque()

    def jobs():
        number = 0
        while raw_lines := stream.readlines(BLOCK):
            batch = [(i, raw) for i, raw in enumerate(raw_lines, number + 1) if i in selected]
            blocks.append((number, raw_lines))
            number += len(raw_lines)
            yield batch, profile, seed

    counts = Counter()
    changed = 0
    for result, partial in ordered(pool, mix_batch, jobs(), workers):
        offset, lines = blocks.popleft()
        for number, raw in result:
            lines[number - offset - 1] = raw
        writer.writelines(lines)
        changed += len(result)
        counts.update(partial)
        if offset // 50000 != (offset + len(lines)) // 50000:
            print(f"[写入] 已处理 {offset + len(lines):,} 行，已合并 {changed:,} 条录音", flush=True)
    return changed, counts


def mix_dataset(input_path, output_path, *, seed=None, workers=32, percent=SELECT_PERCENT):
    if not 1 <= workers <= 32 or not 0 <= percent <= 100:
        raise ValueError("进程数取 1–32，抽样百分比取 0–100")
    source, output = Path(input_path).resolve(strict=True), Path(output_path).resolve()
    if source == output or (output.exists() and source.samefile(output)):
        raise ValueError("输出路径不能指向输入训练集")
    if seed is None:
        seed = secrets.randbits(64)
    rng = random.Random(seed)
    print(f"[开始] 随机种子 {seed}，按录音行抽取 {percent}%，最多 {workers} 进程", flush=True)
    sidecar = Path(str(source) + ".tokens.txt")
    tokens = sidecar.read_bytes() if sidecar.is_file() else None
    profile = protocol_for_tokens(tokens.decode("utf-8-sig").splitlines()) if tokens is not None else None
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as stream, TemporaryDirectory(prefix=".mix-chunks-", dir=output.parent) as tmp:
        before = os.fstat(stream.fileno())
        with (ProcessPoolExecutor(max_workers=workers) if workers > 1 and before.st_size > BLOCK
              else nullcontext()) as pool:
            rows, eligible, profile = scan(source, before.st_size, profile, pool, workers)
            target = rows * percent // 100
            available = {k: len(v) for k, v in eligible.items()}
            eligible_count = sum(available.values())
            selected, quotas = sample_rows(eligible, target, rng)
            del eligible
            print(f"[抽样] 总行数 {rows:,}，可合并 {eligible_count:,}，目标 {target:,}，实际选中 {len(selected):,}",
                  flush=True)
            print(f"[选中录音] 全 WAIT {quotas['all_wait']:,}，普通 {quotas['plain']:,}，热词 {quotas['entity']:,}",
                  flush=True)
            staged = Path(tmp) / "train.jsonl"
            with staged.open("wb") as writer:
                changed, counts = write_rows(stream, writer, selected, profile, seed, pool, workers)
        after = os.fstat(stream.fileno())
        if (not os.path.samestat(source.stat(), after) or changed != len(selected)
                or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)):
            raise ValueError("构建期间输入文件发生变化，请基于完整训练集重跑")
        if tokens is None:
            tokens = ("\n".join(profile.tokens) + "\n").encode("utf-8")
        companion = Path(str(output) + ".tokens.txt")
        pending = Path(tmp) / "tokens"
        pending.write_bytes(tokens)
        try:
            os.link(pending, companion)
        except FileExistsError:
            if companion.read_text(encoding="utf-8-sig").splitlines() != list(profile.tokens):
                raise ValueError(f"目标文件已有不兼容的 token 清单: {companion}")
        staged.replace(output)
    by_width = Counter()
    by_kind = {k: {} for k in KINDS}
    for (kind, width), count in sorted(counts.items()):
        by_width[width] += count
        by_kind[kind][width] = count
    stats = dict(rows=rows, eligible_rows=eligible_count, target_rows=target, changed_rows=changed,
                 unchanged_rows=rows - changed, eligible_by_kind=available, selected_by_kind=quotas,
                 merged_groups_by_seconds=dict(sorted(by_width.items())), merged_groups_by_kind=by_kind, seed=seed)
    print(f"[完成] {output}\n{json.dumps(stats, ensure_ascii=False)}", flush=True)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=INPUT_JSONL)
    parser.add_argument("output", type=Path, nargs="?", default=OUTPUT_JSONL)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--percent", type=int, default=SELECT_PERCENT, help="按录音行抽样百分比，默认 15")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="填上次打印的随机种子即可复现")
    args = parser.parse_args()
    try:
        mix_dataset(args.input, args.output, seed=args.seed, workers=args.workers, percent=args.percent)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
