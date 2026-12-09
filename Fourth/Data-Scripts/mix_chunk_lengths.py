#!/usr/bin/env python3
"""随机将 Fourth 训练数据中的连续 1 秒轮合并为 2–5 秒，带换人标记或换人事件的轮保持独立。"""
from __future__ import annotations

from array import array
import base64
from codecs import BOM_UTF8
from collections import Counter
import json
import os
from pathlib import Path
import random
import secrets
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.chunk_refs import PREFIX, decode_chunk_ref, encode_chunk_ref
from fourth_asr.protocol import EOS, SPK_CHANGE, WAIT, protocol_for_tokens
from fourth_asr.training_prompt import PROMPT_FORMATS


# 只需改这里。RANDOM_SEED=None 时每次随机，填入上一次打印的种子即可复现。
INPUT_JSONL = Path("/data/yb/Code/OmniCommit/datasets/fourth_source_1s_new/train.1000ms.jsonl")
OUTPUT_JSONL = Path("/data/yb/Code/OmniCommit/datasets/fourth_source_1s_new/train.mixed_1s_2to5s.jsonl")
SELECT_PERCENT = 15
MIN_SECONDS, MAX_SECONDS = 2, 5
TURNS_PER_GROUP = 10  # 每条选中的录音允许 1 到 ceil(完整秒数 / 10) 组合并。
RANDOM_SEED = None

DEFERRED = {"switch_deferred", "punctuation_deferred"}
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
    """One-based source turns containing an emitted or explicitly deferred change."""
    protected = {e["turn"] for e in row.get("recast", {}).get("events", [])
                 if e["kind"] in ("speaker_change", "switch_deferred")}
    for turn in range(1, len(row["audios"]) + 1):
        if SPK_CHANGE in row["messages"][2 * turn]["content"]:
            protected.add(turn)
    return protected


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


def run_widths(seconds, groups, rng):
    spare = seconds - MIN_SECONDS * groups
    widths = []
    for _ in range(groups):
        extra = rng.randint(0, min(MAX_SECONDS - MIN_SECONDS, spare))
        widths.append(MIN_SECONDS + extra)
        spare -= extra
    widths.extend([1] * spare)
    rng.shuffle(widths)
    return widths


def group_widths(seconds, turns, rng, *, protected=()):
    # Allocate the recording's original group budget only to runs that can fit it.
    runs = mergeable_runs(seconds, protected)
    capacity = [(stop - start) // MIN_SECONDS for start, stop in runs]
    limit = min(sum(capacity), (seconds + TURNS_PER_GROUP - 1) // TURNS_PER_GROUP)
    if not limit:
        return [1] * turns
    groups = rng.randint(1, limit)
    allocation = {0: groups}
    if len(runs) > 1:
        slots = [i for i, count in enumerate(capacity) for _ in range(count)]
        allocation = Counter(rng.sample(slots, groups))
    widths = []
    cursor = 0
    for i, (start, stop) in enumerate(runs):
        count = allocation.get(i, 0)
        if count:
            widths.extend([1] * (start - cursor))
            widths.extend(run_widths(stop - start, count, rng))
            cursor = stop
    return widths + [1] * (turns - cursor)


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
            if any(t in protected for t in range(start + 1, stop + 1)):
                raise ValueError("合并区间包含说话人切换轮")
            bodies = []
            for user, assistant in zip(pairs[::2], pairs[1::2]):
                if user != pairs[0] or (user["role"], user["content"], assistant["role"]) != ("user", "<audio>", "assistant"):
                    raise ValueError("待合并的音频轮消息不一致")
                if assistant.keys() != pairs[1].keys() or any(
                        assistant[k] != pairs[1][k] for k in assistant.keys() - {"content"}):
                    raise ValueError("待合并的 assistant 轮带有不同的额外训练属性")
                bodies.append(profile.parse_reply(assistant["content"]))
            text = "".join(bodies)
            reply = profile.format_text(text) if text else WAIT
            new_refs.append(joined_ref(refs[start:stop]))
            new_messages.extend((pairs[0], dict(pairs[1], content=reply)))
        old_to_new.extend([turn] * width)
        group_ends.add(stop)
        start = stop
    new_messages.extend(suffix)
    out = dict(row, audios=new_refs, messages=new_messages)
    if "recast" in row:
        meta = row["recast"]
        # chunk_ms 描述原始网格，merged_units 计语义段合并。新轮长由 audios 的区间给出。
        out["recast"] = dict(meta, events=remap_events(meta["events"], old_to_new, group_ends))
    return out


def scan(stream, profile):
    eligible = array("Q")
    rows = 0
    for number, raw in enumerate(stream, 1):
        if number == 1:
            raw = raw.removeprefix(BOM_UTF8)
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
            actual, _ = PROMPT_FORMATS[row["messages"][0]["content"]]
            if profile is not None and actual != profile:
                raise ValueError("同一训练集中的 Fourth 协议与 token 清单须一致")
            profile = actual
            seconds = full_seconds(row)
            if seconds >= MIN_SECONDS and mergeable_runs(seconds, protected_turns(row)):
                eligible.append(number)
        except (ValueError, TypeError, IndexError, KeyError, AttributeError) as exc:
            raise ValueError(f"输入第 {number} 行: {exc}") from exc
        rows += 1
        if rows % 50000 == 0:
            print(f"[扫描] {rows} 条录音，可合并 {len(eligible)} 条", flush=True)
    if not rows:
        raise ValueError("输入 JSONL 没有训练行")
    return rows, eligible, profile


def mix_dataset(input_path, output_path, *, seed=None):
    source, output = Path(input_path).resolve(strict=True), Path(output_path).resolve()
    if source == output or (output.exists() and source.samefile(output)):
        raise ValueError("输出路径不能指向输入训练集")
    if seed is None:
        seed = secrets.randbits(64)
    rng = random.Random(seed)
    print(f"[开始] 随机种子 {seed}，按录音行抽取 {SELECT_PERCENT}%", flush=True)
    sidecar = Path(str(source) + ".tokens.txt")
    tokens = sidecar.read_bytes() if sidecar.is_file() else None
    profile = protocol_for_tokens(tokens.decode("utf-8-sig").splitlines()) if tokens is not None else None
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as stream, TemporaryDirectory(prefix=".mix-chunks-", dir=output.parent) as tmp:
        before = os.fstat(stream.fileno())
        rows, eligible, profile = scan(stream, profile)
        target = rows * SELECT_PERCENT // 100
        eligible_count = len(eligible)
        selected = {eligible[i] for i in rng.sample(range(eligible_count), min(target, eligible_count))}
        del eligible
        print(f"[抽样] 总行数 {rows}，可合并 {eligible_count}，目标 {target}，实际选中 {len(selected)}", flush=True)
        stream.seek(0)
        staged = Path(tmp) / "train.jsonl"
        counts = Counter()
        changed = 0
        with staged.open("wb") as writer:
            for number, raw in enumerate(stream, 1):
                if number in selected:
                    try:
                        row = json.loads(raw)
                        seconds = full_seconds(row)
                        widths = group_widths(seconds, len(row["audios"]), rng, protected=protected_turns(row))
                        data = json.dumps(mix_row(row, widths, profile), ensure_ascii=False,
                                          separators=(",", ":"), allow_nan=False).encode("utf-8")
                    except (ValueError, TypeError, IndexError, KeyError) as exc:
                        raise ValueError(f"合并第 {number} 行失败: {exc}") from exc
                    raw = (BOM_UTF8 if raw.startswith(BOM_UTF8) else b"") + data + b"\n"
                    counts.update(w for w in widths if w > 1)
                    changed += 1
                writer.write(raw)
                if number % 50000 == 0:
                    print(f"[写入] 已处理 {number} 行，已合并 {changed} 条录音", flush=True)
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or changed != len(selected):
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
    stats = dict(rows=rows, eligible_rows=eligible_count, target_rows=target, changed_rows=changed,
                 unchanged_rows=rows - changed, merged_groups_by_seconds=dict(sorted(counts.items())), seed=seed)
    print(f"[完成] {output}\n{json.dumps(stats, ensure_ascii=False)}", flush=True)
    return stats


if __name__ == "__main__":
    mix_dataset(INPUT_JSONL, OUTPUT_JSONL, seed=RANDOM_SEED)
