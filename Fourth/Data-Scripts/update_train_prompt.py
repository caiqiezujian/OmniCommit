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

from replace_sft_prompt import publish_in_place, row_hash, verify_inputs
from fourth_asr.protocol import PROTOCOLS
from fourth_asr.sft_checks import read_tokens, validate_row
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS, ENTITY_PREFIX


PROMPT = json.dumps(ENTITY_SPEAKER_DIGITS, ensure_ascii=False).encode("utf-8")
TOKENS = PROTOCOLS["speaker"].tokens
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


def prompt_span(raw, row):
    """只定位 JSON 字符串本身，保留数字原写法、缩进、转义和换行。"""
    messages = row.get("messages") if isinstance(row, dict) else None
    first = messages[0] if isinstance(messages, list) and messages else None
    if not isinstance(first, dict) or first.get("role") != "system" or not isinstance(first.get("content"), str):
        raise ValueError("需要 messages[0] 为含字符串 content 的 system 消息")
    if first["content"] == ENTITY_SPEAKER_DIGITS:
        return None
    text = raw.decode("utf-8")
    start = field_start(text, 0, "messages")
    pos = field_start(text, start + 1, "content")
    value, end = DECODER.raw_decode(text, pos)
    if value != first["content"]:
        raise ValueError("system 指令存在歧义，请检查重复键")
    begin = len(text[:pos].encode("utf-8"))
    return begin, begin + len(text[pos:end].encode("utf-8"))


def scan_block(source, start, stop, indexed, check):
    # 每行归属行首所在的块。子进程只返回字节位置和可选校验值，不传送整行音频引用。
    edits, hashes = [], []
    lines = rows = 0
    hints = turns = delta = 0
    first = {}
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
                    if indexed or check:
                        raise ValueError("空行无法对齐训练数据")
                    offset += len(raw)
                    continue
                body = raw[prefix:]
                row = json.loads(body)
                span = prompt_span(body, row)
                if check:
                    row["messages"][0]["content"] = ENTITY_SPEAKER_DIGITS
                    validate_row(row, TOKENS, decode=check == "decode", check_headers=check == "headers")
                    n = sum(m["content"].startswith(ENTITY_PREFIX) for m in row["messages"][1::2])
                    first.setdefault("entity" if n else "plain", offset + delta)
                    hints += bool(n)
                    turns += n
            except Exception as exc:
                return lines, rows, edits, hashes, str(exc), None
            rows += 1
            updated = None
            if span is not None:
                a, b = prefix + span[0], prefix + span[1]
                edits.append((offset + a, offset + b))
                delta += len(PROMPT) - (b - a)
                if indexed:
                    updated = row_hash(raw[:a] + PROMPT + raw[b:])
            if indexed:
                hashes.append((row_hash(raw), updated))
            offset += len(raw)
    return lines, rows, edits, hashes, None, (hints, turns, delta, first)


def blocks(source, size, workers, indexed, check):
    starts = iter(range(0, size, BLOCK))
    if workers == 1 or size <= BLOCK:
        for start in starts:
            yield scan_block(source, start, start + BLOCK, indexed, check)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def submit(start):
            return pool.submit(scan_block, source, start, start + BLOCK, indexed, check)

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


def update(source, workers=32, sync_turns=True, *, check=None):
    source = source.resolve(strict=True)
    index = source.with_name("turns.jsonl")
    specific = Path(str(source) + ".turns.jsonl")
    if source.name != "train.jsonl" and specific.is_file():
        index = specific
    if source == index:
        raise ValueError("请指定训练 JSONL 文件")
    indexed = sync_turns and index.is_file()
    inputs = {p: p.stat() for p in ([source, index] if indexed else [source])}
    token_path = Path(str(source) + ".tokens.txt")
    token_bytes = ("\n".join(TOKENS) + "\n").encode()
    if check:
        existing = token_path if token_path.exists() else source.with_name("token.txt")
        if existing.exists():
            inputs[existing] = existing.stat()
            if read_tokens(existing) != set(TOKENS):
                raise ValueError(f"协议文件与 speaker 训练数据不符，{existing}")
            token_bytes = existing.read_bytes()
    size = inputs[source].st_size
    began = last = monotonic()
    lines = rows = changed = 0
    hints = turns = delta = 0
    offsets = {}
    print(f"[开始] {source}，{size / 2**30:.2f} GiB，最多 {workers} 进程，同步索引 {indexed}", flush=True)
    with TemporaryDirectory(prefix=".train-prompt-", dir=source.parent) as temp:
        pending, paired = Path(temp) / "train", Path(temp) / "turns"
        with source.open("rb", buffering=BLOCK) as src, pending.open("wb", buffering=BLOCK) as dst, \
                (index.open("rb") if indexed else nullcontext()) as meta, \
                (paired.open("wb") if indexed else nullcontext()) as updated:
            for part, result in enumerate(blocks(source, size, workers, indexed, check), 1):
                count, valid, edits, hashes, error, stats = result
                if error is not None:
                    raise ValueError(f"第 {lines + count} 行，{error}")
                hinted, references, difference, first = stats
                for kind, pos in first.items():
                    offsets.setdefault(kind, pos + delta)
                hints += hinted
                turns += references
                delta += difference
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
        if check and not token_path.exists():
            with token_path.open("xb") as f:
                f.write(token_bytes)
        if changed:
            publish_in_place(source, pending, index if indexed else None, paired)
        if check:
            status = source.stat()
            report = dict(source=str(source), source_size=status.st_size, source_mtime_ns=status.st_mtime_ns,
                          rows=rows, updated=changed, entity_rows=hints, entity_turns=turns,
                          first_offsets=offsets, audio_check=check, prompt=ENTITY_SPEAKER_DIGITS)
            audit = Path(temp) / "report"
            audit.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            audit.replace(str(source) + ".preflight.json")
            print(f"[预检通过] 热词 {hints:,} 条 / {turns:,} 轮，普通 {rows-hints:,} 条，音频检查 {check}")
            if changed or (source.parent / "train.cache").exists():
                print("[提示] 新数据请重新构建 Cache，已有 train.cache 不会被删除或覆盖。")
    print(f"[完成] 共 {rows:,} 条，原地更新 {changed:,} 条，已是最新 {rows-changed:,} 条，"
          f"耗时 {monotonic()-began:.1f} 秒", flush=True)


def main(preflight=False):
    parser = argparse.ArgumentParser(description="统一热词 Prompt 并检查 SFT 数据，默认检查所有音频文件头。" if preflight else __doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("train", type=Path)
    parser.add_argument("--workers", type=int, default=32, help="最大扫描进程数，默认 32")
    parser.add_argument("--no-turns", action="store_true", help="仅用于同目录索引与本训练集无关的情况，保留该索引原样")
    if preflight:
        parser.add_argument("--audio", choices=["headers", "decode", "none"], default="headers",
                            help="headers 读取文件头，decode 逐块解码，none 只检查数据格式")
    args = parser.parse_args()
    if args.workers < 1 or (sys.platform == "win32" and args.workers > 61):
        parser.error("--workers 必须为正整数，Windows 上最多 61")
    try:
        update(args.train, args.workers, not args.no_turns, check=args.audio if preflight else None)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"检查或更新失败，{exc}\n")


if __name__ == "__main__":
    main()
