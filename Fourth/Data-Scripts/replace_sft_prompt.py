#!/usr/bin/env python3
"""把已有 Fourth 训练集的两版 speaker 数字规范化指令替换为强调原语转录的新指令。"""
import argparse
from codecs import BOM_UTF8
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.protocol import PROTOCOLS
from fourth_asr.training_prompt import FOCUSED_SPEAKER_DIGITS, LEGACY_SPEAKER_DIGITS, SPEAKER_DIGITS


def rewrite_line(raw):
    row = json.loads(raw)
    messages = row.get("messages") if isinstance(row, dict) else None
    if not isinstance(messages, list) or not messages or not isinstance(messages[0], dict):
        raise ValueError("缺少 messages[0] system 消息")
    system = messages[0]
    content = system.get("content")
    if system.get("role") != "system" or not isinstance(content, str):
        raise ValueError("messages[0] 必须是含字符串 content 的 system 消息")
    if content not in (LEGACY_SPEAKER_DIGITS, SPEAKER_DIGITS):
        return raw, "already_current" if content == FOCUSED_SPEAKER_DIGITS else "other_prompts"

    system["content"] = FOCUSED_SPEAKER_DIGITS
    line = json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return line + raw[len(raw.rstrip(b"\r\n")):], "replaced"


def row_hash(raw):
    return hashlib.sha256(raw.rstrip(b"\r\n")).hexdigest()


def rewrite_index(meta, original, rewritten):
    if not meta:
        raise ValueError("turns.jsonl 缺少对应记录")
    entry = json.loads(meta)
    if not isinstance(entry, dict) or entry.get("train_sha256") != row_hash(original):
        raise ValueError("turns.jsonl 和训练行不匹配，请核对来源。单独转换拼接后的训练集可用 --no-turns")
    if original == rewritten:
        return meta
    entry["train_sha256"] = row_hash(rewritten)
    return json.dumps(entry, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"


def publish_new(files):
    """Publish sidecars first and the JSONL last, never overwrite another run."""
    created = []
    try:
        for pending, target in files:
            os.link(pending, target)
            created.append(target)
    except BaseException:
        for path in reversed(created):
            path.unlink()
        raise


def verify_inputs(inputs):
    for path, initial in inputs.items():
        current = path.stat()
        if (not os.path.samestat(initial, current) or initial.st_size != current.st_size
                or initial.st_mtime_ns != current.st_mtime_ns):
            raise ValueError(f"处理期间输入文件发生变化，请在写入结束后重新运行 {path}")


def publish_in_place(source, pending, index=None, pending_index=None):
    """Publish the data last and roll back the index on a failed rename."""
    shutil.copymode(source, pending)
    if index is not None:
        backup = pending.parent / "original-turns"
        shutil.copymode(index, pending_index)
        os.link(index, backup)
        os.replace(pending_index, index)
    try:
        os.replace(pending, source)
    except BaseException:
        if index is not None:
            os.replace(backup, index)
        raise


def migrate(source, output=None, *, sync_turns=True):
    source = source.resolve(strict=True)
    destination = source if output is None else output.resolve()
    index = source.with_name("turns.jsonl")
    use_index = sync_turns and index.is_file()
    target_index = destination.with_name("turns.jsonl")
    target_tokens = Path(str(destination) + ".tokens.txt")
    if destination == target_index:
        raise ValueError("turns.jsonl 是配套索引文件名，请为训练集选择其他名称")
    if output is None:
        if index.exists() and not sync_turns:
            raise ValueError("原地替换会使已有 turns.jsonl 失效。使用 --no-turns 时请另存到新目录")
    else:
        for target in (destination, target_tokens, target_index):
            if target.exists():
                raise FileExistsError(f"输出位置已有 {target}，请另选新目录")
    destination.parent.mkdir(parents=True, exist_ok=True)
    counts = dict(rows=0, replaced=0, already_current=0, other_prompts=0)
    inputs = {path: path.stat() for path in ([source, index] if use_index else [source])}
    with TemporaryDirectory(prefix=".sft-prompt-", dir=destination.parent) as staging:
        pending = Path(staging) / "dataset"
        pending_index = Path(staging) / "turns"
        with source.open("rb") as src, pending.open("wb") as dst, \
                (index.open("rb") if use_index else nullcontext()) as old_index, \
                (pending_index.open("wb") if use_index else nullcontext()) as new_index:
            for number, raw in enumerate(src, 1):
                prefix = BOM_UTF8 if number == 1 and raw.startswith(BOM_UTF8) else b""
                if not raw[len(prefix):].strip():
                    if use_index:
                        raise ValueError(f"第 {number} 行为空，无法与 turns.jsonl 对齐")
                    dst.write(raw)
                    continue
                try:
                    body, status = rewrite_line(raw[len(prefix):])
                    rewritten = prefix + body
                    if use_index:
                        new_index.write(rewrite_index(old_index.readline(), raw, rewritten))
                except (ValueError, RecursionError) as exc:
                    raise ValueError(f"第 {number} 行：{exc}") from exc
                dst.write(rewritten)
                counts[status] += 1
                counts["rows"] += 1
                if counts["rows"] % 50_000 == 0:
                    print(f"[进度] 已读 {counts['rows']} 条，已替换 {counts['replaced']} 条", file=sys.stderr, flush=True)
            if use_index and old_index.readline():
                raise ValueError("turns.jsonl 比训练集多行")
        if not counts["rows"]:
            raise ValueError("输入 JSONL 没有数据行")
        verify_inputs(inputs)
        if output is None:
            if counts["replaced"]:
                publish_in_place(source, pending, index if use_index else None, pending_index)
        else:
            files = [(pending_index, target_index)] if use_index else []
            source_tokens = Path(str(source) + ".tokens.txt")
            if not source_tokens.is_file():
                source_tokens = source.with_name("token.txt")
            pending_tokens = Path(staging) / "tokens"
            if source_tokens.is_file():
                shutil.copyfile(source_tokens, pending_tokens)
            elif not counts["other_prompts"]:
                pending_tokens.write_bytes(("\n".join(PROTOCOLS["speaker"].tokens) + "\n").encode())
            if pending_tokens.exists():
                files.append((pending_tokens, target_tokens))
            publish_new([*files, (pending, destination)])
    print(f"[完成] {destination}，替换 {counts['replaced']:,} 条，已是新版 {counts['already_current']:,} 条，"
          f"其他指令保留 {counts['other_prompts']:,} 条，同步索引 {use_index}", file=sys.stderr)
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="现有 train.1000ms.jsonl")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--in-place", action="store_true", help="全部校验成功后替换原文件和配套索引")
    mode.add_argument("--output", type=Path, help="另存的 JSONL 路径，默认写入原目录下的 prompt_v3/，保留文件名")
    parser.add_argument("--no-turns", action="store_true", help="独立拼接的训练集可忽略同目录中无关的 turns.jsonl")
    args = parser.parse_args(argv)
    try:
        output = args.output or args.input.parent / "prompt_v3" / args.input.name
        counts = migrate(args.input, None if args.in_place else output, sync_turns=not args.no_turns)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"替换失败：{exc}\n")
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
