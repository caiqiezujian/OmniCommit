#!/usr/bin/env python3
"""Replace the previous Fourth speaker/digits system prompt in a finished training JSONL."""
import argparse
from codecs import BOM_UTF8
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.training_prompt import LEGACY_SPEAKER_DIGITS, SPEAKER_DIGITS


def rewrite_line(raw):
    row = json.loads(raw)
    messages = row.get("messages") if isinstance(row, dict) else None
    if not isinstance(messages, list) or not messages or not isinstance(messages[0], dict):
        raise ValueError("缺少 messages[0] system 消息")
    system = messages[0]
    content = system.get("content")
    if system.get("role") != "system" or not isinstance(content, str):
        raise ValueError("messages[0] 必须是含字符串 content 的 system 消息")
    if content != LEGACY_SPEAKER_DIGITS:
        return raw, "already_current" if content == SPEAKER_DIGITS else "other_prompts"

    system["content"] = SPEAKER_DIGITS
    line = json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return line + raw[len(raw.rstrip(b"\r\n")):], "replaced"


def migrate(source, output=None):
    source = source.resolve(strict=True)
    destination = source if output is None else output.absolute()
    if output is not None and destination.exists():
        raise FileExistsError(f"输出已存在；原地更新请使用 --in-place：{destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    counts = dict(rows=0, replaced=0, already_current=0, other_prompts=0)
    with TemporaryDirectory(prefix=".sft-prompt-", dir=destination.parent) as staging:
        pending = Path(staging) / "dataset"
        with source.open("rb") as src, pending.open("wb") as dst:
            initial = os.fstat(src.fileno())
            for number, raw in enumerate(src, 1):
                if number == 1 and raw.startswith(BOM_UTF8):
                    dst.write(BOM_UTF8)
                    raw = raw[len(BOM_UTF8):]
                if not raw.strip():
                    dst.write(raw)
                    continue
                try:
                    rewritten, status = rewrite_line(raw)
                except (ValueError, RecursionError) as exc:
                    raise ValueError(f"第 {number} 行：{exc}") from exc
                dst.write(rewritten)
                counts[status] += 1
                counts["rows"] += 1
                if counts["rows"] % 50_000 == 0:
                    print(f"[进度] 已读 {counts['rows']} 条，已替换 {counts['replaced']} 条", file=sys.stderr, flush=True)
        if not counts["rows"]:
            raise ValueError("输入 JSONL 没有数据行")
        current = source.stat()
        same_revision = (os.path.samestat(initial, current) and initial.st_size == current.st_size
                         and initial.st_mtime_ns == current.st_mtime_ns)
        if not same_revision:
            raise ValueError("处理期间输入文件发生变化，请在其写入结束后重新运行")
        if output is None:
            if counts["replaced"]:
                shutil.copymode(source, pending)
                os.replace(pending, source)
        else:
            source_tokens = Path(str(source) + ".tokens.txt")
            dest_tokens = Path(str(destination) + ".tokens.txt")
            if dest_tokens.exists():
                raise FileExistsError(f"输出的 token 清单已存在：{dest_tokens}")
            linked_tokens = False
            if source_tokens.is_file():
                pending_tokens = Path(staging) / "tokens"
                shutil.copyfile(source_tokens, pending_tokens)
                os.link(pending_tokens, dest_tokens)
                linked_tokens = True
            try:
                os.link(pending, destination)  # Publish last, without overwriting another run.
            except OSError:
                if linked_tokens:
                    dest_tokens.unlink()
                raise
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="现有 train.1000ms.jsonl")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--in-place", action="store_true", help="全部读取成功后原子替换输入文件")
    mode.add_argument("--output", type=Path, help="写到新的 JSONL，并复制已有的 .tokens.txt")
    args = parser.parse_args(argv)
    try:
        counts = migrate(args.input, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"替换失败：{exc}\n")
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
