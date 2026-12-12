"""将粘连的 OmniCommit SFT 对象重新分行。只生成新文件，不修改源文件。"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory


SOURCE = Path("/data/yb/Code/OmniCommit/Fourth/datasets/1212/train.1000ms_noise.jsonl")
BLOCK = 1024 * 1024
MAX_RECORD = 16 * BLOCK
SPACE = re.compile(r"[ \t\r\n]+")


def convert(reader, writer, block=BLOCK):
    decoder = json.JSONDecoder()
    counts = Counter()
    carry = ""
    newline = True
    while True:
        chunk = reader.read(block)
        text = carry + chunk
        pos = 0
        while pos < len(text):
            space = SPACE.match(text, pos)
            if space:
                newline |= "\n" in space[0]
                pos = space.end()
                continue
            # 仅在完整对象之外识别错误分隔符。正文里相同的字符原样保留。
            if text[pos] == "\\" and counts["记录"]:
                if chunk and len(text) - pos < 4:
                    break
                sep = next((s for s in (r"\r\n", r"\n") if text.startswith(s, pos)), None)
                if sep:
                    key = f"字面量 {sep}"
                    if not counts[key]:
                        print(f"[发现] 第 {counts['记录']} 条后分隔符为 {sep!r}，"
                              f"字节 {sep.encode().hex(' ')}", flush=True)
                    counts[key] += 1
                    newline = True
                    pos += len(sep)
                    continue
            n = counts["记录"] + 1
            if text[pos] != "{":
                raise ValueError(f"第 {n} 条前有未知内容 {text[pos:pos+24]!r}，停止，未跳过数据")
            try:
                obj, end = decoder.raw_decode(text, pos)
            except json.JSONDecodeError as exc:
                if chunk and len(text) - pos < MAX_RECORD:
                    break  # 单条记录跨读取块边界
                raise ValueError(f"第 {n} 条 JSON 损坏或单条超过限制，"
                                 f"字符 {exc.pos-pos}: {exc.msg}") from exc
            if not all(isinstance(obj.get(k), list) for k in ("audios", "messages")):
                raise ValueError(f"第 {n} 条缺少合法的 audios 或 messages")
            if end - pos > MAX_RECORD or text.find("\n", pos, end) >= 0:
                raise ValueError(f"第 {n} 条过大或对象内部含物理换行，请单独核对")
            if not newline:
                counts["缺少换行"] += 1
            if writer is not None:
                writer.write(text[pos:end])
                writer.write("\n")
            counts["记录"] = n
            if n % 100000 == 0:
                print(f"[进度] {n} 条", flush=True)
            pos = end
            newline = False
        carry = text[pos:]
        if not chunk:
            break
    if not counts["记录"]:
        raise ValueError("没有找到训练记录")
    return dict(counts)


def repair(source, check=False):
    source = source.resolve(strict=True)
    target = source.with_suffix(".fixed.jsonl")
    tokens = Path(str(source) + ".tokens.txt")
    companion = Path(str(target) + ".tokens.txt")
    if check:
        with source.open(encoding="utf-8-sig", newline="") as reader:
            return convert(reader, None)
    if target.exists() or companion.exists():
        raise FileExistsError(f"目标数据或对应 token 文件已存在，拒绝覆盖 {target}")
    before = source.stat()
    with TemporaryDirectory(dir=source.parent, prefix=".repair-sft-") as tmp:
        staged = Path(tmp) / "fixed.jsonl"
        with source.open(encoding="utf-8-sig", newline="") as reader, \
                staged.open("w", encoding="utf-8", newline="\n") as writer:
            stats = convert(reader, writer)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("处理期间源文件发生变化，停止发布")
        if tokens.is_file():
            staged_tokens = Path(tmp) / "tokens"
            shutil.copyfile(tokens, staged_tokens)
            os.link(staged_tokens, companion)
        os.link(staged, target)
    print(f"[输出] {target}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=SOURCE)
    parser.add_argument("--check", action="store_true", help="只检查，不生成新文件")
    options = parser.parse_args()
    print("[完成]", repair(options.source, options.check))
