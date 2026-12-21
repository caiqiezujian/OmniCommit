#!/usr/bin/env python3
"""从原始时间戳中筛出至少两种语种的整条录音。只读标注，不读 WAV，不重铸。"""
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory


# 直接运行 python3 -u Data-Scripts/filter_multilingual.py。改路径只需改这里。
INPUT_JSONL = Path("/data/yb/Code/OmniCommit/Fourth/datasets/timestamps/All_data/Train_data/timestamped.jsonl")
OUTPUT_JSONL = Path("/data/yb/Code/OmniCommit/Fourth/datasets/codeswitch_review/multilingual.jsonl")
WORKERS = 32
PRINT_EVERY = 50_000

# 与 Fourth 的训练数据处理保持一致。所有语种都参与筛选，包括阿语和泰语。
ALIASES = {
    "cmn": "zh", "zho": "zh", "chi": "zh", "eng": "en", "kor": "ko", "jpn": "ja",
    "ara": "ar", "arb": "ar", "tha": "th", "rus": "ru", "fra": "fr", "fre": "fr",
    "deu": "de", "ger": "de", "spa": "es", "por": "pt", "ita": "it",
}
TAG = re.compile(r"<([a-z]{2,3}(?:[-_][a-z0-9]{2,8})*)>(?:\s*<spk\d+>)*([^<>]*)", re.I)


@lru_cache(maxsize=4096)
def language(label):
    code = label.strip().strip("<>").lower().replace("_", "-").split("-", 1)[0]
    if code in {"unk", "und", "mul", "zxx", "spk", "sil", "mix"} or not re.fullmatch("[a-z]{2,3}", code):
        return None
    return ALIASES.get(code, code)


def tagged_languages(text):
    if not isinstance(text, str) or "<" not in text:
        return set()
    return {code for tag, body in TAG.findall(text) if body.strip() and (code := language(tag))}


def blank_part(part):
    text = part.get("text_plain", part.get("text", part.get("source_text")))
    return isinstance(text, str) and not text.strip()


def part_languages(part):
    """优先用细粒度标注，避免把过期的外层语种算成另一门语言。"""
    if not isinstance(part, dict):
        return set()
    codes = set()
    spans = part.get("spans")
    if isinstance(spans, list) and spans:
        complete = True
        for child in spans:
            if isinstance(child, dict) and blank_part(child):
                continue
            found = part_languages(child)
            codes.update(found)
            if not found:
                complete = False
        if complete:
            return codes

    if blank_part(part):
        return codes
    labels = part.get("languages")
    if isinstance(labels, str):
        labels = [labels]
    if isinstance(labels, list):
        codes.update(code for s in labels if isinstance(s, str) and (code := language(s)))
    for key in ("source_text", "text"):
        codes.update(tagged_languages(part.get(key)))
    if not codes and isinstance(part.get("language"), str):
        code = language(part["language"])
        if code:
            codes.add(code)
    return codes


def output_segments(row):
    output = row.get("output")
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except ValueError:
            return []
    segments = output.get("segments") if isinstance(output, dict) else None
    return segments if isinstance(segments, list) else []


def recording_languages(row):
    """旧时间戳可能只有起止时间，按一基 index 补读同段 output，最后才查参考转录。"""
    stamps = row.get("timestamps")
    codes = set()
    missing = []
    if isinstance(stamps, list):
        for index, stamp in enumerate(stamps, 1):
            found = part_languages(stamp)
            if found:
                codes.update(found)
            else:
                missing.append(stamp.get("index", index) if isinstance(stamp, dict) else index)
    unresolved = False
    if missing or not codes:
        segments = output_segments(row)
        for index in missing or range(1, len(segments) + 1):
            found = set()
            if type(index) is int and 1 <= index <= len(segments):
                found = part_languages(segments[index - 1])
            codes.update(found)
            if not found:
                unresolved = True
    if not codes or unresolved:
        reference = set()
        for message in row.get("messages") or []:
            if isinstance(message, dict) and message.get("role") == "assistant":
                reference.update(tagged_languages(message.get("content_original") or message.get("content")))
        if codes.issubset(reference):
            codes.update(reference)
    return codes or part_languages(row)


def has_source_pair(row):
    synthesis = row.get("synthesis")
    clips = synthesis.get("clips") if isinstance(synthesis, dict) else None
    if not isinstance(clips, list):
        return False
    paths = {clip["audio"].strip() for clip in clips
             if isinstance(clip, dict) and isinstance(clip.get("audio"), str)}
    return len(paths - {""}) >= 2


def select_multilingual(row, counts):
    codes = recording_languages(row)
    if len(codes) < 2:
        counts["mono" if codes else "unknown"] += 1
        return False
    counts["source_pair"] += int(has_source_pair(row))
    return True


def filter_block(first_line, lines, select):
    counts = Counter()
    selected = bytearray()
    for number, raw in enumerate(lines, first_line):
        if number == 1:
            raw = raw.removeprefix(b"\xef\xbb\xbf")
        if not raw.strip():
            counts["blank"] += 1
            continue
        try:
            row = json.loads(raw.decode("utf-8"))
            if not isinstance(row, dict):
                raise ValueError("需要 JSON 对象")
            keep = select(row, counts)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"输入第 {number} 行解析失败，{exc}") from exc
        if not keep:
            continue
        counts["selected"] += 1
        # 不重新序列化，保留 audios、timestamps、synthesis 等全部原始字段。
        selected.extend(raw.rstrip(b"\r\n") + b"\n")
    return len(lines), counts, selected


def ordered_blocks(stream, workers, select):
    # 按整行分块，限制在途任务数，大文件无需整体加载，写回顺序与原文件一致。
    pending = deque()
    first = 1
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while lines := stream.readlines(1024 * 1024):
            pending.append(pool.submit(filter_block, first, lines, select))
            first += len(lines)
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        for job in pending:
            yield job.result()


def filter_jsonl(source, destination, workers, select):
    """两轮筛选共用同一套并行读取、原行写入和成功后发布逻辑。"""
    if source.resolve() == destination.resolve() or (destination.exists() and source.samefile(destination)):
        raise ValueError("输入和输出不能是同一个文件")
    counts = Counter()
    scanned = 0
    next_report = PRINT_EVERY
    print(f"[开始] {source}，{workers} 进程", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "selected.jsonl"
        with source.open("rb") as stream, staged.open("wb") as writer:
            for size, stats, data in ordered_blocks(stream, workers, select):
                writer.write(data)
                scanned += size
                counts.update(stats)
                if scanned >= next_report:
                    print(f"[进度] 扫描 {scanned:,} 行，已筛出 {counts['selected']:,} 条", flush=True)
                    next_report += PRINT_EVERY
        staged.replace(destination)
    return scanned, counts


def run(source, destination, workers=WORKERS):
    scanned, counts = filter_jsonl(source, destination, workers, select_multilingual)
    counts["multi"] = counts.pop("selected", 0)
    print(f"[完成] 扫描 {scanned:,} 行，单语 {counts['mono']:,}，多语 {counts['multi']:,}，"
          f"未识别语种 {counts['unknown']:,}，空行 {counts['blank']:,}")
    print(f"[来源] 多语记录中有 {counts['source_pair']:,} 条在 synthesis.clips 中记录了"
          "至少两个不同的原音频地址，未检查文件是否存在")
    print(f"[输出] {destination}")
    return counts


if __name__ == "__main__":
    try:
        run(INPUT_JSONL, OUTPUT_JSONL)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"筛选失败，{exc}") from exc
