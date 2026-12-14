#!/usr/bin/env python3
"""将成功译文按原始训练行号写入等行数的新 SFT 数据，供 Fourth 训练模板屏蔽译文正文。

在仓库根目录执行 python3 Fourth/Data-Scripts/build_history_intervention.py
也可依次指定原始 train.jsonl、translated.jsonl 和新输出 JSONL，末尾可加 --workers 32。
输入必须是规划翻译时的完整训练集，不能用 sampled_train.jsonl 或重新洗牌后的文件。
"""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.protocol import DIRECT, SPK_CHANGE
from fourth_asr.sft_checks import read_tokens, validate_row


# 与 translate_pipeline.py 使用同一份训练集。原始 JSONL、音频、翻译结果都不会被覆盖。
TRAIN_JSONL = Path("/data/yb/Code/OmniCommit/Fourth/datasets/1214/train.jsonl")
TRANSLATED_JSONL = TRAIN_JSONL.parent / "translation_15pct_16x16/translated.jsonl"
OUTPUT_JSONL = TRAIN_JSONL.parent / "train.intervention.jsonl"
WORKERS = 32
BATCH_BYTES = 2 * 1024 * 1024
LANGUAGES = frozenset("zh en ko ja ru fr de it es pt ar th".split())


def translation_rows(stream):
    """合并结果按 train_line 递增，超时和失败留下的间断无需补齐。"""
    last_line = last_id = 0
    for number, raw in enumerate(stream, 1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
            if not isinstance(item, dict):
                raise ValueError("需要 JSON 对象")
            line = item.get("train_line")
            if type(line) is not int or line <= last_line:
                raise ValueError("train_line 必须为严格递增的正整数，不能重复或乱序")
            last_line = line
            if "sample_id" in item:
                idx = item["sample_id"]
                if type(idx) is not int or idx <= last_id:
                    raise ValueError("sample_id 必须严格递增")
                last_id = idx
        except ValueError as exc:
            raise ValueError(f"译文文件第 {number} 行: {exc}") from exc
        yield item
    if not last_line:
        raise ValueError("译文文件中没有成功记录")


def apply_translation(row, item, tokens):
    """只接受连续的 1～3 个 DIRECT，可跨 WAIT，后接一轮未修改的原语 DIRECT。"""
    if not isinstance(row, dict) or "history_intervention" in row:
        raise ValueError("请使用未干预过的原始训练行")
    src, dst = item["source_lang"], item["target_lang"]
    languages = item.get("languages", [src])
    if (src not in LANGUAGES or dst not in LANGUAGES or not isinstance(languages, list)
            or src not in languages or set(languages).intersection({"ar", "th"})):
        raise ValueError("翻译语种不合法")
    turns, changes = item["translation_turns"], item["speaker_change_turns"]
    texts, values, recovery = item["texts"], item["translations"], item["recovery_turn"]
    row["history_intervention"] = dict(source_lang=src, target_lang=dst,
                                       masked_turns=turns, recovery_turn=recovery)
    # 与训练模板共用轮次校验，先验证原有 DIRECT、WAIT、换人标签和音频引用。
    validate_row(row, tokens, allow_header_lookup=True)
    if decode_chunk_ref(row["audios"][0])["path"] != item.get("source_audio"):
        raise ValueError("source_audio 与音频引用不符")
    messages = row["messages"]
    if any(msg.get("loss") is False or "loss_scale" in msg for msg in messages[2::2]):
        raise ValueError("训练行已有自定义损失设置")
    if (not all(isinstance(v, list) for v in (changes, texts, values))
            or len(texts) != len(turns) or len(values) != len(turns) or any(type(t) is not int for t in changes)):
        raise ValueError("translation_turns、正文数量或 speaker_change_turns 不匹配")

    def reply(t):
        return messages[2 * t]["content"]

    if [t for t in turns if reply(t).startswith(DIRECT + SPK_CHANGE)] != changes:
        raise ValueError("speaker_change_turns 与原始换人位置不符")
    for t, text in zip(turns + [recovery], texts + [item["recovery_text"]]):
        prefix = DIRECT + SPK_CHANGE if reply(t).startswith(DIRECT + SPK_CHANGE) else DIRECT
        if (not isinstance(text, str) or not text.strip() or "<" in text or ">" in text
                or reply(t) != prefix + text):
            raise ValueError(f"第 {t} 轮原文或 recovery_text 不匹配")
    for t, value in zip(turns, values):
        if not isinstance(value, str) or not value.strip() or "<" in value or ">" in value:
            raise ValueError(f"第 {t} 轮译文为空或含有保留标记")
        messages[2 * t]["content"] = DIRECT + (SPK_CHANGE if t in changes else "") + value


def rewrite_batch(edits, tokens):
    result = []
    for index, raw, item in edits:
        try:
            row = json.loads(raw)
            apply_translation(row, item, tokens)
            updated = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
            result.append((index, updated + b"\n", len(item["translation_turns"]),
                           f"{item['source_lang']}->{item['target_lang']}"))
        except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
            raise ValueError(f"训练集第 {item['train_line']} 行: {exc}") from exc
    return result


def batches(train, translations):
    # 物理行号包括空行，和 translate_pipeline.py 的分块解析一致。
    item = next(translations)
    lines, edits, size = [], [], 0
    for number, raw in enumerate(train, 1):
        if b'"history_intervention"' in raw and "history_intervention" in json.loads(raw):
            raise ValueError(f"训练集第 {number} 行已含 history_intervention，请使用原始训练集")
        if item and item["train_line"] == number:
            edits.append((len(lines), raw, item))
            item = next(translations, None)
        lines.append(raw)
        size += len(raw)
        if size >= BATCH_BYTES:
            yield lines, edits
            lines, edits, size = [], [], 0
    if item:
        raise ValueError(f"train_line={item['train_line']} 超出训练集范围")
    if lines:
        yield lines, edits


def ordered_batches(source, workers, tokens):
    # 只把命中的训练行发给子进程。限制预取块数，按输入顺序回收，避免整份数据常驻内存。
    executor = (ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
                if workers > 1 else nullcontext(None))
    with executor as pool:
        pending = deque()
        for lines, edits in source:
            if pool is None:
                yield lines, rewrite_batch(edits, tokens)
                continue
            pending.append((lines, pool.submit(rewrite_batch, edits, tokens) if edits else None))
            if len(pending) >= workers * 2:
                rows, task = pending.popleft()
                yield rows, task.result() if task else []
        while pending:
            rows, task = pending.popleft()
            yield rows, task.result() if task else []


def build_dataset(train_jsonl, translated_jsonl, output_jsonl, *, workers=WORKERS, tokens_file=None):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers 必须是正整数")
    train, translated, output = (Path(p).expanduser().absolute() for p in
                                 (train_jsonl, translated_jsonl, output_jsonl))
    token_path = Path(tokens_file).expanduser() if tokens_file else Path(str(train) + ".tokens.txt")
    tokens = read_tokens(token_path)
    token_data = token_path.read_bytes()
    token_out = Path(str(output) + ".tokens.txt")
    report = output.parent / "intervention_stats.json"
    if output == report:
        raise ValueError("输出训练集与统计文件不能同名")
    for path in (output, token_out, report):
        if os.path.lexists(path):
            raise FileExistsError(f"文件已存在，请选择新输出目录: {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"[构建] {train}，{workers} 进程，译文 {translated}", flush=True)
    first = {"first_intervention_offset": None, "first_plain_offset": None}
    count = changed = masked = 0
    directions = Counter()
    with TemporaryDirectory(prefix=".history-", dir=output.parent) as temp:
        stage = Path(temp)
        with train.open("rb") as src, translated.open("rb") as data, (stage / output.name).open("wb") as writer:
            blocks = batches(src, translation_rows(data))
            for lines, updates in ordered_batches(blocks, workers, tokens):
                indices = set()
                for index, raw, width, direction in updates:
                    indices.add(index)
                    lines[index] = raw
                    masked += width
                    directions[direction] += 1
                changed += len(updates)
                for i, raw in enumerate(lines):
                    if not raw.isspace():
                        key = "first_intervention_offset" if i in indices else "first_plain_offset"
                        if first[key] is None:
                            first[key] = writer.tell()
                        count += 1
                        if count % 50000 == 0:
                            print(f"[进度] {count:,} 行，干预 {changed:,} 行，屏蔽 {masked:,} 轮正文", flush=True)
                    writer.write(raw)
        stats = dict(output_jsonl=str(output), train_rows=count, intervention_rows=changed,
                     unchanged_rows=count - changed, masked_turns=masked, directions=dict(directions), **first)
        (stage / report.name).write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (stage / token_out.name).write_bytes(token_data)
        # 所有校验通过后才发布，主文件最后出现。硬链接不会替换并发任务先写出的文件。
        published = []
        try:
            for dest in (token_out, report, output):
                os.link(stage / dest.name, dest)
                published.append(dest)
        except OSError:
            for dest in published:
                if dest.samefile(stage / dest.name):
                    dest.unlink()
            raise
    print(f"[完成] {count:,} 行，干预 {changed:,} 行，屏蔽 {masked:,} 轮正文，输出 {output}", flush=True)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path, nargs="?", default=TRAIN_JSONL)
    parser.add_argument("translated", type=Path, nargs="?", default=TRANSLATED_JSONL)
    parser.add_argument("output", type=Path, nargs="?", default=OUTPUT_JSONL)
    parser.add_argument("--workers", type=int, default=WORKERS, help="校验并替换历史正文的 CPU 进程数，默认 %(default)s")
    parser.add_argument("--tokens-file", type=Path, help="默认读取 TRAIN_JSONL.tokens.txt")
    args = parser.parse_args(argv)
    try:
        build_dataset(args.train, args.translated, args.output, workers=args.workers, tokens_file=args.tokens_file)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
