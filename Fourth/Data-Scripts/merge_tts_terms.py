#!/usr/bin/env python3
"""用第二批单人术语 TTS 更新已构建的 1 秒训练集，保留其余训练行。

python3 -u Data-Scripts/merge_tts_terms.py train.jsonl first.jsonl second.jsonl \
    --output datasets/1221/sft_full_v4/train.jsonl --workers 32

第一批只读取“术语”和 audio 来识别旧训练行。第二批使用 term、text、split_text、
audio 和 timestamps 重新重铸。按术语整组替换，同一术语的多条新录音全部保留。
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import recast_1s
import recast_terms_1s
from replace_sft_prompt import publish_new, row_hash, verify_inputs
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.sft_checks import read_tokens


def term_key(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("缺少有效术语")
    # 型号内部的空格、符号及大小写可能有意义。
    return value.strip()


def old_index(source):
    """只保存路径与术语的映射，不把两批长文本或已构建的训练集装入内存。"""
    by_audio = {}
    terms = Counter()
    with source.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            try:
                row = json.loads(raw)
                key = term_key(row["术语"])
                audio = row["audio"]
                if not isinstance(audio, str) or not audio.strip():
                    raise ValueError("缺少 audio")
                # 与 recast_1s 写入的绝对路径一致。无需再打开第一批 WAV。
                path = os.path.normcase(str((source.parent / audio).resolve()))
                if by_audio.setdefault(path, key) != key:
                    raise ValueError(f"同一路径对应不同术语，无法唯一识别 {path}")
                terms[key] += 1
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise ValueError(f"第一批第 {number} 行，{exc}") from exc
    return by_audio, terms


def new_record(row, root, args, *, sidecar):
    """新格式 text 是完整句子，split_text 才是分行文本。"""
    term = term_key(row["term"])
    source = {"术语": term, "句子": row["text"], "audio": row["audio"], "timestamps": row["timestamps"]}
    if "split_text" in row:
        source["text"] = row["split_text"]
    sidecar.update(terms_batch=2, term=term)
    return recast_terms_1s.term_record(source, root, args, sidecar=sidecar)


def process_new(raw, root, args):
    return recast_1s.process_line(raw, root, args, convert=new_record)


def prepare_new(source, staging, args, indexed):
    """先完成第二批全部录音。任何一行出错都不会发布缺失旧术语的新训练集。"""
    counts = Counter()
    with ExitStack() as stack:
        src = stack.enter_context(source.open("rb"))
        dst = stack.enter_context((staging / "new").open("wb"))
        if indexed:
            turns = stack.enter_context((staging / "new_turns").open("wb"))
        results = recast_1s.ordered_results(src, source.parent, args, processor=process_new)
        for line, (payload, _, _, entry, error) in enumerate(results, 1):
            if error is not None:
                raise ValueError(f"第二批第 {line} 行重铸失败，{error}")
            counts[entry["term"]] += 1
            dst.write(payload)
            if indexed:
                entry.update(source="terms", source_line=line, timestamp_line=line)
                turns.write(recast_1s.json_line(entry).encode("utf-8"))
            if line == 1 or line % 1000 == 0:
                print(f"[第二批] 已重铸 {line:,} 条，{len(counts):,} 个术语", flush=True)
    if not counts:
        raise ValueError("第二批没有数据")
    return counts


def train_term(raw, by_audio, root):
    row = json.loads(raw)
    recast = row.get("recast") or {}
    if any(event.get("kind") == "silence_only" for event in recast.get("events", ())):
        return None
    path = recast.get("source_audio")
    if not path:
        path = decode_chunk_ref(row["audios"][0])["path"]
    # build 输出的路径已是绝对路径，避免为几百万条主集记录反复访问文件系统。
    key = os.path.normcase(os.path.normpath(path if os.path.isabs(path) else os.path.join(root, path)))
    term = by_audio.get(key)
    if term is not None and decode_chunk_ref(row["audios"][0])["path"] != path:
        raise ValueError("recast.source_audio 与音频引用不一致")
    return term


def merge_rows(train, index, staging, by_audio, new_terms):
    counts = Counter(rows=0, kept_old=0, removed=0, other=0)
    with ExitStack() as stack:
        src = stack.enter_context(train.open("rb"))
        dst = stack.enter_context((staging / "train").open("wb"))
        if index:
            meta = stack.enter_context(index.open("rb"))
            turns = stack.enter_context((staging / "turns").open("wb"))

        def insert_new():
            with (staging / "new").open("rb") as data:
                shutil.copyfileobj(data, dst, length=1024 * 1024)
            if index:
                with (staging / "new_turns").open("rb") as data:
                    shutil.copyfileobj(data, turns, length=1024 * 1024)

        inserted = False
        for line, raw in enumerate(src, 1):
            counts["rows"] += 1
            try:
                kind = None
                if index:
                    info = meta.readline()
                    entry = json.loads(info) if info else None
                    if not isinstance(entry, dict) or entry.get("train_sha256") != row_hash(raw):
                        raise ValueError(f"{index.name} 与训练行不匹配，请检查是否同一次 build")
                    kind = entry.get("source")
                # 有来源标记时，哪怕主集和旧 TTS 恰好指向相同 WAV，也不动主集。
                key = train_term(raw, by_audio, train.parent) if kind in (None, "terms") else None
                if kind == "terms" and key is None:
                    raise ValueError("第一批清单里找不到这条术语录音，请核对传入的旧 TTS 文件")
            except (ValueError, TypeError, IndexError, KeyError, AttributeError) as exc:
                raise ValueError(f"训练集第 {line} 行，{exc}") from exc

            if kind == "residual" and not inserted:
                insert_new()
                inserted = True
            if key in new_terms:
                counts["removed"] += 1
            else:
                counts["other" if key is None else "kept_old"] += 1
                dst.write(raw if raw.endswith(b"\n") else raw + b"\n")
                if index:
                    turns.write(info if info.endswith(b"\n") else info + b"\n")
            if line == 1 or line % 50000 == 0:
                print(f"[合并] 已读 {line:,} 行，移除重合旧录音 {counts['removed']:,} 条", flush=True)

        if not counts["rows"]:
            raise ValueError("原训练集为空")
        if index and meta.readline():
            raise ValueError(f"{index.name} 比训练集多行")
        if not inserted:
            insert_new()
    return counts


def turns_path(train):
    # 允许在原目录写入自选名称，如 train_v4.jsonl，不覆盖已有 turns.jsonl。
    if train.name == "train.jsonl":
        return train.with_name("turns.jsonl")
    return Path(str(train) + ".turns.jsonl")


def run(args):
    train, first, second = (p.resolve(strict=True) for p in (args.train, args.first, args.second))
    output = args.output.absolute()
    index = turns_path(train)
    if not index.is_file():
        index = train.with_name("turns.jsonl")
    if not index.is_file() or args.no_turns:
        index = None
    inventory = Path(str(train) + ".tokens.txt")
    if not inventory.is_file():
        inventory = train.with_name("token.txt")
    if inventory.is_file() and read_tokens(inventory) != set(recast_1s.POLICY.tokens):
        raise ValueError("原训练集与单人术语的 token 协议不一致")
    sources = [train, first, second] + ([index] if index else [])
    snapshots = {p: p.stat() for p in sources}
    outputs = {"tokens": Path(str(output) + ".tokens.txt"), "report": Path(str(output) + ".merge.json")}
    if output.name == "train.jsonl":
        outputs["vocab"] = output.with_name("token.txt")
    if index:
        outputs["turns"] = turns_path(output)
    outputs["train"] = output
    if output.name in {"turns.jsonl", "token.txt"} or (not index and turns_path(output).exists()):
        raise ValueError("输出与配套文件冲突，请另选路径")
    for target in outputs.values():
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"输出已存在，请指定新路径 {target}")
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"[准备] {args.workers} 进程，索引 {index or '未提供，按完整音频路径匹配'}", flush=True)
    by_audio, old = old_index(first)
    with TemporaryDirectory(prefix=".tts-merge-", dir=output.parent) as tmp:
        staging = Path(tmp)
        new = prepare_new(second, staging, args, index is not None)
        shared = old.keys() & new.keys()
        print(f"[术语] 仅第一批 {len(old)-len(shared):,}，重合 {len(shared):,}，"
              f"仅第二批 {len(new)-len(shared):,}", flush=True)
        stats = merge_rows(train, index, staging, by_audio, new)
        added = sum(new.values())
        total = stats["rows"] - stats["removed"] + added
        report = dict(train=str(train), first=str(first), second=str(second),
                      first_terms=len(old), second_terms=len(new), shared_terms=len(shared),
                      first_only_terms=len(old)-len(shared), second_only_terms=len(new)-len(shared),
                      input_rows=stats["rows"], unchanged_non_terms=stats["other"],
                      kept_old_rows=stats["kept_old"], removed_old_rows=stats["removed"],
                      added_rows=added, output_rows=total, synced_turns=bool(index),
                      tail_policy=args.tail_policy, continuation_gap_ms=args.continuation_gap_ms)
        (staging / "report").write_text(recast_1s.json_line(report), encoding="utf-8")
        for name in ("tokens", "vocab"):
            if name in outputs:
                (staging / name).write_bytes(("\n".join(recast_1s.POLICY.tokens) + "\n").encode())
        verify_inputs(snapshots)
        publish_new([(staging / name, path) for name, path in outputs.items()])
    print(f"[完成] 原 {stats['rows']:,} 行，保留第一批 {stats['kept_old']:,} 条，"
          f"移除旧 {stats['removed']:,} 条，加入新 {added:,} 条，共 {total:,} 行\n{output}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("train", type=Path, help="上一次 build 完成的 train.jsonl")
    parser.add_argument("first", type=Path, help="第一批 TTS 时间戳，含 术语、audio")
    parser.add_argument("second", type=Path, help="第二批 TTS 时间戳，含 term、text、split_text、audio、timestamps")
    parser.add_argument("-o", "--output", type=Path, required=True, help="新训练 JSONL 的完整路径")
    parser.add_argument("--workers", type=int, default=32, help="第二批重铸进程数，默认 32")
    parser.add_argument("--no-turns", action="store_true", help="无配套索引的独立训练集可忽略同目录无关的 turns.jsonl")
    parser.set_defaults(number_format="normalized", legacy=False, focused_prompt=True, language="zh")
    args = recast_1s.parse_recast_args(parser, argv)
    if args.workers < 1 or (os.name == "nt" and args.workers > 61):
        parser.error("进程数必须为正数，Windows 上最多 61")
    try:
        run(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"合并失败，{exc}\n")


if __name__ == "__main__":
    main()
