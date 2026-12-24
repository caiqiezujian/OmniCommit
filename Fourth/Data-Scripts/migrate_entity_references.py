#!/usr/bin/env python3
"""把旧 SFT 的 Entity Reference 迁移到最新训练集，并统一所有行的 system 指令。

python3 -u Data-Scripts/migrate_entity_references.py OLD.jsonl NEW.jsonl -o out/train.jsonl --workers 32
只读 JSONL。按完整路径和精确音频区间对齐，不通过行号、同名 WAV 或相同术语猜测。
"""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, ExitStack
from functools import lru_cache
from itertools import islice
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from replace_sft_prompt import publish_new, rewrite_index, verify_inputs
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.protocol import SPK_CHANGE, WAIT, get_protocol
from fourth_asr.sft_checks import read_tokens, validate_row
from fourth_asr.sft_fillers import inspect_row
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS, audio_user_prefix

POLICY = get_protocol("speaker")
# 保留数字小数点、千分位和术语内部的点。只忽略语句停顿及首尾空白。
PAUSES = re.compile(r"(?<!\d)[,，]|[,，](?!\d)|[。！？!?]|(?<![a-zA-Z0-9])\.|\.(?![a-zA-Z0-9])")


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def source_path(row):
    path = decode_chunk_ref(row["audios"][0])["path"]
    if row.get("recast", {}).get("source_audio", path) != path:
        raise ValueError("source_audio 和首个切片路径不一致")
    return path


def interval(ref, path):
    chunk = decode_chunk_ref(ref)
    if chunk["path"] != path:
        raise ValueError("同一录音的分块路径不一致")
    return [chunk[k] for k in ("start", "end", "input_seconds")]


def extract(row):
    """只保存旧 user 提示、对应音频边界和校验用正文。永远不复制旧答案。"""
    path = source_path(row)
    messages = row["messages"]
    hints = []
    for t, ref in enumerate(row["audios"], 1):
        user = messages[2*t-1]
        if user["role"] != "user":
            raise ValueError(f"第 {t} 轮缺少 user")
        content = user["content"]
        if audio_user_prefix(content, ENTITY_SPEAKER_DIGITS):
            hints.append(dict(turn=t, audio=interval(ref, path), user=content, reply=messages[2*t]["content"]))
    if not hints:
        return None
    # 使用与 clean_sft_fillers 相同的删除规则生成比对候选，只用于识别新版正文。
    edits = {item["turn"]: item["after"] for item in inspect_row(row) if item["before"] != item["after"]}
    for hint in hints:
        hint["clean"] = edits.get(hint["turn"])
    return path, encode(hints), len(hints)


def comparable(reply):
    if reply == WAIT:
        return None
    return tuple(" ".join(PAUSES.sub("", part).split())
                 for part in POLICY.parse_reply(reply).split(SPK_CHANGE))


def match(hint, reply):
    old = hint["reply"]
    if old == reply:
        return "exact"
    if WAIT in (old, reply):
        return "action_changed"
    if old.count(SPK_CHANGE) != reply.count(SPK_CHANGE):
        return "speaker_changed"
    if comparable(old) == comparable(reply):
        return "punctuation"
    if hint["clean"] and comparable(hint["clean"]) == comparable(reply):
        return "filler"
    return "text_changed"


def attach(row, path, hints):
    turns = {tuple(interval(ref, path)): t for t, ref in enumerate(row["audios"], 1)}
    if len(turns) != len(row["audios"]):
        raise ValueError("录音内存在重复时间区间")
    results = []
    for hint in hints:
        t = turns.get(tuple(hint["audio"]))
        status = "interval_changed"
        if t is not None:
            msg = row["messages"][2*t-1]
            status = match(hint, row["messages"][2*t]["content"])
            if status in ("exact", "punctuation", "filler"):
                if msg["content"] == "<audio>":
                    msg["content"] = hint["user"]
                else:
                    status = "already_present" if msg["content"] == hint["user"] else "existing_conflict"
        results.append((hint["turn"], t, status))
    return results


@lru_cache(maxsize=1)
def reader(db):
    # 每个进程只开一条只读连接。建索引阶段结束后数据库不再修改。
    return sqlite3.connect(Path(db).as_uri() + "?mode=ro&immutable=1", uri=True)


def migrate(row, db):
    path = source_path(row)
    system = row["messages"][0]
    if system["role"] != "system" or not isinstance(system["content"], str):
        raise ValueError("缺少首条 system 消息")
    prompt_changed = system["content"] != ENTITY_SPEAKER_DIGITS
    system["content"] = ENTITY_SPEAKER_DIGITS
    hit = reader(db).execute("SELECT line, hints FROM old WHERE path=?", (path,)).fetchone()
    results = []
    old_line = None
    if hit:
        old_line, data = hit
        if data is not None:
            results = attach(row, path, json.loads(data))
    validate_row(row, POLICY.tokens)
    has_hint = any(m["content"] != "<audio>" for m in row["messages"][1:2*len(row["audios"]):2])
    return prompt_changed, old_line, results, has_hint, path if hit else None


def process_batch(group, db):
    output = []
    for number, raw, info in group:
        try:
            row = json.loads(raw)
            if db is None:
                item = extract(row)
                if item:
                    output.append((number, *item))
                continue
            updated, old_line, results, hinted, path = migrate(row, db)
            payload = encode(row) + b"\n" if updated or results else raw
            if info is not None:
                info = rewrite_index(info, raw, payload)
            output.append((number, payload, info, updated, old_line, results, hinted, path))
        except (KeyError, ValueError, IndexError, AttributeError, TypeError, OverflowError) as exc:
            label = "旧干预集" if db is None else "最新训练集"
            raise ValueError(f"{label}第 {number} 行，{exc}") from exc
    return output


def batches(records, pool, workers, db=None):
    pending = deque()
    while group := list(islice(records, 32)):
        if pool is None:
            yield from process_batch(group, db)
        else:
            pending.append(pool.submit(process_batch, group, db))
            if len(pending) >= 2 * workers:
                yield from pending.popleft().result()
    while pending:
        yield from pending.popleft().result()


def records(source, index=None, *, old=False):
    with ExitStack() as stack:
        stream = stack.enter_context(source.open("rb"))
        meta = stack.enter_context(index.open("rb")) if index else None
        for line, raw in enumerate(stream, 1):
            if old:
                if line == 1 or line % 50000 == 0:
                    print(f"[旧集] 已扫描 {line:,} 行", flush=True)
                # 旧 Prompt 中只有 “Entity Reference list”，不能据此把所有行认作有词表。
                if b"Entity Reference:" not in raw and b"\\u" not in raw:
                    continue
            yield line, raw, meta.readline() if meta else None
        if meta and meta.readline():
            raise ValueError("turns.jsonl 比最新训练集多行")


def build_index(source, db, pool, workers):
    counts = Counter(old_hint_rows=0, old_hint_turns=0, duplicate_paths=0)
    with closing(sqlite3.connect(db)) as conn:
        # 临时索引只含命中行，数百万条普通训练行不驻留内存。
        conn.execute("CREATE TABLE old(path TEXT PRIMARY KEY, line INTEGER, hints BLOB, n INTEGER)")
        for line, path, hints, n in batches(records(source, old=True), pool, workers):
            conn.execute("INSERT INTO old VALUES(?,?,?,?) ON CONFLICT(path) DO UPDATE "
                         "SET hints=NULL, n=old.n+excluded.n", (path, line, hints, n))
            counts.update(old_hint_rows=1, old_hint_turns=n)
        conn.commit()
        counts["duplicate_paths"] = conn.execute("SELECT count(*) FROM old WHERE hints IS NULL").fetchone()[0]
    if not counts["old_hint_turns"]:
        raise ValueError("旧文件中没有找到 Entity Reference: 词表，请核对第一个输入")
    print(f"[词表] {counts['old_hint_rows']:,} 行，{counts['old_hint_turns']:,} 轮，"
          f"歧义路径 {counts['duplicate_paths']:,} 个", flush=True)
    return counts


def write_dataset(train, index, folder, db, pool, workers, stats):
    stats.update(train_rows=0, prompt_updated_rows=0, migrated_rows=0, migrated_turns=0,
                 output_hint_rows=0, missing_audio_rows=0, missing_audio_turns=0)
    seen, outcomes, examples = set(), Counter(), {}
    first_hint = None

    def note(reason, **fields):
        saved = examples.setdefault(reason, [])
        if len(saved) < 5:
            saved.append(fields)

    with ExitStack() as files:
        out = files.enter_context((folder / "train").open("wb"))
        if index:
            turns = files.enter_context((folder / "turns").open("wb"))
        source = records(train, index)
        for line, raw, info, updated, old_line, results, hinted, path in batches(source, pool, workers, db):
            if old_line is not None:
                seen.add(old_line)
            migrated = 0
            for before, after, reason in results:
                outcomes[reason] += 1
                migrated += reason in ("exact", "punctuation", "filler")
                note(reason, audio=path, old_line=old_line, old_turn=before, train_line=line, turn=after)
            stats.update(train_rows=1, prompt_updated_rows=int(updated), migrated_rows=int(migrated > 0),
                         migrated_turns=migrated, output_hint_rows=int(hinted))
            if hinted and first_hint is None:
                first_hint = out.tell()
            out.write(raw)
            if index:
                turns.write(info)
            if line == 1 or line % 50000 == 0:
                print(f"[迁移] 最新集 {line:,} 行，已迁移 {stats['migrated_turns']:,} 轮，"
                      f"更新指令 {stats['prompt_updated_rows']:,} 行", flush=True)

    if not stats["train_rows"]:
        raise ValueError("最新训练集为空")
    for path, line, n, ambiguous in reader(db).execute("SELECT path,line,n,hints IS NULL FROM old"):
        if ambiguous:
            note("duplicate_old_path", audio=path, old_line=line)
        elif line not in seen:
            stats.update(missing_audio_rows=1, missing_audio_turns=n)
            note("missing_audio", audio=path, old_line=line)
    return dict(stats, outcomes=dict(outcomes), examples=examples, first_hint_offset=first_hint)


def turns_path(path):
    if path.name == "train.jsonl":
        return path.with_name("turns.jsonl")
    return Path(str(path) + ".turns.jsonl")


def run(args):
    old, train = (p.expanduser().resolve(strict=True) for p in (args.old, args.train))
    output = args.output.expanduser().absolute()
    if old.samefile(train):
        raise ValueError("请分别提供旧干预集和最新训练集")
    index = turns_path(train)
    if not index.is_file():
        index = train.with_name("turns.jsonl")
    if not index.is_file() or args.no_turns:
        index = None
    sources = [old, train] + ([index] if index else [])
    tokens = Path(str(train) + ".tokens.txt")
    if not tokens.is_file():
        tokens = train.with_name("token.txt")
    if tokens.is_file():
        sources.append(tokens)
        if read_tokens(tokens) != set(POLICY.tokens):
            raise ValueError("需要 Fourth speaker 协议训练集")
    snapshots = {p: p.stat() for p in sources}
    destinations = {"tokens": Path(str(output) + ".tokens.txt"),
                    "report": Path(str(output) + ".entities.json")}
    if output.name == "train.jsonl":
        destinations["vocab"] = output.with_name("token.txt")
    if index:
        destinations["turns"] = turns_path(output)
    if output.name in {"token.txt", "turns.jsonl"} or turns_path(output).exists():
        raise ValueError("输出路径与配套文件冲突，请使用新的输出目录")
    destinations["train"] = output
    for path in destinations.values():
        if os.path.lexists(path):
            raise FileExistsError(f"输出已存在，请指定新路径 {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"[开始] {args.workers} 进程，最新训练集索引 {index or '无'}", flush=True)
    with TemporaryDirectory(prefix=".entity-", dir=output.parent) as tmp:
        folder = Path(tmp)
        db = folder / "entities.sqlite"
        with ExitStack() as stack:
            pool = stack.enter_context(ProcessPoolExecutor(args.workers)) if args.workers > 1 else None
            stats = build_index(old, db, pool, args.workers)
            # 子进程在索引提交后才第一次打开它。单进程和主进程也需在清理目录前关闭连接。
            stack.callback(reader.cache_clear)
            stack.enter_context(closing(reader(db)))
            report = write_dataset(train, index, folder, db, pool, args.workers, stats)
        report.update(old=str(old), train=str(train), output_jsonl=str(output.resolve()),
                      synced_turns=bool(index), prompt=ENTITY_SPEAKER_DIGITS)
        (folder / "report").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for name in ("tokens", "vocab"):
            if name in destinations:
                (folder / name).write_bytes(("\n".join(POLICY.tokens) + "\n").encode())
        verify_inputs(snapshots)
        publish_new([(folder / name, target) for name, target in destinations.items()])
    print(f"[完成] 全部 {report['train_rows']:,} 行统一指令，迁移 {report['migrated_turns']:,} 轮，"
          f"新集缺少旧录音 {report['missing_audio_rows']:,} 条，匹配结果 {report['outcomes']}\n{output}")
    if not report["output_hint_rows"]:
        print("[注意] 新训练集没有任何带词表的行，请先核对两批数据的音频路径再训练。")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("old", type=Path, help="带 Entity Reference 的旧训练 JSONL，可以只包含有提示词的录音")
    p.add_argument("train", type=Path, help="最新训练集，保留它的行序、音频、标签及 recast")
    p.add_argument("-o", "--output", required=True, type=Path, help="新 train.jsonl 的完整路径")
    p.add_argument("--workers", type=int, default=32, help="并行进程数，默认 32")
    p.add_argument("--no-turns", action="store_true", help="仅当最新训练集旁的索引与它无关时使用")
    args = p.parse_args(argv)
    if args.workers < 1 or (os.name == "nt" and args.workers > 61):
        p.error("进程数必须为正数，Windows 最多 61")
    try:
        run(args)
    except (ValueError, OSError, sqlite3.Error) as exc:
        p.exit(1, f"[错误] {exc}\n")


if __name__ == "__main__":
    main()
