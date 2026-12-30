"""逐块读取老版 1 秒训练集。词表和读取进度在同一 SQLite 事务中提交。"""

from __future__ import annotations

import os
import sqlite3
from codecs import BOM_UTF8
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import lru_cache
from itertools import islice
from pathlib import Path, PurePosixPath, PureWindowsPath

import orjson

BLOCK_BYTES = 8 << 20
COMMIT_BLOCKS = 8
# v1 lacks the speaker text and offsets needed to relocate hints.
INDEX_VERSION = 2
DB_NAME = f"hints_v{INDEX_VERSION}.sqlite3"


def _identity(source):
    info = source.stat()
    return [INDEX_VERSION, str(source), info.st_size, info.st_mtime_ns]


def _scan(task):
    from entity_match import extract_old

    source, start, end = task
    hits, rows = [], 0
    with source.open("rb") as stream:
        # The block containing the first byte owns the entire record.
        if start:
            stream.seek(start - 1)
            stream.readline()
        while stream.tell() < end:
            raw = stream.readline()
            if not raw:
                raise ValueError("索引期间旧训练集被截断")
            rows += 1
            # A system instruction mentioning "Entity Reference list" is not a hint.
            if b"Entity Reference:" not in raw and b"\\u" not in raw:
                continue
            try:
                row = orjson.loads(raw.removeprefix(BOM_UTF8))
                old = extract_old(row)
                if old is None:
                    continue
                path, n = old["path"], len(old["hints"])
                if not n or not (
                    PurePosixPath(path).is_absolute()
                    or PureWindowsPath(path).is_absolute()
                ):
                    raise ValueError("热词为空或音频路径不是绝对路径")
                if row.get("recast", {}).get("source_audio", path) != path:
                    raise ValueError("音频路径与 recast.source_audio 不一致")
                hits.append((rows, path, n, orjson.dumps(old)))
            except (ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
                return end, rows, [], str(exc)
    return end, rows, hits, None


def _ordered(source, offset, size, workers):
    tasks = (
        (source, start, min(start + BLOCK_BYTES, size))
        for start in range(offset, size, BLOCK_BYTES)
    )
    if workers == 1 or size - offset <= BLOCK_BYTES:
        yield from map(_scan, tasks)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(_scan, task) for task in islice(tasks, workers * 2))
        while pending:
            yield pending.popleft().result()
            task = next(tasks, None)
            if task:
                pending.append(pool.submit(_scan, task))


def _progress(conn, identity):
    with conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS old (line INTEGER, path TEXT PRIMARY KEY, n INTEGER, hints BLOB)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS progress (id INTEGER PRIMARY KEY, source BLOB, "
            "pos INTEGER, rows INTEGER, hint_rows INTEGER, hint_turns INTEGER)"
        )
        conn.execute(
            "INSERT OR IGNORE INTO progress VALUES (1,?,0,0,0,0)",
            (orjson.dumps(identity),),
        )
    saved, pos, rows, hint_rows, hint_turns = conn.execute(
        "SELECT source,pos,rows,hint_rows,hint_turns FROM progress WHERE id=1"
    ).fetchone()
    if orjson.loads(saved) != identity:
        raise ValueError("旧训练集路径、大小、修改时间或索引版本变化，需更换输出目录")
    return pos, rows, hint_rows, hint_turns


def build_index(source: Path, output: Path, workers: int = 32) -> dict:
    """Index only hinted recordings. A repeated full path is permanently ambiguous."""
    if workers < 1:
        raise ValueError("进程数必须为正")
    source = source.resolve(strict=True)
    identity = _identity(source)
    size = identity[2]
    output.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(output / DB_NAME)) as conn:
        pos, rows, hint_rows, hint_turns = _progress(conn, identity)
        print(f"[旧词表] 复用 {rows:,} 行，读取 {source}", flush=True)
        next_log = rows + 50000
        with closing(_ordered(source, pos, size, workers)) as results:
            while group := list(islice(results, COMMIT_BLOCKS)):
                with conn:
                    for end, count, hits, error in group:
                        if error is not None:
                            raise ValueError(f"旧训练集第 {rows + count} 行，{error}")
                        conn.executemany(
                            "INSERT INTO old VALUES (?,?,?,?) ON CONFLICT(path) DO UPDATE "
                            "SET n=old.n+excluded.n, hints=NULL",
                            ((rows + i, path, n, data) for i, path, n, data in hits),
                        )
                        rows += count
                        hint_rows += len(hits)
                        hint_turns += sum(hit[2] for hit in hits)
                    if identity != _identity(source):
                        raise ValueError("索引期间旧训练集发生变化")
                    updated = conn.execute(
                        "UPDATE progress SET pos=?,rows=?,hint_rows=?,hint_turns=? WHERE id=1 AND pos=?",
                        (end, rows, hint_rows, hint_turns, pos),
                    )
                    if updated.rowcount != 1:
                        raise ValueError("旧词表索引正在被其他任务写入")
                    pos = end
                if rows >= next_log or pos == size:
                    print(
                        f"[旧词表] 已读 {rows:,} 行，含提示 {hint_rows:,} 行、{hint_turns:,} 轮",
                        flush=True,
                    )
                    next_log = rows + 50000
        if not hint_turns:
            raise ValueError("旧训练集没有 Entity Reference 词表，请检查旧 train 路径")
        duplicates, turns = conn.execute(
            "SELECT count(*),coalesce(sum(n),0) FROM old WHERE hints IS NULL"
        ).fetchone()
    return {
        "old_rows": rows,
        "old_hint_rows": hint_rows,
        "old_hint_turns": hint_turns,
        "duplicate_paths": duplicates,
        "duplicate_turns": turns,
    }


@lru_cache(maxsize=1)
def _reader(db, pid):
    # Cache by PID too, so a forked worker never uses its parent's connection.
    conn = sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        meta = conn.execute(
            "SELECT source,pos,hint_turns FROM progress WHERE id=1"
        ).fetchone()
        identity = orjson.loads(meta[0]) if meta else None
        if identity and identity[0] != INDEX_VERSION:
            raise ValueError("旧词表索引版本不符，请重新执行 index")
        if not identity or not meta[2] or identity[2] != meta[1]:
            raise ValueError("旧词表索引尚未完成")
    except Exception:
        conn.close()
        raise
    return conn


def lookup(db: Path, path: str) -> tuple[int, dict | None, int] | None:
    """None for absent paths, (first line, None, total hints) for duplicates."""
    conn = _reader(db.absolute(), os.getpid())
    hit = conn.execute("SELECT line,hints,n FROM old WHERE path=?", (path,)).fetchone()
    if hit is None:
        return None
    line, payload, n = hit
    return line, orjson.loads(payload) if payload is not None else None, n
