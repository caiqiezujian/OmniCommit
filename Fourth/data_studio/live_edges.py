"""Incremental Studio index of the atomic result blocks published by edge_asr."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import struct
import threading

import orjson

from .edge_store import TOPICS, validate_edges, validate_source
from .sources import fingerprint, load, sha
from edge_asr import report
from zero_asr.checkpoint import result_file


SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS blocks(
    id INTEGER PRIMARY KEY, size INTEGER, mtime INTEGER, counts BLOB, offsets BLOB
);
CREATE TABLE IF NOT EXISTS hits(
    topic TEXT, clip_id INTEGER, PRIMARY KEY(topic, clip_id)
) WITHOUT ROWID;
"""


class LiveEdgeStore:
    def __init__(self, root, source, state_dir):
        if source.shards:
            raise ValueError("实时首尾复核需要对应的 timestamped.jsonl")
        self.root = Path(root).resolve(strict=True)
        state = Path(state_dir).resolve()
        if state.is_relative_to(self.root):
            raise ValueError("--state-dir 请放在首尾复核任务目录之外")
        marker, path = self.root/"edge_inputs.json", self.root/"plan.json"
        self.inputs = tuple(fingerprint(p) for p in (marker, path, *source.files()))
        try:
            identity, plan = load(marker), load(path)
            validate_source(identity, source)
            self.total, self.width = plan["rows"], identity["block_rows"]
            self.parts = plan["parts"]
            if (plan["identity"] != identity or min(self.total, self.width) < 1 or
                    source.total is not None and self.total != source.total or
                    len(self.parts) != (self.total + self.width - 1) // self.width):
                raise ValueError("首尾复核分片计划与输入不匹配")
            for i, part in enumerate(self.parts):
                if (part["id"] != i or part["first"] != i*self.width + 1 or
                        part["count"] != min(self.width, self.total - i*self.width)):
                    raise ValueError(f"首尾复核分片计划第 {i} 片范围异常")
        except (TypeError, AttributeError, KeyError, IndexError) as exc:
            raise ValueError(f"首尾复核分片计划格式异常。{exc}") from exc
        self.check()
        state.mkdir(parents=True, exist_ok=True)
        key = sha(orjson.dumps(self.inputs))[:24]
        self.file = state / f"live-edges-v1-{key}.sqlite3"
        self.uri = self.file.as_uri() + "?mode=ro"
        self.stop = threading.Event()
        self.thread = None
        self.lock = threading.Lock()
        with closing(sqlite3.connect(self.file)) as db:
            db.executescript(SCHEMA)
            self._snapshot(db)

    def check(self):
        if any(fingerprint(Path(entry[0])) != entry for entry in self.inputs):
            raise ValueError("首尾复核分片计划或源数据已改变，请重新启动网站")

    def _publish(self, counts, error=""):
        n = counts["edge_all"]
        self.status = dict(available=True, live=True, pilot=False, counts=dict(counts),
                           rows=n, total=self.total, done=n == self.total and not error, error=error)

    def _snapshot(self, db):
        counts = Counter(dict.fromkeys(TOPICS, 0))
        cached = {}
        for i, size, mtime, raw in db.execute("SELECT id,size,mtime,counts FROM blocks"):
            tags = orjson.loads(raw)
            cached[i] = ((size, mtime), tags)
            counts.update(tags)
        self._publish(counts)
        return counts, cached

    def _index(self, db, part, stamp):
        offsets, hits, counts = [], [], Counter()
        pos = 0
        for raw, row in report.results(self.root, part):
            if self.stop.is_set():
                return None
            offsets.append(pos)
            pos += len(raw)
            tags = set(report.topics(row["edges"]))
            counts.update(tags)
            hits.extend((tag, row["line"]) for tag in tags)
        if pos != stamp[0] or fingerprint(result_file(self.root, part))[1:] != stamp:
            raise ValueError("读取期间结果发生变化")
        # The hits and all byte offsets for one complete block become visible together.
        with db:
            db.execute("INSERT INTO blocks VALUES (?,?,?,?,?)", (
                part["id"], *stamp, orjson.dumps(counts), struct.pack(f"<{len(offsets)}Q", *offsets)))
            db.executemany("INSERT INTO hits VALUES (?,?)", hits)
        return counts

    def refresh(self):
        """Completed blocks can arrive in any order, including a sparse pilot."""
        self.check()
        with self.lock, closing(sqlite3.connect(self.file, timeout=10)) as db:
            db.execute("PRAGMA synchronous=NORMAL")
            counts, cached = self._snapshot(db)
            # Do not stat every future block on a shared filesystem. The worker
            # writes into a temporary subdirectory and atomically renames a file.
            try:
                with os.scandir(self.root/"blocks") as files:
                    ready = {f.name for f in files if f.is_file(follow_symlinks=False)}
            except FileNotFoundError:
                ready = set()
            error = ""
            for part in self.parts:
                if self.stop.is_set():
                    break
                i = part["id"]
                path = result_file(self.root, part)
                try:
                    stamp = fingerprint(path)[1:] if path.name in ready else None
                except FileNotFoundError:
                    stamp = None
                previous, old = cached.get(i, (None, None))
                if stamp == previous:
                    continue
                if old:
                    # A removed/replaced block must not keep pointing at stale offsets.
                    lo = part["first"]
                    with db:
                        db.execute("DELETE FROM blocks WHERE id=?", (i,))
                        db.executemany("DELETE FROM hits WHERE topic=? AND clip_id BETWEEN ? AND ?",
                                       [(t, lo, lo+part["count"]-1) for t in old])
                    counts.subtract(old)
                    self._publish(counts, error)
                if stamp is None:
                    continue
                try:
                    added = self._index(db, part, stamp)
                except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
                    error = f"第 {i} 片未载入。{exc}"
                else:
                    if added is None:
                        break
                    counts.update(added)
                self._publish(counts, error)

    def points(self, rid, audio):
        self.check()
        if not 1 <= rid <= self.total:
            return []
        i, row = divmod(rid - 1, self.width)
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            cached = db.execute("SELECT size,mtime,offsets FROM blocks WHERE id=?", (i,)).fetchone()
        if not cached:
            return []
        path = result_file(self.root, self.parts[i])
        with path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            if (stat.st_size, stat.st_mtime_ns) != cached[:2]:
                raise ValueError(f"第 {i} 片已变动，请稍后刷新")
            stream.seek(struct.unpack_from("<Q", cached[2], row*8)[0])
            data = orjson.loads(stream.readline())
        if data["line"] != rid:
            raise ValueError(f"首尾复核第 {rid} 行偏移不匹配")
        return validate_edges(data, rid, audio)

    def _watch(self):
        while not self.stop.is_set():
            try:
                self.refresh()
            except (sqlite3.Error, OSError, ValueError) as exc:
                self._publish(self.status["counts"], str(exc))
            if self.stop.wait(10):
                break

    def start(self):
        if not self.thread:
            self.thread = threading.Thread(target=self._watch, name="studio-edges", daemon=True)
            self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=5)
