"""Parallel, disk-backed search. A transaction checkpoints one complete input range."""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import dataclass
import multiprocessing as mp
from pathlib import Path
import sqlite3
from threading import Event, Lock, Thread
import time

import orjson

from .sources import CHUNK, Readers, audio_name, outcome, shard_phrases, timed, verify_origin
from . import audit, audit_store


SCHEMA = """
CREATE TABLE IF NOT EXISTS clips(
    id INTEGER PRIMARY KEY, part TEXT, pos INTEGER, aux INTEGER, orig INTEGER,
    grade TEXT, grade_line INTEGER, path TEXT, status TEXT, langs TEXT, speakers INTEGER,
    duration REAL, phrases INTEGER, longest REAL, shortest REAL, gap REAL, overlap INTEGER,
    ctc INTEGER, crossed INTEGER, preview TEXT, shortest_run REAL
);
CREATE TABLE IF NOT EXISTS checkpoints(
    part TEXT PRIMARY KEY, stats TEXT NOT NULL, size INTEGER
);
CREATE TABLE IF NOT EXISTS errors(part TEXT, line INTEGER, reason TEXT);
CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS reviews(
    id INTEGER, target TEXT, label TEXT, note TEXT, created TEXT, details TEXT,
    PRIMARY KEY (id, target)
);
CREATE INDEX IF NOT EXISTS review_time ON reviews(created DESC);
"""
COLUMNS = "id,orig,grade,grade_line,path,status,langs,speakers,duration,phrases,overlap,preview,part"


def connect(file):
    db = sqlite3.connect(file, timeout=60)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA synchronous=NORMAL")
    return db


@dataclass
class Task:
    key: str
    start: int
    end: int
    number: int = 0
    map_start: int = 0
    map_end: int = 0


def tasks(source):
    if source.shards:
        for part in source.plan["parts"]:
            yield Task(part["name"], part["start"], part["end"])
        return

    # Count line breaks in C, leave full records on disk. Only small descriptors
    # cross the multiprocessing queue. The last record need not end in LF.
    number, previous = 1, 0
    with (source.path.open("rb") as src,
          source.provenance.open("rb") if source.provenance else nullcontext() as linked):
        while True:
            start = src.tell()
            chunk = src.read(CHUNK)
            if not chunk:
                break
            if not chunk.endswith(b"\n"):
                chunk += src.readline()
            stop = number + chunk.count(b"\n") + int(not chunk.endswith(b"\n"))
            pos = linked.tell() if linked else 0
            while linked:
                offset = linked.tell()
                raw = linked.readline()
                if not raw:
                    break
                entry = orjson.loads(raw)
                if "pending_line" in entry:
                    continue
                target = entry["timestamped_line"]
                if target < number or target <= previous:
                    raise ValueError(f"来源清单的 timestamped_line 错序或重复 {target}")
                if target >= stop:
                    linked.seek(offset)
                    break
                previous = target
            yield Task(f"line-{number}", start, src.tell(), number, pos, linked.tell() if linked else 0)
            number = stop
        if linked and linked.read(1):
            raise ValueError("来源清单的行号超出时间戳文件")
        if source.total is not None and source.total != number - 1:
            raise ValueError(f"清单应有 {source.total:,} 条，实际有 {number-1:,} 条")


def describe(rid, key, pos, aux, orig, grade, grade_line, path, status, phrases, meta):
    if not phrases:
        raise ValueError("没有可展示的短语")
    langs, speakers, lengths, runs = [], set(), [], []
    gap, end, run_start = 0, 0, 0
    overlap = bool(meta.get("overlap") or meta.get("suspected_overlap")
                   or meta.get("overlap_starts") or "overlap" in path.lower())
    preview, ctc = "", any(r.get("backend") in ("ctc", "mms") for r in meta.get("runs", []))
    for p in phrases:
        lang, start, stop = p["lang"], p["start"], p["end"]
        if p["speaker"] not in (None, "", "—", "?"):
            speakers.add(p["speaker"])
        lengths.append(stop - start)
        if end > start:
            overlap = True
        if len(preview) < 84:
            preview += p["text"]
        if not langs or lang != langs[-1]:
            if langs:
                gap = max(gap, start - end)
                runs.append(end - run_start)
            langs.append(lang)
            run_start = start
        end = stop
        ctc = ctc or p.get("backend") in ("ctc", "mms")
    runs.append(end - run_start)
    return (rid, key, pos, aux, orig, grade, grade_line, path, status, ">".join(langs),
            len(speakers), meta.get("recording_ms") or max(t["end"] for t in phrases),
            len(phrases), max(lengths), min(lengths), gap, int(overlap), int(ctc),
            int(bool(meta.get("changed_turns"))), preview[:84].strip(), min(runs))


def shard_rows(src, task, reader, errors):
    aligned = reader.open(src.aligned(task.key))
    phrases = reader.open(Path(src.plan["phrases"]) / (task.key[0] + ".jsonl"))
    pos = task.start
    overlay = src.plan.get("overlap_overlay")
    while pos < task.end:
        offset = aligned.tell()
        job, ev = reader.pair(src, task.key, offset, pos)
        status = outcome(ev)
        if status == "pending":
            # Some C rows already have missing fields. Keep their source positions
            # in the error report without substituting a neighbouring recording.
            try:
                units = timed(reader.original(src.plan, job))
                if not units:
                    raise ValueError("缺少可展示的旧区间")
            except (KeyError, AttributeError, ValueError, TypeError, IndexError) as exc:
                errors.append((task.key, job["merged_line"], f"待复核，{exc}"[:220]))
                pos = phrases.tell()
                continue
        elif status == "original":
            units = timed(reader.original(src.plan, job))
        else:
            units = shard_phrases(job, ev)
        meta = dict(job, **ev.get("switch_check", {}))
        meta.update(recording_ms=ev.get("recording_ms") or ev.get("duration_ms"),
                    changed_turns=ev.get("native_check", {}).get("changed_turns"),
                    runs=ev.get("runs", []))
        if overlay:
            f = reader.open(Path(overlay["path"]) / job["grade"])
            f.seek(job["grade_line"] - 1)
            bit = f.read(1)
            if not bit:
                raise ValueError("交叠索引过短")
            meta["overlap"] = bool(bit[0])
        yield describe(job["merged_line"], task.key, offset, pos, job.get("original_line"),
                       job["grade"], job["grade_line"], job["audio"], status, units, meta)
        pos = phrases.tell()
    if pos != task.end or aligned.read(1):
        raise ValueError(f"{task.key} 的短语与对齐行数不同")


def file_rows(src, task, reader, errors, batch=None):
    links = {}
    if src.provenance:
        mapping = reader.open(src.provenance)
        mapping.seek(task.map_start)
        while mapping.tell() < task.map_end:
            pos = mapping.tell()
            entry = orjson.loads(mapping.readline())
            if "timestamped_line" in entry:
                links[entry["timestamped_line"]] = (pos, entry)
    stream = reader.open(src.path)
    stream.seek(task.start)
    number = task.number
    while stream.tell() < task.end:
        pos = stream.tell()
        raw = stream.readline()
        if not raw:
            raise ValueError("时间戳文件在读取中缩短")
        link, entry = links.get(number, (None, {}))
        try:
            row = orjson.loads(raw.removeprefix(b"\xef\xbb\xbf"))
            if entry:
                verify_origin(entry, number, row)
            info = dict(entry.get("check", {}), runs=entry.get("runs", []))
            info["overlap"] = info.get("overlap") or row.get("overlap")
            grade = entry.get("grade", "A" if src.final else "?")
            units = timed(row)
            item = describe(number, task.key, pos, link, entry.get("original_line"), grade,
                            entry.get("grade_line"), audio_name(row), entry.get("outcome", "file"),
                            units, info)
        except (KeyError, IndexError, AttributeError, TypeError, ValueError, OverflowError) as exc:
            if entry:
                raise ValueError(f"来源映射或原文异常，第 {number} 行。{exc}") from exc
            errors.append((task.key, number, str(exc)[:220]))
        else:
            if batch is not None:
                batch.add(src.audio_root, number, row, entry, units, grade)
            yield item
        number += 1


def scan(src, task, inspect_audio=False):
    errors = []
    batch = audit.Batch() if inspect_audio else None
    with Readers() as reader:
        rows = list(shard_rows(src, task, reader, errors) if src.shards
                    else file_rows(src, task, reader, errors, batch))
    summary = Counter(rows=len(rows), invalid=len(errors))
    for row in rows:
        langs = row[9].split(">")
        summary.update({
            "grade:" + row[5]: 1, "status:" + row[8]: 1,
            "multi": int(len(langs) > 1), "speaker": int(row[10] > 1),
            "phrases": row[12], "long": int(row[13] > 3000),
            "tiny": int(row[14] < 240), "gap": int(row[15] > 1000),
            "overlap": row[16], "ctc": row[17], "crossed": row[18],
            "brief": int(len(langs) > 1 and row[20] <= 1000),
        })
        summary.update("lang:" + lang for lang in set(langs))
    return rows, errors, summary, batch


def prefetched(tasks_iter, src, workers, stopped, inspect_audio=False):
    # spawn avoids forking the uvicorn event loop, numerical libraries and SQLite connections.
    if workers == 1:
        for task in tasks_iter:
            if stopped.is_set():
                break
            yield task, scan(src, task, inspect_audio)
        return
    count = len(src.plan["parts"]) if src.shards else src.path.stat().st_size // CHUNK + 1
    workers = min(count, workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        queue = deque()
        for task in tasks_iter:
            if stopped.is_set():
                break
            queue.append((task, pool.submit(scan, src, task, inspect_audio)))
            if len(queue) >= workers + 2:
                t, f = queue.popleft()
                yield t, f.result()
        for t, f in queue:
            if stopped.is_set():
                f.cancel()
            else:
                yield t, f.result()


class Catalog:
    def __init__(self, source, state_dir, workers=32, audit_dir=None):
        self.source = source
        if audit_dir and source.shards:
            raise ValueError("专项审听需要导出的 timestamped.jsonl，请使用 --source final 或 --jsonl")
        self.file = Path(state_dir) / (source.key + "-" + source.signature[:20] + ".sqlite3")
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self.counts = Counter()
        self.stop = Event()
        self.lock = Lock()
        self.thread = None
        self.error = ""
        self.done = False
        self.size = 0
        self.total_size = (sum(p["end"] - p["start"] for p in source.plan["parts"])
                           if source.shards else source.path.stat().st_size)
        with closing(connect(self.file)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA + audit_store.SCHEMA)
            self.audit = audit_store.Survey(db, audit_dir)
            self.audit.check_folder(source)
            for row in db.execute("SELECT stats,size FROM checkpoints"):
                self.size += row["size"]
                self.counts.update(orjson.loads(row["stats"]))
            self.done = bool(db.execute("SELECT 1 FROM state WHERE key='done'").fetchone())
            if self.audit.folder:
                self.size = self.audit.size
                ready = self.audit.done and all((self.audit.folder / name).is_file() for name in
                    (*audit_store.EXPORTS.values(), "invalid.jsonl", "report.md", "summary.json"))
                self.done = self.done and ready
                if self.done:
                    print(f"[审听] 复用已完成的 {self.audit.stats['rows']:,} 条及报告 {self.audit.folder}", flush=True)
            elif self.audit.saved and not self.audit.done:
                print("[审听] 仅显示已完成部分，重启时使用 --audit 可继续扫描", flush=True)

    def start(self):
        with self.lock:
            if not self.thread and not self.done:
                self.thread = Thread(target=self.build, daemon=True, name="build-" + self.source.key)
                self.thread.start()

    def progress(self):
        with self.lock:
            return dict(key=self.source.key, title=self.source.title, done=self.done,
                        progress=1 if self.done else self.size/max(self.total_size, 1),
                        total=self.source.total, counts=dict(self.counts), error=self.error,
                        audit=self.audit.status(),
                        started=self.done or self.thread is not None)

    def build(self):
        try:
            with closing(connect(self.file)) as db:
                self._populate(db)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            print(f"[索引失败] {self.source.title} {self.error}", flush=True)

    def _populate(self, db):
        saved = {r[0] for r in db.execute("SELECT part FROM checkpoints")}
        survey = self.audit
        inspecting = bool(survey.folder)
        completed = survey.saved if inspecting else saved
        pending = (t for t in tasks(self.source) if t.key not in completed)
        if inspecting and survey.done:
            pending = iter(())  # Only re-export the reports.
        last = 0
        print(f"[索引] {self.source.title}，复用 {self.counts['rows']:,} 条，最多 {self.workers} 进程", flush=True)
        if inspecting:
            print(f"[审听] 已扫描 {survey.stats['rows']:,} 条，读取音频头和局部能量，输出至 {survey.folder}", flush=True)
        began = time.monotonic()
        initial_size = self.size
        for task, (rows, errors, stats, batch) in prefetched(
                pending, self.source, self.workers, self.stop, inspecting):
            if self.stop.is_set():
                return
            with db:
                if task.key not in saved:
                    db.executemany("INSERT INTO clips VALUES (" + ",".join("?" * 21) + ")", rows)
                    db.executemany("INSERT INTO errors VALUES (?,?,?)", errors)
                    db.execute("INSERT INTO checkpoints VALUES (?,?,?)",
                               (task.key, orjson.dumps(stats), task.end-task.start))
                if batch is not None:
                    survey.store(db, task, batch)
            with self.lock:
                if task.key not in saved:
                    self.counts.update(stats)
                if batch is not None:
                    survey.accept(task, batch)
                self.size += task.end-task.start
            if time.monotonic() - last > 5:
                last = time.monotonic()
                if inspecting:
                    s = survey.stats
                    eta = (self.total_size-self.size) * (last-began) / max(1, self.size-initial_size)
                    print(f"[审听] {s['rows']:,} 条，{self.size/max(self.total_size,1):.1%}，"
                          f"零间隔 {s['event:zero']:,} 处，句号 {s['event:period']:,} 处，"
                          f"近尾 {s['row:tail_close']:,} 条，音频不可读 {s['row:audio_error']:,} 条，"
                          f"预计扫描剩余 {eta/3600:.2f} 小时", flush=True)
                else:
                    print(f"[索引] {self.source.title} {self.counts['rows']:,} 条，"
                          f"{self.size/max(self.total_size,1):.1%}，格式异常 {self.counts['invalid']:,}", flush=True)
        if self.stop.is_set():
            return
        if self.source.stamp() != self.source.signature:
            raise ValueError("建索引时输入文件发生变化，请重启服务读取新版")
        count = self.counts["rows"] + self.counts["invalid"]
        if self.source.total is not None and self.source.total != count:
            raise ValueError(f"预期 {self.source.total:,} 条，实际 {count:,} 条")
        if not self.counts["rows"]:
            raise ValueError("没有可用录音，请检查文件和格式异常列表")
        with db:
            db.execute("INSERT OR REPLACE INTO state VALUES ('done','1')")
        if inspecting:
            survey.publish(db, self.source, self.counts, self.stop)
            if self.stop.is_set():
                return
        with self.lock:
            self.done = True
        print(f"[已就绪] {self.source.title} {self.counts['rows']:,} 条，"
              f"格式异常 {self.counts['invalid']:,} 条，{self.file}", flush=True)
