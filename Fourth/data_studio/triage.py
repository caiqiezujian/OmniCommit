"""Overlay the two completed ASR reports on Studio's existing catalog, by line."""

from __future__ import annotations

import re
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path

import orjson

from zero_asr.report import ERRORS, LABELS, SUSPECT

from .sources import audio_name, fingerprint, load, read_at, sha
from .zero_store import ZeroStore

ACTIONS = ("keep", "drop", "trim_tail", "review")
BUCKETS = ("usable", "filtered", "review")
SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions(
  clip_id INTEGER PRIMARY KEY, bucket TEXT NOT NULL, trimmed INTEGER NOT NULL,
  action TEXT, pos INTEGER, zero BLOB
);
CREATE INDEX IF NOT EXISTS by_bucket ON decisions(bucket, clip_id);
CREATE INDEX IF NOT EXISTS by_trim ON decisions(clip_id) WHERE trimmed=1;
CREATE TABLE IF NOT EXISTS progress(id INTEGER PRIMARY KEY, data BLOB);
"""


def _edges(path, action, total, count):
    pos = previous = seen = 0
    with path.open("rb", buffering=1 << 20) as f:
        for raw in f:
            row = orjson.loads(raw)
            n = row["line"]
            if (
                type(n) is not int
                or not previous < n <= total
                or row["action"] != action
                or not isinstance(row["audio"], str)
                or not row["audio"]
                or not re.fullmatch("[0-9a-f]{64}", row["source_sha256"])
                or not isinstance(row["explanation"], str)
            ):
                raise ValueError(f"{path.name} 的行号、类别或录音信息无效，第 {n} 行")
            if action == "trim_tail":
                trim = row["trim"]
                start, end = trim["keep_audio_ms"]
                if (
                    start != 0
                    or type(end) not in (int, float)
                    or end <= 0
                    or type(trim["keep_blocks"]) is not int
                    or trim["keep_blocks"] < 1
                    or trim["remove_block"] != trim["keep_blocks"] + 1
                    or not isinstance(trim["remove_text"], str)
                ):
                    raise ValueError(f"第 {n} 行去尾范围无效")
            yield n, pos, row
            previous = n
            seen += 1
            pos += len(raw)
    if seen != count:
        raise ValueError(f"{path.name} 数量与汇总不符，读到 {seen:,} 条，应为 {count:,} 条")


def _exclusions(store, total):
    """Only a few hundred rows in the full export. Keep one reason per affected recording."""
    with (
        closing(sqlite3.connect(store.uri, uri=True)) as db,
        store.data.open("rb") as f,
    ):
        last = db.execute("SELECT max(clip_id) FROM positions").fetchone()[0]
        if last and last > total:
            raise ValueError("0 ms 复核行号超出首尾复核范围")
        sql = """SELECT clip_id,idx,pos FROM positions WHERE clip_id IN
                 (SELECT clip_id FROM hits WHERE topic IN ('zero_error','zero_suspect'))
                 ORDER BY clip_id,idx"""
        hits = {}
        for n, i, pos in db.execute(sql):
            r = orjson.loads(read_at(f, pos))
            kind = r["category"]
            if kind not in SUSPECT and kind not in ERRORS:
                continue
            if (n, i) != (r["line"], r["index"]) or n in hits and hits[n]["audio"] != r["audio"]:
                raise ValueError(f"第 {n} 行 0 ms 切换点与索引或音频不匹配")
            hits.setdefault(n, {"category": kind, "audio": r["audio"], "cut_ms": r["cut_ms"]})
        return hits


def _safe_trim(src, row):
    # Rerun jobs already include byte offsets. Validate only these prefixes
    # before offering them as usable, never rescan the entire timestamp file.
    from .triage_export import retained_record

    offset = row["offset"]
    if type(offset) is not int or offset < 0:
        raise ValueError(f"第 {row['line']} 行去尾建议偏移无效")
    raw = read_at(src, offset)
    if sha(raw) != row["source_sha256"]:
        raise ValueError(f"第 {row['line']} 行标注与去尾建议不匹配")
    original = orjson.loads(raw.removeprefix(b"\xef\xbb\xbf"))
    if audio_name(original) != row["audio"]:
        raise ValueError(f"第 {row['line']} 行音频与去尾建议不匹配")
    try:
        retained_record(original, row["trim"])
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError):
        return False
    return True


def _entries(paths, summary, excluded, src):
    for action, path in paths.items():
        for n, pos, row in _edges(path, action, summary["total"], summary["counts"][action]):
            zero = excluded.pop(n, None)
            if zero and zero["audio"] != row["audio"]:
                raise ValueError(f"第 {n} 行首尾复核和 0 ms 复核音频不匹配")
            bucket = {"drop": "filtered", "review": "review"}.get(action, "usable")
            if zero:
                bucket = "filtered"
            elif action == "trim_tail" and "offset" in row and not _safe_trim(src, row):
                bucket = "review"
            yield (
                n,
                bucket,
                int(action == "trim_tail" and bucket == "usable"),
                action,
                pos,
                orjson.dumps(zero) if zero else None,
            )
    for n, zero in excluded.items():
        yield n, "filtered", 0, None, None, orjson.dumps(zero)


def _describe(rid, bucket, row, zero):
    data = {
        "bucket": bucket,
        "action": row.get("action"),
        "reason": row.get("reason", row.get("action")),
        "explanation": row.get("explanation"),
        "source_sha256": row.get("source_sha256"),
        "audio": row.get("audio"),
    }
    for key in ("head", "tail", "second"):
        if key in row:
            value = row[key]
            data[key] = {
                k: value[k]
                for k in (
                    "start_ms",
                    "end_ms",
                    "text",
                    "ref",
                    "track",
                    "blocks",
                    "error",
                )
                if k in value
            }
    if zero:
        point = orjson.loads(zero)
        audio = point.pop("audio")
        if row and row["audio"] != audio:
            raise ValueError(f"第 {rid} 行首尾复核和 0 ms 复核音频不匹配")
        data.update(
            action="drop",
            audio=audio,
            zero=point,
            reason="zero_" + point["category"],
            explanation="0 ms 语种切换 · " + LABELS[point["category"]],
        )
    elif data["action"] == "trim_tail" and bucket == "review":
        data.update(action="review", reason="invalid_prefix", explanation="去尾后正文、标签或时间区间无法核对")
    elif data["action"] == "trim_tail":
        data["trim"] = row["trim"]
    return data


class TriageStore:
    """Sparse offsets only. Every source line absent from decisions is usable without a trim."""

    def __init__(self, audit_dir, source, state_dir):
        root = Path(audit_dir).resolve()
        report = root / "edge_recheck/report"
        folder = Path(state_dir).resolve()
        if folder.is_relative_to(root / "edge_recheck") or folder.is_relative_to(root / "zero_asr"):
            raise ValueError("网站状态目录不能位于复核结果内")
        self.zero = ZeroStore(root / "zero_asr", source, folder)
        self.source_path = source.path
        self.paths = {k: report / (k + ".jsonl") for k in ACTIONS}
        self.files = (report / "summary.json", *self.paths.values(), *self.zero.files)
        self.stamps = tuple(map(fingerprint, self.files))
        key = sha(orjson.dumps([2, self.stamps]))[:24]
        self.file = folder / f"triage-{key}.sqlite3"
        self.uri = self.file.as_uri() + "?mode=ro"
        try:
            summary = load(self.files[0])
            total, counts = summary["total"], summary["counts"]
            if (
                summary["source"] != list(fingerprint(source.path))
                or type(total) is not int
                or total < 0
                or source.total is not None
                and source.total != total
            ):
                raise ValueError("首尾二次复核与当前全量时间戳不匹配")
            if (
                set(counts) != set(ACTIONS)
                or any(type(n) is not int or n < 0 for n in counts.values())
                or sum(counts.values()) != summary["candidates"]
                or total - sum(counts.values()) != summary["untouched"]
                or summary["untouched"] < 0
            ):
                raise ValueError("首尾二次复核汇总数量不符")
            self.status = self._index(summary)
        except sqlite3.IntegrityError as exc:
            raise ValueError("首尾二次复核存在重复录音行号") from exc
        except (
            sqlite3.Error,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            OverflowError,
        ) as exc:
            raise ValueError(f"三分类结果无效。{exc}") from exc
        self.check()

    def _index(self, summary):
        with closing(sqlite3.connect(self.file, timeout=120)) as db, db:
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            saved = db.execute("SELECT data FROM progress WHERE id=1").fetchone()
            if saved:
                return orjson.loads(saved[0])
            total = summary["total"]
            excluded = _exclusions(self.zero, total)
            with self.source_path.open("rb", buffering=65536) as src:
                db.executemany(
                    "INSERT INTO decisions VALUES (?,?,?,?,?,?)",
                    _entries(self.paths, summary, excluded, src),
                )
            counts = dict.fromkeys(BUCKETS, 0)
            counts.update(db.execute("SELECT bucket, count(*) FROM decisions GROUP BY bucket"))
            counts["usable"] = total - counts["filtered"] - counts["review"]
            trimmed = db.execute("SELECT count(*) FROM decisions WHERE trimmed=1").fetchone()[0]
            result = {
                "available": True,
                "total": total,
                "counts": counts,
                "trimmed": trimmed,
            }
            self.check()
            db.execute("INSERT INTO progress VALUES (1,?)", (orjson.dumps(result),))
            return result

    def check(self):
        if self.stamps != tuple(map(fingerprint, self.files)):
            raise ValueError("首尾、0 ms 复核结果或时间戳已改变，请重新启动网站")

    def decisions(self, rid=None):
        """Yield the sparse overlay in physical source order, with evidence for export."""
        self.check()
        sql = "SELECT clip_id,bucket,action,pos,zero FROM decisions"
        if rid is not None:
            sql += " WHERE clip_id=?"
        with closing(sqlite3.connect(self.uri, uri=True)) as db, ExitStack() as stack:
            streams = {}
            for n, bucket, action, pos, zero in db.execute(
                sql + " ORDER BY clip_id", () if rid is None else (rid,)
            ):
                row = {}
                if action:
                    if action not in streams:
                        streams[action] = stack.enter_context(self.paths[action].open("rb"))
                    row = orjson.loads(read_at(streams[action], pos))
                    if row["line"] != n or row["action"] != action:
                        raise ValueError(f"首尾二次复核第 {n} 行与索引不匹配")
                yield n, _describe(n, bucket, row, zero)
        self.check()

    def decision(self, rid, audio, raw):
        if not 1 <= rid <= self.status["total"]:
            raise ValueError(f"录音第 {rid} 行超出复核范围")
        with closing(self.decisions(rid)) as rows:
            pair = next(rows, None)
        if pair is None:
            return {
                "action": "untouched",
                "reason": "untouched",
                "bucket": "usable",
                "explanation": "未进入首尾二次复核，按原标注保留",
            }
        data = pair[1]
        digest = data.pop("source_sha256")
        if data.pop("audio") != audio or digest is not None and sha(raw) != digest:
            raise ValueError(f"第 {rid} 行音频或原始标注与复核结果不匹配")
        return data
