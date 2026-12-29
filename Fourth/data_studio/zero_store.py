"""Read completed zero-gap ASR results through a resumable, offset-only Studio index."""
from __future__ import annotations

from contextlib import closing
from itertools import groupby
import os
from pathlib import Path
import sqlite3

import orjson

from .sources import fingerprint, load, sha
from zero_asr.compare import REASONS
from zero_asr.report import ERRORS, LABELS

TOPICS = ("zero_all", "zero_suspect", "zero_early", "zero_late", "zero_review",
          "zero_uncertain", "zero_ok", "zero_error")
TAGS = {
    "suspect_early": ["zero_suspect", "zero_early"],
    "suspect_late": ["zero_suspect", "zero_late"],
    "review": ["zero_review"], "uncertain": ["zero_uncertain"], "consistent": ["zero_ok"],
    **{k: ["zero_error"] for k in ERRORS},
}
CHECKPOINT_ROWS = 20000
SCHEMA = """
CREATE TABLE IF NOT EXISTS hits(topic TEXT, clip_id INTEGER, PRIMARY KEY(topic,clip_id)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS positions(clip_id INTEGER, idx INTEGER, pos INTEGER,
                                    PRIMARY KEY(clip_id,idx)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS progress(id INTEGER PRIMARY KEY, data BLOB);
"""


def _validate(row):
    n, i, t, category = row["line"], row["index"], row["cut_ms"], row["category"]
    if (type(n) is not int or type(i) is not int or min(n, i) < 1 or
            type(t) not in (int, float) or t <= 0 or category not in TAGS
            or not isinstance(row["audio"], str) or not row["audio"]):
        raise ValueError("0 ms 复核行号、切换点或类别无效")
    if row["track"] not in ("clean", "mix", "source", "unavailable") or (
            row["track"] == "unavailable" and category not in ERRORS):
        raise ValueError(f"第 {n} 行 0 ms 复核音轨无效")
    a, b = row["left"], row["right"]
    # cut_ms is exact. Cropped sample endpoints can differ from it by rounding.
    if (not 0 <= a["start_ms"] < a["end_ms"] == b["start_ms"] < b["end_ms"]
            or abs(a["end_ms"] - t) > 1 or a["last"] + 1 != b["first"]
            or not a["lang"] or not b["lang"] or a["lang"] == b["lang"]):
        raise ValueError(f"第 {n} 行 0 ms 复核窗口无效")
    for side in (a, b):
        if (not isinstance(side["ref"], str)
                or category not in ERRORS and not isinstance(side.get("text"), str)):
            raise ValueError(f"第 {n} 行 0 ms 复核参考或识别结果无效")
    if not isinstance(row.get("reasons", []), list):
        raise ValueError(f"第 {n} 行 0 ms 复核原因无效")
    return ["zero_all", *TAGS[category]]


def _public(row):
    row["zero_topics"] = _validate(row)
    row["reason_text"] = "，".join(REASONS.get(k, k) for k in row.get("reasons", [])) or LABELS[row["category"]]
    # Playback must resolve through Recording.tracks. File-open errors can also
    # contain paths outside the catalog, so keep the raw diagnostics on disk.
    row.pop("path", None)
    row.pop("clean_audio", None)
    if row.get("warning"):
        row["warning"] = ("主音轨不可用，按审听时长校验干声" if row["track"] == "clean"
                          else "干声不可用，转录使用混音")
    if row["category"] == "audio_error":
        row["detail"] = LABELS["audio_error"]
    return row


def _scan(db, path, state, total):
    """Only checkpoint at a recording boundary, including after a multi-point row."""
    with path.open("rb", buffering=1 << 20) as f:
        f.seek(state["offset"])
        records = ((orjson.loads(raw), len(raw)) for raw in f)
        for n, group in groupby(records, key=lambda r: r[0]["line"]):
            if n <= state["last"] or total is not None and n > total:
                raise ValueError(f"0 ms 复核行号乱序或超出范围，第 {n} 行")
            seen, kinds, previous = set(), set(), 0
            for row, size in group:
                topics = _validate(row)
                i, kind = row["index"], row["category"]
                if i <= previous:
                    raise ValueError(f"第 {n} 行 0 ms 复核切换点重复或乱序")
                previous = i
                if not state["relative"]:
                    state["relative"] = any(not os.path.isabs(p) for p in
                                            (row["audio"], row.get("clean_audio")) if p)
                db.execute("INSERT INTO positions VALUES (?,?,?)", (n, i, state["offset"]))
                state["offset"] += size
                state["categories"][kind] += 1
                kinds.add(kind)
                for key in topics:
                    state["points"][key] += 1
                    seen.add(key)
            db.executemany("INSERT INTO hits VALUES (?,?)", ((key, n) for key in seen))
            for key in seen:
                state["counts"][key] += 1
            for key in kinds:
                state["rows_by_category"][key] += 1
            state["last"] = n
            if state["counts"]["zero_all"] % CHECKPOINT_ROWS == 0:
                db.execute("INSERT OR REPLACE INTO progress VALUES (1,?)", (orjson.dumps(state),))
                db.commit()
                print(f"[0 ms 复核] 已索引 {state['points']['zero_all']:,} 处", flush=True)


class ZeroStore:
    def __init__(self, root, source, state_dir):
        if source.shards:
            raise ValueError("0 ms 复核需要对应的 timestamped.jsonl")
        root = Path(root).resolve()
        self.data = root / "full/all.jsonl"
        inputs, report = root / "inputs.json", root / "full/summary.json"
        self.files = (inputs, report, self.data, source.path)
        self.stamps = tuple(map(fingerprint, self.files))
        folder = Path(state_dir).resolve()
        if folder.is_relative_to(root):
            raise ValueError("网站状态目录不能位于 0 ms 复核结果目录内")
        folder.mkdir(parents=True, exist_ok=True)
        key = sha(orjson.dumps([2, self.stamps]))[:24]
        self.file = folder / f"zero-{key}.sqlite3"
        self.uri = self.file.as_uri() + "?mode=ro"
        try:
            identity, summary = load(inputs), load(report)
            if (identity["version"] != 1 or identity["timestamps"] != list(fingerprint(source.path))
                    or summary["timestamps"] != str(source.path) or summary["pilot"] is not False
                    or summary["events_file"] != identity["events"][0]):
                raise ValueError("0 ms 复核与完整时间戳、音频根目录或筛选清单不匹配")
            self.status = self._index(summary, source.total, identity["audio_root"] == str(source.audio_root))
        except (sqlite3.Error, KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
            raise ValueError(f"无法读取 0 ms 复核结果。{exc}") from exc
        self.check()

    def _index(self, summary, total, same_root):
        with closing(sqlite3.connect(self.file, timeout=60)) as db, db:
            db.executescript(SCHEMA)
            record = db.execute("SELECT data FROM progress WHERE id=1").fetchone()
            state = orjson.loads(record[0]) if record else dict(
                last=0, offset=0, relative=False, counts=dict.fromkeys(TOPICS, 0), points=dict.fromkeys(TOPICS, 0),
                categories=dict.fromkeys(TAGS, 0), rows_by_category=dict.fromkeys(TAGS, 0))
            if not state.get("done"):
                _scan(db, self.data, state, total)
            if not same_root and state["relative"]:
                raise ValueError("0 ms 复核包含相对路径，音频根目录不匹配，请核对 --audio-root")
            counts, points = state["counts"], state["points"]
            rows, events = counts["zero_all"], points["zero_all"]
            if (state["offset"] != self.data.stat().st_size or rows != summary["rows"]
                    or rows != summary["total_rows"] or events != summary["events"]
                    or events != summary["total_events"] or summary["categories"] != state["categories"]
                    or summary["rows_by_category"] != state["rows_by_category"]):
                raise ValueError("0 ms 复核结果数量与全量汇总不符")
            if not state.get("done"):
                self.check()
                state["done"] = True
                db.execute("INSERT OR REPLACE INTO progress VALUES (1,?)", (orjson.dumps(state),))
            return dict(available=True, counts=counts, points=points, rows=rows, events=events)

    def check(self):
        if self.stamps != tuple(map(fingerprint, self.files)):
            raise ValueError("0 ms 复核结果或时间戳已改变，请重新启动网站")

    def points(self, rid, audio):
        self.check()
        points = []
        with closing(sqlite3.connect(self.uri, uri=True)) as db, self.data.open("rb") as f:
            for i, pos in db.execute("SELECT idx,pos FROM positions WHERE clip_id=? ORDER BY idx", (rid,)):
                f.seek(pos)
                row = orjson.loads(f.readline())
                if (row["line"], row["index"], row["audio"]) != (rid, i, audio):
                    raise ValueError(f"第 {rid} 行 0 ms 复核音频或位置不匹配")
                points.append(_public(row))
        return points
