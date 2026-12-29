"""Read the optional ASR edge results without duplicating the Studio catalog."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3

import orjson

from .sources import fingerprint

TOPICS = ("edge_head", "edge_tail", "edge_leading", "edge_trailing",
          "edge_review", "edge_ok", "edge_error", "edge_all")
CATEGORIES = {"suspect", "review", "uncertain", "consistent", "error"}


def validate_source(summary, source):
    if summary["version"] != 1 or summary["source"] != list(fingerprint(source.path)):
        raise ValueError("首尾复核结果版本或时间戳文件不匹配")
    origin = list(fingerprint(source.provenance)) if source.provenance else None
    if summary.get("provenance", origin) != origin:
        raise ValueError("首尾复核与网站的干声来源映射不同，请核对 provenance.jsonl")
    if summary.get("audio_root", str(source.audio_root)) != str(source.audio_root):
        raise ValueError("首尾复核与网站的音频根目录不同，请核对 --audio-root")


def validate_edges(data, rid, audio):
    if data.get("audio") != audio:
        raise ValueError(f"首尾复核第 {rid} 行音频与当前标注不匹配")
    edges = data["edges"]
    if not isinstance(edges, list) or len(edges) > 2:
        raise ValueError(f"第 {rid} 行首尾复核结果无效")
    sides = set()
    for edge in edges:
        side = edge["side"]
        if (side not in ("head", "tail") or side in sides or edge["category"] not in CATEGORIES):
            raise ValueError(f"第 {rid} 行首尾复核位置或类别无效")
        sides.add(side)
        if edge.get("track") not in (None, "source", "clean", "mix"):
            raise ValueError(f"第 {rid} 行首尾复核音轨无效")
        if edge["category"] != "error" and not 0 <= edge["start_ms"] < edge["end_ms"]:
            raise ValueError(f"第 {rid} 行首尾复核时段无效")
    return edges


class EdgeStore:
    def __init__(self, path, source):
        if source.shards:
            raise ValueError("--edges 需要对应的 timestamped.jsonl，请使用 --source final 或 --jsonl")
        self.path = Path(path).resolve(strict=True)
        self.stamp = fingerprint(self.path)
        self.uri = self.path.as_uri() + "?mode=ro"
        try:
            with closing(sqlite3.connect(self.uri, uri=True)) as db:
                value = db.execute("SELECT value FROM meta WHERE key='summary'").fetchone()
                if not value:
                    raise ValueError("首尾复核结果尚未汇总")
                summary = orjson.loads(value[0])
                db.execute("SELECT topic,clip_id FROM hits LIMIT 0")
                db.execute("SELECT id,data FROM results LIMIT 0")
            validate_source(summary, source)
            counts = {key: summary["counts"].get(key, 0) for key in TOPICS}
            self.status = dict(available=True, counts=counts, rows=summary["rows"], pilot=summary["pilot"])
        except (sqlite3.Error, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"无法读取首尾复核结果 {self.path}。{exc}") from exc

    def check(self):
        if self.stamp != fingerprint(self.path):
            raise ValueError("首尾复核结果已改变，请重新启动网站")

    def points(self, rid, audio):
        self.check()
        with closing(sqlite3.connect(self.uri, uri=True)) as db:
            row = db.execute("SELECT data FROM results WHERE id=?", (rid,)).fetchone()
        if not row:
            return []
        data = orjson.loads(row[0])
        return validate_edges(data, rid, audio)
