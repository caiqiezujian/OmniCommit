"""Per-range audit checkpoints and streaming, point-level exports for Data Studio."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from itertools import islice
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import orjson

from .audit import GAPS, TAILS, TOPICS, VERSION, unpack

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_parts(part TEXT PRIMARY KEY, stats BLOB NOT NULL, size INTEGER);
CREATE TABLE IF NOT EXISTS audit_rows(id INTEGER PRIMARY KEY, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS audit_hits(topic TEXT, clip_id INTEGER, PRIMARY KEY(topic,clip_id)) WITHOUT ROWID;
"""
EXPORTS = {
    "zero": "zero_switches.jsonl", "period": "period_switches.jsonl",
    "tail_close": "near_tails.jsonl", "tail_over": "tails_overrun.jsonl",
    "audio_error": "audio_errors.jsonl",
}


def points(db, rid):
    row = db.execute("SELECT data FROM audit_rows WHERE id=?", (rid,)).fetchone()
    return unpack(row[0]) if row else []


def lines(db, topic, limit=None):
    if topic not in TOPICS:
        raise ValueError("未知审听类别")
    cursor = db.execute(
        "SELECT c.id,c.grade,c.grade_line,c.orig,c.path,c.status,a.data "
        "FROM audit_hits h CROSS JOIN audit_rows a ON a.id=h.clip_id "
        "CROSS JOIN clips c ON c.id=h.clip_id WHERE h.topic=? ORDER BY h.clip_id", (topic,))
    for rid, grade, grade_line, orig, path, status, data in cursor:
        for event in unpack(data):
            if topic not in event["keys"]:
                continue
            yield orjson.dumps(dict(line=rid, grade=grade, grade_line=grade_line,
                                    original_line=orig, audio=path, status=status, **event),
                               option=orjson.OPT_APPEND_NEWLINE)
            if limit is not None:
                limit -= 1
                if limit == 0:
                    return


def download(file, topic, limit):
    # Starlette may resume the same iterator on another worker thread.
    with closing(sqlite3.connect(file, check_same_thread=False)) as db:
        db.execute("PRAGMA query_only=ON")
        stream = lines(db, topic, limit)
        while chunk := b"".join(islice(stream, 128)):
            yield chunk


def _subset(stats, prefix):
    return {k[len(prefix):]: v for k, v in stats.items() if k.startswith(prefix)}


def report(summary):
    rows, events = summary["counts"], summary["points"]
    stats = summary["statistics"]
    out = [
        "# 语种切换、句号与录音末尾审听", "", f'输入 `{summary["input"]}`', "",
        f'共读 {summary["total"]:,} 行，可索引 {summary["rows"]:,} 条，格式异常 {summary["invalid"]:,} 行。',
        f'换语种 {events["switch"]:,} 处，分布在 {rows["switch"]:,} 条录音中。'
        "同一条录音可命中多个条件，各类录音数不能直接相加。", "",
        "| 审听条件 | 录音数 | 位置数 |", "|---|---:|---:|",
        *(f"| {title} | {rows[key]:,} | {events[key]:,} |" for key, title in TOPICS.items()),
        "", "## 按语种方向统计切换位置", "",
        "| 方向 | 全部 | <0 | 0 | (0,80] | (80,200] | (200,400] | >400 ms | 句号 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pair, n in sorted(_subset(stats, "pair:").items(), key=lambda kv: -kv[1]):
        fields = [n, *(stats.get(f"band:{pair}:{b}", 0) for b in GAPS), stats.get("period_pair:"+pair, 0)]
        out.append(f"| {pair} | " + " | ".join(f"{x:,}" for x in fields) + " |")
    out.extend([
        "", "## 尾隙分布", "", "按音频总帧数换算时长，再减去最后一个标注片段的结束时间。单位为毫秒。",
        f"其中有明确换语种点的录音 {rows['switch']:,} 条，尾隙 0～160 ms 的 "
        f"{stats.get('switch_rows:tail_close',0):,} 条，末端仍有能量的 "
        f"{stats.get('switch_rows:tail_loud',0):,} 条。下表覆盖全量可计算的录音。",
        "", "| " + " | ".join(TAILS) + " |", "|" + "---:|" * len(TAILS),
        "| " + " | ".join(f"{stats.get('tail_bucket:'+k, 0):,}" for k in TAILS) + " |", "",
        f"单短语录音 {stats.get('single_phrase',0):,} 条，末段与前文有交叠线索 {stats.get('tail_overlap',0):,} 条。"
        f"语种缺失或不明 {stats.get('unknown_language',0):,} 条，存在无效区间 {stats.get('invalid_interval',0):,} 条。",
        f"在缩短过的录音中，出现零间隔且旧标注参考为 200～400 ms 的位置共 "
        f"{events['short_zero_hint']:,} 处。零间隔且合成帧间距为正的共 {stats.get('zero_clip_gap',0):,} 处。",
        "", "## 怎样复听", "",
        "- 优先听零间隔且低能量的位置，再抽听普通零间隔、非零间隔做对照。旧标注投影和合成帧间距都不等于真实停顿。",
        "- 句号按现有普通句号规则选取。听前句能否自然收尾，不能只看停顿时长。",
        "- 尾隙近且有能量时核对最后几个字。能量可能来自噪音，无能量也无法证明句子完整。",
        f"- 干声测量 {stats.get('track:clean',0):,} 条，主轨测量 {stats.get('track:source',0):,} 条，"
        f"回退混音 {stats.get('track:mix',0):,} 条，读取提醒 {stats.get('audio_warning',0):,} 条。",
        "- 只读扫描，无模型推理。JSONL 按位置导出，line 是当前清单行号，index 是录音内审听点编号，均从 1 开始。",
    ])
    return "\n".join(out) + "\n"


class Survey:
    def __init__(self, db, folder):
        self.folder = Path(folder).resolve() if folder else None
        self.stats, self.saved, self.size = Counter(), set(), 0
        self.done = False
        version = db.execute("SELECT value FROM state WHERE key='audit_version'").fetchone()
        if version and int(version[0]) != VERSION:
            raise ValueError("审听索引版本不同，请用另一个 --state-dir")
        for key, data, size in db.execute("SELECT part,stats,size FROM audit_parts"):
            self.stats.update(orjson.loads(data))
            self.saved.add(key)
            self.size += size
        self.done = bool(db.execute("SELECT 1 FROM state WHERE key='audit_done'").fetchone())

    def status(self):
        return dict(available=bool(self.folder or self.saved), rows=self.stats["rows"], done=self.done,
                    active=bool(self.folder and not self.done),
                    counts={k: self.stats["row:"+k] for k in TOPICS},
                    points={k: self.stats["event:"+k] for k in TOPICS})

    def store(self, db, task, batch):
        db.executemany("INSERT INTO audit_rows VALUES (?,?)", batch.rows)
        db.executemany("INSERT INTO audit_hits VALUES (?,?)", batch.hits)
        db.execute("INSERT INTO audit_parts VALUES (?,?,?)",
                   (task.key, orjson.dumps(batch.stats), task.end-task.start))
        if not self.saved:
            db.execute("INSERT OR REPLACE INTO state VALUES ('audit_version',?)", (VERSION,))

    def accept(self, task, batch):
        self.stats.update(batch.stats)
        self.saved.add(task.key)
        self.size += task.end-task.start

    def check_folder(self, source):
        # Never publish over the input JSONL, arbitrary user files or a different dataset.
        if not self.folder:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        marker = self.folder / "audit_source.json"
        identity = dict(dataset=source.signature, version=VERSION)
        if marker.exists():
            if orjson.loads(marker.read_bytes()) != identity:
                raise ValueError("报告目录已有其他数据的结果，请换一个 --report-dir")
        else:
            if any(self.folder.iterdir()):
                raise ValueError("首次审听请使用空的 --report-dir")
            with marker.open("xb") as f:
                f.write(orjson.dumps(identity))

    def publish(self, db, source, counts, stop):
        self.check_folder(source)
        if self.stats["rows"] != counts["rows"]:
            raise ValueError("审听录音数与索引不一致")
        state = dict(self.status(), done=True, active=False, input=str(source.path), dataset=source.signature,
                     version=VERSION, total=counts["rows"]+counts["invalid"], invalid=counts["invalid"],
                     statistics=self.stats, exports=EXPORTS)
        print(f"[审听] 正在导出统计与候选位置 {self.folder}", flush=True)
        with TemporaryDirectory(dir=self.folder) as tmp:
            stage = Path(tmp)
            for topic, name in EXPORTS.items():
                n = 0
                with (stage / name).open("wb") as output:
                    for n, raw in enumerate(lines(db, topic), 1):
                        if stop.is_set():
                            return
                        output.write(raw)
                if n != state["points"][topic]:
                    raise ValueError(f"{name} 位置数与汇总不一致")
                print(f"[导出] {name} {n:,} 处", flush=True)
            with (stage / "invalid.jsonl").open("wb") as output:
                for r in db.execute("SELECT * FROM errors ORDER BY line"):
                    output.write(orjson.dumps(dict(r), option=orjson.OPT_APPEND_NEWLINE))
            (stage / "report.md").write_text(report(state), encoding="utf-8")
            (stage / "summary.json").write_bytes(orjson.dumps(state, option=orjson.OPT_INDENT_2))
            if source.stamp() != source.signature:
                raise ValueError("导出时输入发生变化，请重启并使用新目录")
            for name in (*EXPORTS.values(), "invalid.jsonl", "report.md", "summary.json"):
                (stage / name).replace(self.folder / name)
        with db:
            db.execute("INSERT OR REPLACE INTO state VALUES ('audit_done','1')")
        self.done = True
        print(f"[审听完成] {self.folder/'report.md'}", flush=True)
