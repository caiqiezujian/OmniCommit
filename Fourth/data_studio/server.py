"""HTTP endpoints for the local review desk. All media resolves through a catalog id."""
from __future__ import annotations

from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import random
import re
import secrets
import sqlite3

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import orjson
from pydantic import BaseModel, Field

from .indexer import Catalog, COLUMNS, connect
from .playback import BAD_DATA, Recording, audio_bytes
from .audit import TOPICS
from .audit_store import download, points
from .edge_store import EdgeStore, TOPICS as EDGE_TOPICS

STATIC = Path(__file__).parent / "static"
LABELS = {"ok": "正常", "early": "过早", "late": "过晚", "split": "切分问题",
          "text": "正文有误", "language": "语种有误", "speaker": "说话人有误",
          "overlap": "交叠问题", "noise": "噪音干扰", "punct": "标点有误",
          "cut": "语音截断", "extra": "多出文字", "uncertain": "无法判断", "other": "其他问题"}
FILTERS = {
    "multi": "instr(langs, '>')>0", "mono": "instr(langs, '>')=0 AND langs!='?'",
    "speaker": "speakers>1", "gap": "gap>1000", "long": "longest>3000",
    "tiny": "shortest<240", "overlap": "overlap=1", "ctc": "ctc=1", "crossed": "crossed=1",
    "brief": "instr(langs, '>')>0 AND shortest_run<=1000",
    "unseen": "NOT EXISTS(SELECT 1 FROM reviews r WHERE r.id=c.id)",
    "reviewed": "EXISTS(SELECT 1 FROM reviews r WHERE r.id=c.id)",
    "problem": "EXISTS(SELECT 1 FROM reviews r WHERE r.id=c.id AND label!='ok')",
}


class Mark(BaseModel):
    target: str = Field(max_length=40)
    label: str = Field(max_length=20)
    note: str = Field(default="", max_length=2000)
    track: str = Field(default="", max_length=24)


def search(db, *, q, flags, grade, status, lang, cursor, reverse, shuffle, limit, seed=None,
           audit="", edge="", zero="", bucket="", trimmed=False):
    options = list(filter(None, flags.split(",")))
    if any(f not in FILTERS for f in options):
        raise HTTPException(400, "未知筛选条件")
    tests, values = [FILTERS[f] for f in options], []
    table, order = "clips c", "c.id"
    if audit and audit not in TOPICS:
        raise HTTPException(400, "未知审听类别")
    # The millions of rows outside the candidate lists have no decision entry.
    # Page the two small groups directly by their compound index.
    if trimmed:
        table = "triage.decisions h CROSS JOIN clips c ON c.id=h.clip_id"
        order = "h.clip_id"
        tests.append("h.trimmed=1")
    elif bucket == "usable":
        tests.append("NOT EXISTS(SELECT 1 FROM triage.decisions d WHERE d.clip_id=c.id AND d.bucket!='usable')")
    elif bucket:
        table = "triage.decisions h CROSS JOIN clips c ON c.id=h.clip_id"
        order = "h.clip_id"
        tests.append("h.bucket=?")
        values.append(bucket)
    # Seek the sparse switch set first. Additional filters intersect by recording.
    for topic, name in ((zero, "zero_asr.hits"), (edge, "edge_asr.hits"), (audit, "audit_hits")):
        if not topic:
            continue
        if order == "c.id":
            table, order = f"{name} h CROSS JOIN clips c ON c.id=h.clip_id", "h.clip_id"
            tests.append("h.topic=?")
        else:
            tests.append(f"EXISTS(SELECT 1 FROM {name} x WHERE x.topic=? AND x.clip_id=h.clip_id)")
        values.append(topic)
    for name, val in (("grade", grade), ("status", status)):
        if val:
            tests.append(name + "=?")
            values.append(val)
    if lang:
        tests.append("instr('>'||langs||'>',?)>0")
        values.append(">" + lang.lower().strip().strip(">") + ">")
    q = q.strip()
    grouped = re.fullmatch(r"([bc]):(\d+)", q, re.IGNORECASE)
    if grouped:
        tests.extend(["grade=?", "grade_line=?"])
        values.extend([grouped[1].upper(), min(int(grouped[2]), 2**63-1)])
    elif re.fullmatch(r"o:\d+", q, re.IGNORECASE):
        tests.append("orig=?")
        values.append(min(int(q[2:]), 2**63-1))
    elif q.lstrip("#").isascii() and q.lstrip("#").isdigit():
        tests.append("id=?")
        values.append(min(int(q.lstrip("#")), 2**63-1))
    elif q:
        tests.append("(instr(lower(path),lower(?))>0 OR instr(lower(part),lower(?))>0)")
        values.extend([q, q])
    if shuffle:
        last = db.execute("SELECT max(id) FROM clips").fetchone()[0] or 1
        cursor, reverse = random.Random(seed).randrange(last), False

    def page(start, backwards=reverse, size=limit+1):
        ordering = "DESC" if backwards else "ASC"
        direction = "<" if backwards else ">"
        where, params = tests[:], values[:]
        if start:
            where.append(order + direction + "?")
            params.append(start)
        clause = " AND ".join(where) or "1"
        tag = (", EXISTS(SELECT 1 FROM triage.decisions d WHERE d.clip_id=c.id AND d.trimmed=1) AS trimmed"
               if bucket else "")
        sql = (f"SELECT {COLUMNS}{tag}, (SELECT label FROM reviews r WHERE r.id=c.id "
               f"ORDER BY label='ok', created DESC LIMIT 1) AS verdict "
               f"FROM {table} WHERE {clause} ORDER BY {order} {ordering} LIMIT ?")
        return [dict(x) for x in db.execute(sql, (*params, size))]
    rows = page(cursor)
    if shuffle and not rows:
        rows = page(0)
    earlier = len(rows) > limit if reverse else bool(cursor)
    if shuffle:
        earlier = bool(rows and rows[0]["id"] > 1 and page(rows[0]["id"], True, 1))
    return dict(rows=rows[:limit][::-1] if reverse else rows[:limit], more=len(rows)>limit,
                earlier=earlier, later=bool(cursor) if reverse else len(rows)>limit)


def review_list(db, rid=None, after=0, label="", limit=100):
    terms, values = [], []
    if rid is not None:
        terms.append("id=?")
        values.append(rid)
    if label:
        terms.append("label=?")
        values.append(label)
    clause = " AND ".join(terms) or "1"
    sql = f"SELECT details FROM reviews WHERE {clause} ORDER BY created DESC LIMIT ? OFFSET ?"
    return [orjson.loads(r[0]) for r in db.execute(sql, (*values, limit, after))]


def json_lines(file, errors):
    # StreamingResponse advances a synchronous iterator on different workers.
    # This connection is only used by the one, sequential, read-only stream.
    with closing(sqlite3.connect(file, check_same_thread=False)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        if errors:
            cursor = db.execute("SELECT * FROM errors ORDER BY line")
        else:
            cursor = db.execute("SELECT details FROM reviews ORDER BY created DESC")
        while batch := cursor.fetchmany(128):
            if errors:
                yield b"".join(orjson.dumps(dict(r), option=orjson.OPT_APPEND_NEWLINE) for r in batch)
            else:
                yield b"".join(bytes(r[0]) + b"\n" for r in batch)


def create_app(sources, default, state_dir, workers, key="", warnings=(), audit_dir=None,
               edges=None, live_edges=None, zero_asr=None, triage=None):
    decisions = None
    if triage:
        from .triage import TriageStore
        decisions = TriageStore(triage, sources[default], state_dir)
    store = EdgeStore(edges, sources[default]) if edges else None
    if live_edges:
        from .live_edges import LiveEdgeStore
        if store:
            raise ValueError("首尾结果只能选用实时分片或已汇总的数据库之一")
        store = LiveEdgeStore(live_edges, sources[default], state_dir)
    switches = None
    if zero_asr:
        from .zero_store import ZeroStore
        switches = ZeroStore(zero_asr, sources[default], state_dir)
    catalogs = {k: Catalog(v, state_dir, workers, audit_dir if k == default else None)
                for k, v in sources.items()}

    @asynccontextmanager
    async def lifespan(_app):
        catalogs[default].start()
        try:
            if live_edges:
                store.start()
            yield
        finally:
            for c in catalogs.values():
                c.stop.set()
            if live_edges:
                store.close()
            for c in catalogs.values():
                if c.thread:
                    c.thread.join(timeout=3)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.catalogs = catalogs

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.url.path.startswith("/api/"):
            auth = request.headers.get("x-studio-key", "")
            invalid = key and not secrets.compare_digest(key.encode(), auth.encode())
            host = request.url.hostname
            if not key and host not in ("localhost", "127.0.0.1", "::1"):
                return Response("Local access only", status_code=403)
            if invalid or request.headers.get("sec-fetch-site") == "cross-site":
                return Response("Access denied", status_code=403)
            if request.method not in ("GET", "HEAD") and request.headers.get("x-studio") != "1":
                return Response("Missing studio header", status_code=403)
        response = await call_next(request)
        response.headers.update({
            "Cache-Control": "no-store" if request.url.path.startswith("/api/") else "no-cache",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                       "img-src 'self' data:; media-src 'self' blob:; frame-ancestors 'none'",
            "Referrer-Policy": "no-referrer",
        })
        return response

    def get(source):
        if source not in catalogs:
            raise HTTPException(404, "找不到数据集")
        cat = catalogs[source]
        cat.start()
        return cat

    def progress(source):
        info = catalogs[source].progress()
        if store and source == default:
            info["edges"] = store.status
        if switches and source == default:
            info["zero"] = switches.status
        if decisions and source == default:
            info["triage"] = decisions.status
        return info

    def edge_points(source, rec):
        if not store or source != default:
            return []
        try:
            return store.points(rec.data["id"], rec.data["path"])
        except (*BAD_DATA, sqlite3.Error) as exc:
            raise HTTPException(422, f"读取首尾复核结果失败。{exc}") from exc

    def zero_points(source, rec):
        if not switches or source != default:
            return []
        from zero_asr.inputs import _switches
        from filter_multilingual import language
        try:
            events = switches.points(rec.data["id"], rec.data["path"])
            if events:
                # The original index numbers include nonzero gaps. ASR crops
                # round to a sample, so use the unrounded cut_ms for identity.
                pairs = _switches([dict(p, lang=language(p["lang"])) for p in rec.phrases])
                for event in events:
                    i = event["index"]
                    if not 1 <= i <= len(pairs):
                        raise ValueError(f"标注中找不到第 {i} 个切点")
                    a, b = pairs[i-1]
                    if (a["end"] != event["cut_ms"] or b["start"] != event["cut_ms"]
                            or a["id"] != event["left"]["last"] or b["id"] != event["right"]["first"]):
                        raise ValueError(f"第 {i} 个切点与标注不一致")
            return events
        except (*BAD_DATA, sqlite3.Error) as exc:
            raise HTTPException(422, f"读取 0 ms 复核结果失败。{exc}") from exc

    @lru_cache(maxsize=48)
    def recording(source, rid):
        cat = get(source)
        with closing(connect(cat.file)) as db:
            row = db.execute("SELECT * FROM clips WHERE id=?", (rid,)).fetchone()
        if not row:
            raise HTTPException(404, "未找到该录音，或当前行尚未完成索引")
        try:
            rec = Recording(cat.source, dict(row))
            if decisions and source == default:
                with rec.source.path.open("rb") as f:
                    f.seek(rec.data["pos"])
                    rec.triage = decisions.decision(rid, rec.data["path"], f.readline())
                if rec.triage.get("trim"):
                    rec.warning = (rec.warning + " 切分文本展示原录音，1s Recast 按去尾后的保留区间生成。").strip()
            return rec
        except (*BAD_DATA, sqlite3.Error) as exc:
            raise HTTPException(422, f"读取第 {rid} 行失败。{exc}") from exc

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/config")
    def config():
        return dict(sources=[progress(name) for name in catalogs], default=default,
                    warnings=warnings, labels=LABELS)

    @app.get("/api/{source}/overview")
    def overview(source: str):
        cat = get(source)
        with closing(connect(cat.file)) as db:
            groups = dict(db.execute("SELECT label,count(*) FROM reviews GROUP BY label"))
            reviewed = db.execute("SELECT count(DISTINCT id) FROM reviews").fetchone()[0]
            errors = [dict(r) for r in db.execute("SELECT * FROM errors LIMIT 4")]
        return dict(**progress(source), labels=groups, reviewed=reviewed, errors=errors,
                    path=str(cat.source.path), database=str(cat.file), shards=cat.source.shards)

    @app.get("/api/{source}/list")
    def listing(source: str, q: str = Query("", max_length=256), flags: str = Query("", max_length=160),
                grade: str = "", status: str = "", lang: str = "", cursor: int = Query(0, ge=0, le=2**63-1),
                reverse: bool = False, shuffle: bool = False, limit: int = Query(36, ge=1, le=100),
                seed: int | None = None, audit: str = "", edge: str = "", zero: str = "", bucket: str = "",
                trimmed: bool = False):
        cat = get(source)
        if bucket and (not decisions or source != default or bucket not in decisions.status["counts"]):
            raise HTTPException(400, "未加载三分类结果或筛选类别无效")
        if trimmed and bucket != "usable":
            raise HTTPException(400, "仅可在可用录音中筛选去尾结果")
        if edge and (not store or source != default or edge not in EDGE_TOPICS):
            raise HTTPException(400, "未加载首尾复核结果或筛选类别无效")
        if zero and (not switches or source != default or zero not in switches.status["counts"]):
            raise HTTPException(400, "未加载 0 ms 复核结果或筛选类别无效")
        # URI mode is required for a read-only ATTACH. Audio and review marks
        # always resolve via the catalog, never through a path from the sidecar.
        uri = cat.file.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=60)) as db:
            db.row_factory = sqlite3.Row
            for topic, index, alias in ((edge, store, "edge_asr"), (zero, switches, "zero_asr"),
                                        (bucket, decisions, "triage")):
                if not topic:
                    continue
                try:
                    index.check()
                    db.execute(f"ATTACH DATABASE ? AS {alias}", (index.uri,))
                except (OSError, ValueError, sqlite3.Error) as exc:
                    raise HTTPException(422, f"{alias} 复核索引不可用。{exc}") from exc
            return search(db, q=q, flags=flags, grade=grade, status=status, lang=lang,
                          cursor=cursor, reverse=reverse, shuffle=shuffle, limit=limit, seed=seed,
                          audit=audit, edge=edge, zero=zero, bucket=bucket, trimmed=trimmed)

    @app.get("/api/{source}/audit-export")
    def export_points(source: str, audit: str, limit: int = Query(50000, ge=1, le=50000)):
        if audit not in TOPICS:
            raise HTTPException(400, "未知审听类别")
        return StreamingResponse(download(get(source).file, audit, limit), media_type="application/x-ndjson",
                                 headers={"Content-Disposition": f'attachment; filename="{source}_{audit}.jsonl"'})

    @app.get("/api/{source}/item/{rid}")
    def item(source: str, rid: int):
        rec = recording(source, rid)
        with closing(connect(get(source).file)) as db:
            info = dict(rec.describe(), marks=review_list(db, rid=rid, limit=-1), events=points(db, rid))
        if store and source == default:
            info["edges"] = edge_points(source, rec)
        if switches and source == default:
            info["zero"] = zero_points(source, rec)
        if rec.triage:
            info["triage"] = rec.triage
        return info

    @app.get("/api/{source}/item/{rid}/recast")
    def recast(source: str, rid: int):
        rec = recording(source, rid)
        return {"current": rec.preview(), "before": rec.preview(True)}

    @app.get("/api/{source}/item/{rid}/audio/{track}")
    def wav(source: str, rid: int, track: str):
        rec = recording(source, rid)
        stem = next((t for t in rec.tracks if t.key == track), None)
        if stem is None:
            raise HTTPException(404, "当前行没有这条音轨")
        try:
            return Response(audio_bytes(rec.source.audio_root, stem), media_type="audio/wav")
        except BAD_DATA as exc:
            raise HTTPException(422, f"音频无法读取。{exc}") from exc

    @app.put("/api/{source}/item/{rid}/mark")
    def save(source: str, rid: int, mark: Mark):
        rec = recording(source, rid)
        if mark.label and mark.label not in LABELS:
            raise HTTPException(400, "无效的复核结论")
        if mark.track and not any(t.key == mark.track for t in rec.tracks):
            raise HTTPException(400, "无效的音轨")
        cat = get(source)
        if mark.target.startswith("edge:"):
            point = next((e for e in edge_points(source, rec) if mark.target == f"edge:{e['side']}"), None)
            if not point:
                raise HTTPException(400, "首尾复核位置不存在")
            context = dict(point, start=point.get("start_ms"), end=point.get("end_ms"))
        elif mark.target.startswith("zero:"):
            event = next((p for p in zero_points(source, rec) if mark.target == f"zero:{p['index']}"), None)
            if not event:
                raise HTTPException(400, "0 ms 复核位置不存在")
            left, right = event["left"], event["right"]
            context = dict(event, start=left.get("start_ms"), end=right.get("end_ms"),
                           text=left["ref"] + " → " + right["ref"])
        elif mark.target.startswith("audit:"):
            with closing(connect(cat.file)) as db:
                event = next((p for p in points(db, rid) if mark.target == f"audit:{p['index']}"), None)
            if not event:
                raise HTTPException(400, "审听点不存在")
            context = dict(event, start=event["play_start_ms"], end=event["play_end_ms"],
                           text=" → ".join(filter(None, (event["left_text"], event["right_text"]))))
        else:
            try:
                context = rec.target(mark.target)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        stamp = datetime.now(timezone.utc).isoformat()
        chosen = next(t for t in rec.tracks if t.key == (mark.track or rec.primary.key))
        info = dict(source=source, dataset=cat.source.signature, id=rid,
                    path=rec.data["path"], grade=rec.data["grade"], grade_line=rec.data["grade_line"],
                    merged_line=rec.meta.get("merged_line"), original_line=rec.data["orig"],
                    target=mark.target, track=chosen.key, listened_path=chosen.path, label=mark.label,
                    note=mark.note.strip(), created=stamp, context=context)
        with closing(connect(cat.file)) as db, db:
            if mark.label:
                db.execute("INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?,?)",
                           (rid, mark.target, mark.label, info["note"], stamp, orjson.dumps(info)))
            else:
                db.execute("DELETE FROM reviews WHERE id=? AND target=?", (rid, mark.target))
            return review_list(db, rid=rid, limit=-1)

    @app.get("/api/{source}/reviews")
    def reviews(source: str, after: int = Query(0, ge=0), label: str = ""):
        with closing(connect(get(source).file)) as db:
            rows = review_list(db, after=after, label=label, limit=51)
            return {"rows": rows[:50], "more": len(rows) > 50}

    @app.get("/api/{source}/export")
    def export(source: str, errors: bool = False):
        file = get(source).file
        name = "invalid" if errors else "reviews"
        return StreamingResponse(json_lines(file, errors), media_type="application/x-ndjson",
                                 headers={"Content-Disposition": f'attachment; filename="{source}_{name}.jsonl"'})

    app.mount("/static", StaticFiles(directory=STATIC), name="assets")
    return app
