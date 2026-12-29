"""Small file-offset plan for the original manifest and its sparse B/C map."""
from __future__ import annotations

from contextlib import closing, contextmanager, nullcontext
import sqlite3
import sys

import orjson

from data_studio.sources import load
from zero_asr.checkpoint import line, save, stamp

VERSION = 1


def identity(args, src):
    return dict(version=VERSION, source=stamp(src.path), audio_root=str(src.audio_root),
                provenance=stamp(src.provenance) if src.provenance else None,
                context_ms=args.context_ms, pad_ms=args.pad_ms, block_rows=args.block_rows)


@contextmanager
def workspace(args, src):
    root = args.output_dir
    if any(p.is_relative_to(root) for p in (*src.files(), args.asr_model)):
        raise ValueError("输出目录不能包含输入清单或模型")
    expected = identity(args, src)
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "edge_inputs.json"
    if not marker.exists():
        if any(root.iterdir()):
            raise ValueError(f"请给 --output-dir 指定新目录，保护已有文件 {root}")
        with marker.open("xb") as f:
            f.write(line(expected))
    with marker.open("rb") as f:
        if sys.platform == "linux":
            import fcntl
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("当前输出目录已有进程在写入") from None
        if orjson.loads(f.read()) != expected:
            raise ValueError("输入或取窗配置发生变化，请更换 --output-dir")
        yield expected


def links(f):
    if f is None:
        return
    previous = 0
    while True:
        pos = f.tell()
        raw = f.readline()
        if not raw:
            break
        entry = orjson.loads(raw)
        if "pending_line" in entry:
            continue
        n = entry["timestamped_line"]
        if type(n) is not int or n <= previous:
            raise ValueError("provenance 行号重复或乱序")
        yield n, pos, entry
        previous = n


def _offsets(src, state_dir):
    db_file = state_dir / (src.key + "-" + src.signature[:20] + ".sqlite3")
    if db_file.is_file():
        with closing(sqlite3.connect(db_file.as_uri()+"?mode=ro", uri=True)) as db:
            if (db.execute("SELECT 1 FROM state WHERE key='done'").fetchone()
                    and not db.execute("SELECT 1 FROM errors LIMIT 1").fetchone()):
                print("[准备] 复用已有网站行号和干声映射索引", flush=True)
                yield from db.execute("SELECT id,pos,aux FROM clips ORDER BY id")
                return
    print("[准备] 顺序读取时间戳与来源清单，建立分片偏移量，不加载音频", flush=True)
    with (src.path.open("rb", buffering=4<<20) as f,
          src.provenance.open("rb") if src.provenance else nullcontext() as mapping):
        stream = links(mapping)
        current, offset = next(stream, None), 0
        for n, raw in enumerate(f, 1):
            aux = None
            if current and current[0] == n:
                aux = current[1]
                current = next(stream, None)
            yield n, offset, aux
            offset += len(raw)
        if current:
            raise ValueError("来源清单行号超过时间戳行数")


def prepare(args, src, signature):
    target = args.output_dir/"plan.json"
    if target.exists():
        plan = load(target)
        if (plan["identity"] != signature or plan["rows"] < 1 or
                (src.total is not None and src.total != plan["rows"])):
            raise ValueError("分片计划与输入不匹配")
        first, offset = 1, -1
        for i, part in enumerate(plan["parts"]):
            if (part["id"] != i or part["first"] != first or part["offset"] <= offset
                    or part["count"] != min(args.block_rows, plan["rows"] - first + 1)
                    or part["count"] <= 0):
                raise ValueError(f"分片计划第 {i} 片异常")
            first += part["count"]
            offset = part["offset"]
        if first != plan["rows"] + 1:
            raise ValueError("分片计划未覆盖全量清单")
        return plan
    parts, count = [], 0
    for n, offset, aux in _offsets(src, args.state_dir):
        if n != count + 1:
            raise ValueError("审听索引中存在缺失的时间戳行号")
        if count % args.block_rows == 0:
            parts.append(dict(id=len(parts), first=n, offset=offset, aux=None, count=0))
        p = parts[-1]
        if p["aux"] is None and aux is not None:
            p["aux"] = aux
        p["count"] += 1
        count += 1
        if count % 250000 == 0:
            print(f"[准备] 已定位 {count:,} 条", flush=True)
    if not count or src.total is not None and count != src.total:
        raise ValueError(f"清单行数异常，读取 {count:,} 条，预期 {src.total}")
    if signature != identity(args, src):
        raise ValueError("准备期间输入清单发生变化")
    plan = dict(identity=signature, rows=count, parts=parts)
    save(target, line(plan))
    return plan


def selected(plan, pilot):
    parts = plan["parts"]
    if not pilot or len(parts) <= 8:
        return parts
    n = len(parts) - int(parts[-1]["count"] < plan["identity"]["block_rows"])
    return [parts[(2*i+1)*n//16] for i in range(8)]


def jobs(src, part):
    """Never zip the sparse provenance with consecutive rows in the source."""
    with (src.path.open("rb") as f,
          src.provenance.open("rb") if part["aux"] is not None else nullcontext() as mapping):
        f.seek(part["offset"])
        if mapping:
            mapping.seek(part["aux"])
        stream = links(mapping)
        current = next(stream, None)
        for n in range(part["first"], part["first"] + part["count"]):
            raw = f.readline()
            if not raw:
                raise ValueError(f"清单在第 {n} 行意外结束")
            if current and current[0] < n:
                raise ValueError(f"第 {n} 行来源偏移不匹配")
            entry = None
            if current and current[0] == n:
                entry = current[2]
                current = next(stream, None)
            yield n, raw, entry
