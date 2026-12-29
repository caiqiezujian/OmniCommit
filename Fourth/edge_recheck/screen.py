"""Join edge checks to their original rows, without loading audio into CPU workers."""

from __future__ import annotations

import multiprocessing as mp
import re
import sqlite3
import sys
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, contextmanager
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import orjson

from data_studio.edge_store import EdgeStore
from data_studio.sources import Source, audio_name, load, sha, verify_origin
from edge_asr import plan
from zero_asr import checkpoint as ck

from .itn import normalize


def ordered(fn, tasks, workers):
    """Keep results ordered and bound the number of large buffered futures."""
    if workers == 1:
        yield from map(fn, tasks)
        return
    todo = deque()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for job in tasks:
            todo.append(pool.submit(fn, job))
            if len(todo) >= workers * 2:
                yield todo.popleft().result()
        while todo:
            yield todo.popleft().result()


def inputs(args):
    folder = args.edges_dir
    path = folder / "full/edges.sqlite3"
    identity = load(folder / "edge_inputs.json")
    mapping = identity["provenance"]
    src = Source(
        "final",
        "首轮输入",
        Path(identity["source"][0]),
        Path(identity["audio_root"]),
        provenance=Path(mapping[0]) if mapping else None,
    )
    store = EdgeStore(path, src)
    if store.status["pilot"] or not store.status["rows"]:
        raise ValueError("需要首轮全量结果，不能使用试跑库")
    if not (folder / "plan.json").is_file():
        raise ValueError("缺少首轮 plan.json")
    # Open the existing first-pass plan only. Never generate one in the source directory.
    first = SimpleNamespace(output_dir=folder, block_rows=identity["block_rows"])
    src.total = store.status["rows"]
    state = plan.prepare(first, src, identity)
    with closing(sqlite3.connect(store.uri, uri=True)) as db:
        meta = orjson.loads(db.execute("SELECT value FROM meta WHERE key='summary'").fetchone()[0])
        if (
            meta["total"] != src.total
            or any(meta[k] != v for k, v in identity.items() if k != "block_rows")
            or db.execute("SELECT MAX(id) FROM results").fetchone()[0] != src.total
        ):
            raise ValueError("首轮分片计划与全量首尾数据库不一致")
    return src, state["parts"]


def signature(args, src):
    return {
        "version": 1,
        "source": [ck.stamp(p) for p in src.files()],
        "audit": [
            ck.stamp(args.edges_dir / p) for p in ("edge_inputs.json", "plan.json", "full/edges.sqlite3")
        ],
        "context_ms": args.context_ms,
        "short_ms": args.short_ms,
        "block_rows": args.block_rows,
    }


@contextmanager
def workspace(args, src):
    root = args.output_dir
    if (
        root.is_relative_to(args.edges_dir)
        or args.edges_dir.is_relative_to(root)
        or args.asr_model.is_relative_to(root)
        or root.is_relative_to(args.asr_model)
        or any(p.is_relative_to(root) for p in src.files())
    ):
        raise ValueError("请使用独立输出目录，勿覆盖首轮结果、模型或源文件")
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "inputs.json"
    identity = signature(args, src)
    if not marker.exists():
        if any(root.iterdir()):
            raise ValueError("输出目录不为空且缺少断点标识，请更换目录")
        with marker.open("xb") as f:
            f.write(ck.line(identity))
    with marker.open("rb") as f:
        if sys.platform == "linux":
            import fcntl

            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("当前输出目录已有复核进程") from None
        if orjson.loads(f.read()) != identity:
            raise ValueError("源数据、筛选参数或取窗设置已变动，请换新的 --output-dir")
        yield identity


def _candidate(e):
    if e["category"] == "suspect":
        return "suspect"
    if (
        e["category"] not in ("uncertain", "review")
        or not e.get("text")
        or not e.get("ref")
        or e.get("language_mismatch")
    ):
        return ""
    # A number written as words can also defeat the first-pass anchor search,
    # leaving both "missing" and "extra" empty (350元 vs 三百五十元).
    if "数字" in e.get("reason", "") or any(c.isdecimal() for c in e.get("missing", "") + e.get("extra", "")):
        return "number"
    edge = slice(-24, None) if e["side"] == "tail" else slice(24)
    if re.findall(r"\d+", e["ref"][edge]) != re.findall(r"\d+", e["text"][edge]):
        return "number"
    return ""


def itn_check(e):
    kind = _candidate(e)
    if not kind:
        return None
    lang = e.get("lang", "")
    ref, hyp = (normalize(e.get(k, ""), lang) for k in ("ref", "text"))
    # Only the inner end of a partial reference can be outside the ASR crop.
    equal = bool(ref and hyp and ref == hyp)
    if not equal and e.get("partial_ref") and 2 <= len(hyp) < len(ref):
        equal = (ref[: len(hyp)] if e["side"] == "head" else ref[-len(hyp) :]) == hyp
    return {"kind": kind, "matched": equal, "ref": ref, "text": hyp}


def screen(row, short_ms):
    head, tail = row["edges"]
    if (head["side"], tail["side"]) != ("head", "tail"):
        raise ValueError("首轮检查左右端顺序错误")
    checks = {e["side"]: check for e in (head, tail) if (check := itn_check(e))}
    if not checks:
        return None
    record = dict(
        line=row["line"],
        audio=row["audio"],
        grade=row.get("grade"),
        itn=checks,
        **{e["side"]: e for e in (head, tail) if e["side"] in checks},
    )
    unresolved = {side: x["kind"] for side, x in checks.items() if not x["matched"]}
    if unresolved.get("head") == "suspect":
        record.update(action="drop", reason="head_suspect")
    elif "tail" in unresolved:
        # This is the duration of the inspected file, not the end of its last label.
        duration = tail["anchor_ms"] + tail["gap_ms"]
        if not isfinite(duration) or duration <= 0:
            raise ValueError("首轮末尾音频时长无效")
        record["duration_ms"] = duration
        if duration <= short_ms:
            record.update(action="drop", reason="short_tail")
        else:
            record.update(action="rerun", reason="tail_unresolved")
    elif unresolved:
        record.update(action="review", reason="head_number")
    else:
        record.update(action="keep", reason="itn_match")
    return record


def _part(job):
    src, uri, part, short_ms = job
    start, count = part["first"], part["count"]
    candidates = {}
    with closing(sqlite3.connect(uri, uri=True, timeout=60)) as db:
        data = db.execute(
            "SELECT id,data FROM results WHERE id>=? AND id<? ORDER BY id", (start, start + count)
        )
        for n in range(start, start + count):
            item = next(data, None)
            if not item or item[0] != n:
                raise ValueError(f"首轮结果缺少第 {n} 行")
            row = orjson.loads(item[1])
            if row["line"] != n:
                raise ValueError(f"首轮结果行号错位，预期 {n}")
            rec = screen(row, short_ms)
            if rec:
                candidates[n] = rec
    if not candidates:
        return []
    offset = part["offset"]
    for n, raw, entry in plan.jobs(src, part):
        rec = candidates.get(n)
        if rec:
            original = orjson.loads(raw.removeprefix(b"\xef\xbb\xbf"))
            if audio_name(original) != rec["audio"]:
                raise ValueError(f"第 {n} 行首轮音频与原始数据不一致")
            if entry is not None:
                verify_origin(entry, n, original)
            rec["source_sha256"] = sha(raw)
            if rec["action"] == "rerun":
                rec.update(offset=offset, clean_audio=(entry or {}).get("clean_audio"))
        offset += len(raw)
    return list(candidates.values())


def prepare(args, src, parts, identity):
    root = args.output_dir
    target = root / "plan.json"
    if target.is_file():
        state = load(target)
        if state["identity"] != identity or state["files"] != [
            ck.stamp(root / k) for k in ("screened.jsonl", "jobs.jsonl")
        ]:
            raise ValueError("预筛结果发生变化，请使用新目录")
        return state
    if args.stage not in ("all", "prepare"):
        raise ValueError("请先运行 prepare")
    jobs, counts = [], Counter()
    db = (args.edges_dir / "full/edges.sqlite3").as_uri() + "?mode=ro"
    tasks = ((src, db, p, args.short_ms) for p in parts)
    print(f"[预筛] {src.total:,} 条，{args.workers} 进程核对 ITN，不调用模型", flush=True)
    with TemporaryDirectory(dir=root) as temp:
        first, todo = Path(temp) / "screened.jsonl", Path(temp) / "jobs.jsonl"
        with first.open("wb") as direct, todo.open("wb") as retry:
            for i, rows in enumerate(ordered(_part, tasks, min(args.workers, len(parts))), 1):
                for row in rows:
                    counts["candidates"] += 1
                    for side, check in row["itn"].items():
                        counts[side + "_" + check["kind"] + "_candidates"] += 1
                        if check["matched"]:
                            counts[side + "_matched"] += 1
                    counts[row["reason"]] += 1
                    blob = ck.line(row)
                    if row["action"] != "rerun":
                        direct.write(blob)
                        continue
                    if not jobs or jobs[-1]["count"] == args.block_rows:
                        jobs.append({"id": len(jobs), "count": 0, "size": 0, "offset": retry.tell()})
                        digest = sha256()
                    digest.update(blob)
                    jobs[-1]["count"] += 1
                    jobs[-1]["size"] += len(blob)
                    jobs[-1]["sha"] = digest.hexdigest()
                    retry.write(blob)
                if i == 1 or i % 100 == 0 or i == len(parts):
                    print(
                        f"[预筛] {i:,}/{len(parts):,} 片，候选 {counts['candidates']:,} 条，"
                        f"ITN 通过 {counts['itn_match']:,}，开头排除 {counts['head_suspect']:,}，"
                        f"短音频排除 {counts['short_tail']:,}，待转录 {counts['tail_unresolved']:,}",
                        flush=True,
                    )
        if identity != signature(args, src):
            raise ValueError("预筛期间首轮数据或原始清单改变")
        first.replace(root / first.name)
        todo.replace(root / todo.name)
        state = {
            "identity": identity,
            "total": src.total,
            "counts": counts,
            "parts": jobs,
            "files": [ck.stamp(root / k) for k in (first.name, todo.name)],
        }
        ck.save(target, ck.line(state))
    return state
