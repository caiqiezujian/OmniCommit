"""按源文件字节区间并行筛选。候选、推理批次、标点决策都按原始行号有序。"""
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
from itertools import islice
import json
import os

from switch_rules import candidate

BLOCK_BYTES = 8 * 1024 * 1024


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def publish(path):
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("wb") as stream:
        yield stream
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def save(path, data):
    with publish(path) as f:
        f.write(encoded(data))


def load(path):
    if not path.is_file():
        raise ValueError(f"缺少 {path}，请先完成前一步")
    return json.loads(path.read_bytes())


def existing_plan(work):
    manifest = load(work / "plan.json")
    signature = manifest.pop("signature")
    if digest(encoded(manifest)) != signature:
        raise ValueError("筛选计划校验失败")
    manifest["signature"] = signature
    return manifest


def identity(path):
    info = path.stat()
    return dict(path=str(path.resolve()), bytes=info.st_size, mtime_ns=info.st_mtime_ns)


def parallel(function, jobs, workers):
    """保持结果顺序，队列有界，避免一次提交数百万行。"""
    if workers == 1:
        yield from map(function, jobs)
        return
    it = iter(jobs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(function, task) for task in islice(it, workers * 2))
        while pending:
            result = pending.popleft().result()
            task = next(it, None)
            if task is not None:
                pending.append(pool.submit(function, task))
            yield result


def scan_block(task):
    path, start, stop = task
    counts, rows, problems = Counter(), [], []
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        if start:
            f.seek(start - 1)
            f.readline()
        while f.tell() < stop:
            raw = f.readline()
            if not raw:
                break
            checksum.update(raw)
            counts["rows"] += 1
            try:
                result = candidate(raw, counts)
                if result:
                    rows.append((counts["rows"], result))
            except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as exc:
                counts["scan_errors"] += 1
                problems.append((counts["rows"], str(exc)[:400]))
    return counts, rows, problems, checksum.hexdigest()


def plan(args):
    source, work = args.timestamps, args.work_dir
    original = identity(source)
    if not source.is_file() or not original["bytes"]:
        raise ValueError(f"缺少有效主集 {source}")
    settings = dict(version=1, source=original, batch_size=args.batch_size)
    manifest = work / "plan.json"
    if manifest.exists():
        data = existing_plan(work)
        if data["settings"] != settings or not (work / "candidates.jsonl").is_file():
            raise ValueError("已有计划与主集或批大小不符，请指定新的 --work-dir")
        print(f"[筛选] 复用计划，候选 {data['counts']['candidates']:,} 条", flush=True)
        return data
    print(f"[筛选] {source}，{args.workers} 进程，只读文本", flush=True)
    tasks = ((source, start, min(start + BLOCK_BYTES, original["bytes"]))
             for start in range(0, original["bytes"], BLOCK_BYTES))
    totals = Counter(rows=0, multilingual=0, candidates=0, periods=0, scan_errors=0)
    jobs, blocks, batch = [], [], []
    next_log = 50000
    with publish(work / "candidates.jsonl") as out, publish(work / "scan_errors.jsonl") as errors:
        def emit():
            data = b"".join(batch)
            jobs.append(dict(id=len(jobs), offset=out.tell(), size=len(data), count=len(batch), sha256=digest(data)))
            out.write(data)
            batch.clear()

        for counts, rows, problems, sha in parallel(scan_block, tasks, args.workers):
            blocks.append([counts["rows"], sha])
            for line, row in rows:
                batch.append(encoded(dict(source_line=totals["rows"] + line, **row)))
                if len(batch) == args.batch_size:
                    emit()
            for line, error in problems:
                errors.write(encoded(dict(source_line=totals["rows"] + line, error=error)))
            totals.update(counts)
            if totals["rows"] >= next_log:
                print(f"[筛选] 扫描 {totals['rows']:,}，候选 {totals['candidates']:,} 条，"
                      f"句号 {totals['periods']:,} 处", flush=True)
                next_log += 50000
        if batch:
            emit()
        if identity(source) != original:
            raise RuntimeError("筛选期间主集发生变化")
    data = dict(settings=settings, counts=totals, blocks=blocks, jobs=jobs)
    data["signature"] = digest(encoded(data))
    save(manifest, data)
    print(f"[筛选完成] 主集 {totals['rows']:,}，多语 {totals['multilingual']:,}，"
          f"候选 {totals['candidates']:,} 条，句号 {totals['periods']:,} 处，"
          f"扫描异常 {totals['scan_errors']:,} 条，推理 {len(jobs):,} 批", flush=True)
    return data


def read_candidates(work, job):
    with (work / "candidates.jsonl").open("rb") as f:
        f.seek(job["offset"])
        data = f.read(job["size"])
    if digest(data) != job["sha256"]:
        raise RuntimeError(f"候选第 {job['id']} 批校验失败")
    return [json.loads(line) for line in data.splitlines()]


def batch_file(work, job):
    return work / "batches" / f"{job['id']:06d}.json"


def joined_rows(stream, *, work, manifest, summary):
    """只保留下一条决策。错位、漏行、文件被替换时不发布 train.jsonl。"""
    seen = line = 0
    checksum = hashlib.sha256()
    with (work / "decisions.jsonl").open("rb") as f:
        def advance():
            raw = f.readline()
            checksum.update(raw)
            return json.loads(raw) if raw else None

        current = advance()
        for count, expected in manifest["blocks"]:
            block = hashlib.sha256()
            for _ in range(count):
                raw = stream.readline()
                if not raw:
                    raise RuntimeError("主集提前结束，禁止使用错位标点")
                line += 1
                block.update(raw)
                decision = None
                if current is not None:
                    if current["source_line"] < line:
                        raise RuntimeError("标点文件存在重复行或顺序错误")
                    if current["source_line"] == line:
                        decision = current
                        seen += 1
                        current = advance()
                yield raw, decision
            if block.hexdigest() != expected:
                raise RuntimeError(f"主集内容已变动，检查至第 {line} 行")
        if stream.readline() or current is not None or seen != manifest["counts"]["candidates"]:
            raise RuntimeError("主集与标点审查行数不一致")
        if checksum.hexdigest() != summary["decisions_sha256"]:
            raise RuntimeError("标点文件校验失败，请重新运行 decide")
