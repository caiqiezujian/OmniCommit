"""Join once. Each atomic block has a fixed source range even in the pilot."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import orjson

from .inputs import iter_jobs

VERSION = 1
BLOCK = 128


def line(data):
    return orjson.dumps(data, option=orjson.OPT_APPEND_NEWLINE)


def save(path, data):
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / path.name
        stage.write_bytes(data)
        stage.replace(path)


def stamp(path):
    st = path.stat()
    return [str(path), st.st_size, st.st_mtime_ns]


def sources(args):
    return dict(version=VERSION, events=stamp(args.events), timestamps=stamp(args.timestamps),
                audio_root=str(args.audio_root), shift_ms=args.shift_ms)


@contextmanager
def workspace(args):
    root = args.output_dir
    expected = sources(args)  # A missing input must never leave an empty checkpoint.
    if any(p.is_relative_to(root) for p in (args.events, args.timestamps, args.asr_model)):
        raise ValueError("保护原始文件，输出目录不能包含原始输入或模型")
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "inputs.json"
    if not marker.exists() and any(root.iterdir()):
        raise ValueError(f"请使用空的 --output-dir，保护已有文件 {root}")
    if not marker.exists():
        with marker.open("xb") as f:
            f.write(line(expected))
    with marker.open("rb") as lock:
        if sys.platform == "linux":
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("该目录已有复核进程，请勿同时运行") from None
        signature = orjson.loads(lock.read())
        if signature != expected:
            raise ValueError("输入、音频根目录或偏移配置已变动，请换新 --output-dir")
        yield signature


def pin_model(args):
    model = args.asr_model
    if not (model / "config.json").is_file():
        raise ValueError(f"找不到本地 Qwen3-ASR 模型配置 {model / 'config.json'}")
    settings = dict(model=str(model), max_new_tokens=args.max_new_tokens,
                    files=[stamp(p) for p in sorted(model.iterdir()) if p.is_file()
                           and p.suffix in (".json", ".bin", ".safetensors")])
    path = args.output_dir / "model.json"
    if not path.exists():
        save(path, line(settings))
    if orjson.loads(path.read_bytes()) != settings:
        raise ValueError("模型或生成上限与断点不符，请更换 --output-dir")


def prepare(args, signature):
    root = args.output_dir
    plan = root / "plan.json"
    jobs = root / "jobs.jsonl"
    if plan.exists():
        state = orjson.loads(plan.read_bytes())
        if state["signature"] != signature or state["size"] != jobs.stat().st_size:
            raise ValueError("预处理断点不完整，请更换 --output-dir")
        return state
    print(f"[准备] 只关联 {args.events} 列出的切换点，顺序扫描 {args.timestamps}", flush=True)
    parts, last, recordings, count = [], 0, 0, 0
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / jobs.name
        with stage.open("wb") as f:
            for count, job in enumerate(iter_jobs(args.events, args.timestamps), 1):
                if (count-1) % BLOCK == 0:
                    digest = sha256()
                    parts.append(dict(id=len(parts), offset=f.tell(), size=0, count=0))
                data = line(job)
                digest.update(data)
                part = parts[-1]
                part["count"] += 1
                part["size"] += len(data)
                f.write(data)
                if job["line"] != last:
                    last = job["line"]
                    recordings += 1
                if count % BLOCK == 0:
                    part["sha"] = digest.hexdigest()
                if count == 1 or count % 10000 == 0:
                    print(f"[准备] 已关联 {count:,} 处，扫描至时间戳第 {last:,} 行", flush=True)
            if parts:
                parts[-1]["sha"] = digest.hexdigest()
        if sources(args) != signature:
            raise ValueError("扫描期间输入已改变，请在输入稳定后用新目录运行")
        state = dict(signature=signature, parts=parts, count=count, recordings=recordings,
                     size=stage.stat().st_size)
        stage.replace(jobs)
        save(plan, line(state))
    return state


def select(parts, pilot):
    # Eight spread-out full blocks allow one batch group per card, no extra
    # pilot-only work, and deterministic reuse when moving on to all events.
    if not pilot or len(parts) <= 8:
        return parts
    n = len(parts) - int(parts[-1]["count"] < BLOCK)
    return [parts[(2*i+1)*n//16] for i in range(8)]


def read_block(stream, part):
    stream.seek(part["offset"])
    data = stream.read(part["size"])
    if sha256(data).hexdigest() != part["sha"] or data.count(b"\n") != part["count"]:
        raise ValueError(f"预处理清单分片 {part['id']} 已改变")
    return [orjson.loads(raw) for raw in data.splitlines()]


def result_file(root, part):
    return root / "blocks" / f"{part['id']:07d}.jsonl"


def results(root, parts):
    """Check every event, including reused blocks, before publishing anything."""
    with (root / "jobs.jsonl").open("rb") as f:
        for part in parts:
            rows = result_file(root, part).read_bytes().splitlines()
            jobs = read_block(f, part)
            if len(rows) != len(jobs):
                raise ValueError(f"结果分片 {part['id']} 不完整")
            for raw, job in zip(rows, jobs):
                row = orjson.loads(raw)
                if (row["line"], row["index"], row["audio"], row["cut_ms"]) != (
                        job["line"], job["index"], job["audio"], job["left"]["end_ms"]):
                    raise ValueError(f"结果分片 {part['id']} 与输入不一致")
                yield row, job["offset"]
