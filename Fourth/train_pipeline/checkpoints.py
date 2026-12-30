"""Immutable per-shard outputs and input checks for a restartable CPU run."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

import mix_chunk_lengths as mix
import orjson
import sources
import stages

from bc_realign.resegment import new_dir


def read(path):
    return orjson.loads(path.read_bytes())


def save(path, value):
    temp = path.with_name("." + path.name + ".tmp")
    temp.write_bytes(
        orjson.dumps(value, option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE)
    )
    temp.replace(path)


def identity(path):
    state = path.stat()
    return [state.st_size, state.st_mtime_ns]


def require_files(folder, files):
    for name, expected in files.items():
        path = folder / name
        if not path.is_file() or identity(path) != expected:
            raise ValueError(f"断点文件已更改或缺失 {path}")


def config(args, defaults):
    """Remember explicit paths across CLI invocations, including a bare 'all' resume."""
    path = args.root / "recipe.json"
    previous = read(path) if path.is_file() else {}
    files = {}
    for name, default in defaults.items():
        value = (
            getattr(args, name, None) or previous.get("paths", {}).get(name) or default
        )
        files[name] = Path(value).expanduser().resolve(strict=True)
    recipe = {
        "version": 1,
        "paths": {k: str(v) for k, v in files.items()},
        "inputs": {k: identity(v) for k, v in files.items()},
        "shard_rows": args.shard_rows or previous.get("shard_rows", 2048),
        "seed": args.seed if args.seed is not None else previous.get("seed", 42),
        "percent": 2,
    }
    if previous:
        if recipe != previous:
            raise ValueError(
                "输入文件、路径或参数已变化，请使用新的 --root，避免混用断点"
            )
    else:
        if args.stage not in ("prepare", "all"):
            raise ValueError("请先执行 prepare")
        if any(
            p.name != ".lock" and p.name != ".recipe.json.tmp"
            for p in args.root.iterdir()
        ):
            raise ValueError("新任务请选择空目录")
        save(path, recipe)
    return recipe


def verify_inputs(recipe):
    if {k: identity(Path(v)) for k, v in recipe["paths"].items()} != recipe["inputs"]:
        raise ValueError("处理期间输入文件发生变化，未发布结果")


def split_parts(path, source, rows):
    with path.open("rb", buffering=4 << 20) as stream:
        start = count = 0
        for raw in stream:
            count += 1
            if count % rows == 0:
                yield {
                    "source": source,
                    "first": count - rows + 1,
                    "rows": rows,
                    "start": start,
                    "stop": stream.tell(),
                }
                start = stream.tell()
            if count % 250000 == 0:
                print(f"[准备] {source} 已定位 {count:,} 行", flush=True)
        if count % rows:
            yield {
                "source": source,
                "first": count - count % rows + 1,
                "rows": count % rows,
                "start": start,
                "stop": stream.tell(),
            }
        if not count and source in ("main", "residual"):
            raise ValueError(f"清单为空 {path}")


def prepare(root, recipe, workers):
    files = {k: Path(v) for k, v in recipe["paths"].items()}
    print(f"[术语] 第一批 {files['tts1']}，第二批 {files['tts2']}", flush=True)
    folder = root / "prepare"
    if not folder.exists():
        with new_dir(folder) as dest:
            aux = sources.prepare_sources(
                files["tts1"], files["tts2"], files["residual"], dest, workers
            )
            jobs = []
            for name in ("main", "tts1", "tts2", "residual"):
                path = files["timestamps"] if name == "main" else dest / f"{name}.jsonl"
                jobs.extend(split_parts(path, name, recipe["shard_rows"]))
            verify_inputs(recipe)
            manifest = {
                "sources": aux,
                "parts": jobs,
                "files": {p.name: identity(p) for p in dest.glob("*.jsonl")},
            }
            save(dest / "plan.json", manifest)
    manifest = read(folder / "plan.json")
    require_files(folder, manifest["files"])
    parts = []
    for number, job in enumerate(manifest["parts"]):
        name = job["source"]
        orig = files["timestamps" if name == "main" else name]
        path = orig if name == "main" else folder / f"{name}.jsonl"
        parts.append(dict(job, id=f"{number:06d}", path=path, audio_root=orig.parent))
    aux = manifest["sources"]
    print(
        f"[术语] 第一批独有 {aux['first_only_terms']:,} 个术语，保留 {aux['tts1']:,} 行。"
        f"重合 {aux['shared_terms']:,} 个术语，替换第一批 {aux['tts1_replaced']:,} 行。"
        f"第二批合格录音全部保留 {aux['tts2']:,} 行。",
        flush=True,
    )
    print(
        f"[准备] 共 {len(parts):,} 片，去人声 {aux['residual']:,} 行。"
        f"第一、二批分别过滤尖括号正文 {aux['tts1_filtered']:,}、{aux['tts2_filtered']:,} 行。",
        flush=True,
    )
    return parts


def ordered(func, jobs, workers):
    with (
        ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    ) as pool:
        yield from mix.ordered(pool, func, jobs, workers)


def stage_root(root, name):
    """Reuse the base shards and isolate the revised entity migration."""
    return root / "v2" if name == "entities" else root


def _run_part(root, name, part):
    folder = stage_root(root, name) / name / part["id"]
    with new_dir(folder) as dest:
        counts = getattr(stages, name)(root, part, dest)
        expected = part["rows"] if name == "build" else part["kept"]
        if counts["rows"] + counts["rejected"] != expected:
            raise ValueError(f"{name} 分片 {part['id']} 行数不守恒")
        save(
            dest / "done.json",
            {"counts": counts, "files": {p.name: identity(p) for p in dest.iterdir()}},
        )
    return counts


def stage(root, name, parts, workers, *, run):
    """Resume only published jobs. Never skip a half-written shard."""
    folder = stage_root(root, name) / name
    todo = []
    total = Counter()
    for part in parts:
        sub = folder / part["id"]
        if not sub.exists():
            todo.append((root, name, part))
            continue
        done = read(sub / "done.json")
        require_files(sub, done["files"])
        total.update(done["counts"])
    if todo and not run:
        raise ValueError(f"请先完成 {name}，还差 {len(todo)} 片")
    reuse = len(parts) - len(todo)
    if todo:
        print(f"[{name}] 复用 {reuse}/{len(parts)} 片，{workers} 进程", flush=True)
        began = monotonic()
        prior = total["rows"]
        for index, counts in enumerate(ordered(_run_part, todo, workers), reuse + 1):
            total.update(counts)
            if index == reuse + 1 or index % 10 == 0 or index == len(parts):
                speed = (total["rows"] - prior) / max(0.001, monotonic() - began)
                print(
                    f"[{name}] {index}/{len(parts)} 片，{total['rows']:,} 行，"
                    f"拒收 {total['rejected']:,}，清理 {total['changed_turns']:,} 轮，"
                    f"迁移 {total['migrated_turns']:,} 组，{speed:.1f} 行/s",
                    flush=True,
                )
    if name == "build":
        if not total["main"]:
            raise ValueError(
                "主集没有有效记录，请检查 build 下的 rejected.jsonl 和音频挂载"
            )
        offset = 0
        for part in parts:
            count = read(folder / part["id"] / "done.json")["counts"].get("rows", 0)
            part.update(base=offset, kept=count)
            offset += count
    return total
