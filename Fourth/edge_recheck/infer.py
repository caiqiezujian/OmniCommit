"""Batch only the unresolved long tails, keeping raw ASR output for offline scoring."""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import wait
from time import monotonic

import orjson

from data_studio.sources import audio_name, read_at, sha
from zero_asr import checkpoint as ck
from zero_asr.infer import Model


def _read(source, jobs):
    with source.open("rb", buffering=64 * 1024) as stream:
        for job in jobs:
            raw = read_at(stream, job["offset"])
            if sha(raw) != job["source_sha256"]:
                raise ValueError(f"原始时间戳第 {job['line']} 行内容已变化")
            row = orjson.loads(raw.removeprefix(b"\xef\xbb\xbf"))
            if audio_name(row) != job["audio"]:
                raise ValueError(f"原始时间戳第 {job['line']} 行音频错位")
            yield job, row


def _load(job, row, root, context_ms):
    from data_studio.sources import timed

    from .audio import prepare

    result = {k: job[k] for k in ("line", "audio", "source_sha256")}
    try:
        stamps = row["timestamps"]
        if all(type(s.get("index")) is int for s in stamps):
            stamps = sorted(stamps, key=lambda t: t["index"])
        win = prepare(row, job, root, context_ms)
        if abs(win["duration_ms"] - job["duration_ms"]) > 1.01:
            raise ValueError("音频长度与首轮不符，请检查音频版本")
        # Keep an explicit time boundary for a future recast. No waveform is rewritten.
        prev = [p for p in timed(row) if p["parent"] < len(stamps)]
        end = max((s["end_ms"] for s in stamps[:-1]), default=0)
        last_start = stamps[-1]["start_ms"]
        if prev and (max(p["end"] for p in prev) > end or end > last_start):
            win["overlap"] = True
        win.update(
            block_count=len(stamps),
            last_start_ms=last_start,
            previous_end_ms=end,
            first_start_ms=stamps[0]["start_ms"],
        )
        result.update(win)
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        OverflowError,
    ) as e:
        result.update(error="read_error", detail=str(e)[:400])
    return result


def transcribe(model, rows):
    targets = [r for r in rows if "wav" in r]
    if targets:
        answers = model.transcribe([r.pop("wav") for r in targets])
        for r, answer in zip(targets, answers, strict=True):
            if isinstance(answer, Exception):
                r.update(error="asr_error", detail=str(answer)[:400])
            else:
                r["language"], r["text"] = answer
    return rows


def _worker(args, src, parts, rank, cards, counters, start, total, reused):
    gpu = args.gpus[rank]
    model = Model(args, gpu)
    root = args.output_dir
    reads, extra = divmod(args.workers, cards)
    with ThreadPoolExecutor(max(1, reads + int(rank < extra))) as pool, (root / "jobs.jsonl").open("rb") as f:

        def fetch(part):
            jobs = ck.read_block(f, part)
            return [
                pool.submit(_load, job, row, src.audio_root, args.context_ms)
                for job, row in _read(src.path, jobs)
            ]

        part = parts[rank]
        pending = fetch(part)
        while part:
            rows = [r.result() for r in pending]
            with counters.get_lock():
                i = counters[0]
                counters[0] += 1
            following = parts[i] if i < len(parts) else None
            pending = fetch(following) if following else None
            transcribe(model, rows)
            ck.save(ck.result_file(root, part), b"".join(map(ck.line, rows)))
            with counters.get_lock():
                counters[1] += len(rows)
                counters[2] += sum("error" in r for r in rows)
                _, done, errors = counters[:]
            rate = done / max(monotonic() - start, 0.001)
            eta = (total - reused - done) / rate / 60
            print(
                f"[GPU {gpu}] 分片 {part['id']}，全卡 {reused + done:,}/{total:,} 条，复用 {reused:,}，"
                f"本次失败 {errors:,}，{rate:.2f} 条/s，预计剩余 {eta:.1f} 分钟，"
                f"{model.performance()}",
                flush=True,
            )
            part = following


def launch(args, src, state):
    root = args.output_dir
    (root / "blocks").mkdir(exist_ok=True)
    parts = state["parts"]
    pending = [p for p in parts if not ck.result_file(root, p).is_file()]
    total = sum(p["count"] for p in parts)
    reused = total - sum(p["count"] for p in pending)
    print(f"[复跑] 目标 {total:,} 条，已有 {reused:,} 条，剩余 {len(pending):,} 片", flush=True)
    if not pending:
        return
    if args.stage == "report":
        raise ValueError("还有未完成的复跑分片，请先运行 infer")
    if reused and not (root / "model.json").is_file():
        raise ValueError("已有分片缺少模型记录，请更换 --output-dir")
    ck.pin_model(args)
    ctx = mp.get_context("spawn")
    cards = min(len(pending), len(args.gpus))
    counters = ctx.Array("q", [cards, 0, 0])
    start = monotonic()
    processes = []
    try:
        for rank in range(cards):
            p = ctx.Process(
                target=_worker, args=(args, src, pending, rank, cards, counters, start, total, reused)
            )
            p.start()
            processes.append(p)
        active = {p.sentinel: p for p in processes}
        while active:
            for sentinel in wait(active):
                p = active.pop(sentinel)
                p.join()
                if p.exitcode:
                    raise RuntimeError(f"GPU 子进程 {p.pid} 异常退出，已保留完整分片")
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
            p.join()
    if counters[1] + reused != total:
        raise RuntimeError("复跑行数不符")
