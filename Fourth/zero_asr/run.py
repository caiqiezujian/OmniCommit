#!/usr/bin/env python3
"""用本地 Qwen3-ASR 独立转录零间隔语种切换两侧，只导出证据与复核清单。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import sys
from time import monotonic

import orjson

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))

from zero_asr import checkpoint as ck
from zero_asr import infer, report

DATA = FOURTH / "datasets/1224"


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=DATA / "timestamp_audit/zero_switches.jsonl",
                        help="Data Studio 导出的逐点清单")
    parser.add_argument("--timestamps", type=Path, help="对应全量时间戳，默认从审听汇总读取")
    parser.add_argument("--output-dir", type=Path, help="默认为清单旁的 zero_asr 目录")
    parser.add_argument("--audio-root", type=Path, help="相对音频路径的基目录")
    parser.add_argument("--asr-model", type=Path, default=Path("/data/yb/models/Qwen3-ASR-1.7B"))
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="每卡一个模型进程")
    parser.add_argument("--workers", type=int, default=32, help="各卡合计音频预读线程数，默认 32")
    parser.add_argument("--batch-size", type=int, default=128, help="单卡每批转录片段数上限")
    parser.add_argument("--audio-budget-seconds", type=int, default=768, help="每批按最长片段补齐后的时长上限")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--shift-ms", type=int, default=320, help="可疑点左右移位复核量，0 关闭")
    parser.add_argument("--pilot", action="store_true", help="分散选取至多 1024 个位置，全量运行复用")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="只关联两个清单，不加载模型")
    mode.add_argument("--report-only", action="store_true", help="仅从已完成的全部目标分片重新生成报告")
    args = parser.parse_args(argv)
    args.gpus = [s.strip() for s in args.gpus.split(",")]
    if (not all(x.isdecimal() for x in args.gpus)
            or len(set(map(int, args.gpus))) != len(args.gpus)):
        parser.error("--gpus 请使用不重复的卡号，如 0,1,2,3")
    if min(args.workers, args.batch_size, args.audio_budget_seconds, args.max_new_tokens) < 1:
        parser.error("线程、批量、音频预算和生成上限必须为正数")
    if not 0 <= args.shift_ms <= 1000:
        parser.error("--shift-ms 允许 0～1000")
    args.events = args.events.resolve()
    summary = args.events.with_name("summary.json")
    if not args.timestamps and summary.is_file():
        meta = orjson.loads(summary.read_bytes())
        if meta.get("exports", {}).get("zero") == args.events.name and meta.get("input"):
            args.timestamps = Path(meta["input"])
    args.timestamps = (args.timestamps or DATA / "bc_parallel_switch/final/timestamped.jsonl").resolve()
    args.output_dir = (args.output_dir or args.events.parent / "zero_asr").resolve()
    args.asr_model = args.asr_model.resolve()
    if not args.audio_root:
        plan = args.timestamps.parent.parent / "first/plan.json"
        if plan.is_file():
            folder = orjson.loads(plan.read_bytes()).get("audio_root")
            if folder:
                args.audio_root = Path(folder)
    args.audio_root = (args.audio_root or args.timestamps.parent).resolve()
    return args


class Progress:
    def __init__(self, ctx, total, reused, cards):
        self.total, self.reused = total, reused
        self.started = monotonic()
        self.next = ctx.Value("i", cards)
        self.counts = ctx.Array("q", 4)

    def claim(self, rank, parts):
        # Reserve the first block per worker, even if one model loads much faster.
        yield parts[rank]
        while True:
            with self.next.get_lock():
                i = self.next.value
                if i >= len(parts):
                    break
                self.next.value += 1
            yield parts[i]

    def update(self, rows):
        with self.counts.get_lock():
            self.counts[0] += len(rows)
            self.counts[1] += sum(r["category"] in report.SUSPECT for r in rows)
            self.counts[2] += sum(r["category"] in report.ERRORS for r in rows)
            self.counts[3] += sum("probe_asr" in r for r in rows)
            new, suspects, errors, probes = self.counts[:]
        speed = new / max(monotonic() - self.started, 1e-6)
        done = new + self.reused
        eta = (self.total - done) / speed / 60
        return (f"全卡 {done:,}/{self.total:,} 处，复用 {self.reused:,}，本次新增 {new:,}，"
                f"其中疑似 {suspects:,}，未完成 {errors:,}，移位对照 {probes:,}，"
                f"{speed:.2f} 处/s，预计剩余 {eta:.1f} 分钟")


def worker(args, rank, pending, progress):
    gpu = args.gpus[rank]
    model = infer.Model(args, gpu)
    threads, extra = divmod(args.workers, len(args.gpus))
    readers = max(1, threads + int(rank < extra))
    root = args.output_dir
    with (root / "jobs.jsonl").open("rb") as f, ThreadPoolExecutor(readers) as pool:
        parts = progress.claim(rank, pending)

        def schedule(part):
            return [pool.submit(infer.load, job, args.audio_root, args.shift_ms)
                    for job in ck.read_block(f, part)]

        part = next(parts)
        batch = schedule(part)
        while part:
            following = next(parts, None)
            prefetch = schedule(following) if following else None
            rows = infer.evaluate(model, [future.result() for future in batch])
            ck.save(ck.result_file(root, part), b"".join(map(ck.line, rows)))
            print(f"[GPU {gpu}] 分片 {part['id']}，{progress.update(rows)}，{model.performance()}", flush=True)
            part, batch = following, prefetch


def launch(args, parts):
    root = args.output_dir
    (root / "blocks").mkdir(exist_ok=True)
    pending = [p for p in parts if not ck.result_file(root, p).is_file()]
    total = sum(p["count"] for p in parts)
    reused = total - sum(p["count"] for p in pending)
    print(f"[断点] 本轮目标 {total:,} 处，已有 {reused:,} 处，剩余 {len(pending):,} 片", flush=True)
    if not pending:
        return
    if args.report_only:
        raise ValueError("所选范围仍有未完成分片，请去掉 --report-only 续跑")
    ctx = mp.get_context("spawn")
    cards = min(len(args.gpus), len(pending))
    progress = Progress(ctx, total, reused, cards)
    print(f"[启动] GPU {args.gpus[:cards]}，每卡批量上限 {args.batch_size}，"
          f"每批音频预算 {args.audio_budget_seconds}s，移位 {args.shift_ms} ms", flush=True)
    processes = []
    try:
        for rank in range(cards):
            p = ctx.Process(target=worker, args=(args, rank, pending, progress))
            p.start()
            processes.append(p)
        active = {p.sentinel: p for p in processes}
        while active:
            for sentinel in wait(active):
                p = active.pop(sentinel)
                p.join()
                if p.exitcode:
                    raise RuntimeError(f"转录进程 {p.pid} 异常退出，已保留完整分片")
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
            p.join()
    if progress.counts[0] + reused != total:
        raise RuntimeError("处理数量与计划不符，未发布报告")


def run(args):
    with ck.workspace(args) as signature:
        plan = ck.prepare(args, signature)
        print(f"[关联] 共 {plan['count']:,} 处，涉及 {plan['recordings']:,} 条录音", flush=True)
        if args.prepare_only:
            return
        parts = ck.select(plan["parts"], args.pilot)
        if parts and not args.report_only:
            ck.pin_model(args)
        launch(args, parts)
        return report.publish(args, plan, parts)


if __name__ == "__main__":
    try:
        run(parse())
    except KeyboardInterrupt:
        sys.exit("\n[中断] 已写完的分片保留，原命令可续跑。")
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(f"[错误] {exc}")
