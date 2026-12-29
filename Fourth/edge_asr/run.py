#!/usr/bin/env python3
"""全量时间戳首尾短窗盲转录，生成独立复核清单和 Data Studio 只读索引。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import sys
from time import monotonic

import orjson

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_studio.sources import DEFAULT_ROOT, audio_name, discover
from edge_asr import plan, report
from zero_asr import checkpoint as ck
from zero_asr.infer import Model

DATA = DEFAULT_ROOT.parent


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="默认读取其中的 final/timestamped.jsonl")
    p.add_argument("--jsonl", type=Path, help="另选完整时间戳清单")
    p.add_argument("--audio-root", type=Path, help="与审听网站一致的相对音频基准目录")
    p.add_argument("--provenance", type=Path, help="独立清单的来源映射，默认查找同级 provenance.jsonl")
    p.add_argument("--output-dir", type=Path, default=DATA / "timestamp_audit/edge_asr")
    p.add_argument("--state-dir", type=Path, default=DATA / "data_studio_cache",
                   help="可选复用网站已完成的行号索引，只读")
    p.add_argument("--asr-model", type=Path, default=Path("/data/yb/models/Qwen3-ASR-1.7B"))
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--workers", type=int, default=64, help="所有卡合计音频读取线程")
    p.add_argument("--batch-size", type=int, default=512, help="每卡 ASR 片段数上限")
    p.add_argument("--audio-budget-seconds", type=int, default=3072)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--context-ms", type=int, default=3000, help="向标注内取的时长")
    p.add_argument("--pad-ms", type=int, default=200, help="向标注外留的余量")
    p.add_argument("--block-rows", type=int, default=1024, help="断点分片录音数")
    p.add_argument("--pilot", action="store_true", help="均匀分散选至多 8 个分片，全量时复用")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="只准备文件偏移索引")
    mode.add_argument("--report-only", action="store_true", help="从已完成分片汇总，无需模型")
    a = p.parse_args(argv)
    if a.provenance and not a.jsonl:
        p.error("--provenance 请搭配 --jsonl")
    a.gpus = [x.strip() for x in a.gpus.split(",")]
    if (not all(x.isdecimal() for x in a.gpus) or len(set(map(int, a.gpus))) != len(a.gpus)):
        p.error("--gpus 需要不重复的卡号")
    if min(a.workers, a.batch_size, a.audio_budget_seconds, a.max_new_tokens, a.block_rows) < 1:
        p.error("线程、批量、预算、生成上限和分片大小必须为正数")
    if not 400 <= a.context_ms <= 15000 or not 0 <= a.pad_ms <= 1000:
        p.error("取窗范围为 400～15000 ms，外侧余量为 0～1000 ms")
    a.output_dir, a.state_dir, a.asr_model = a.output_dir.resolve(), a.state_dir.resolve(), a.asr_model.resolve()
    return a


def decode(job, src, args):
    from edge_asr.windows import failed, prepare
    n, raw, entry = job
    try:
        row = orjson.loads(raw.removeprefix(b"\xef\xbb\xbf"))
        audio_name(row)
    except (ValueError, AttributeError, TypeError) as exc:
        if entry is not None:
            raise ValueError(f"第 {n} 行无法核对来源，{exc}") from exc
        return dict(line=n, audio="", edges=[failed(s, exc) for s in ("head", "tail")])
    item = prepare(n, row, entry, src.audio_root, args.context_ms, args.pad_ms)
    if src.final and entry is None:
        item["grade"] = "A"
    return item


class Progress:
    def __init__(self, ctx, cards, total, reused):
        self.cards, self.total, self.reused = cards, total, reused
        self.started = monotonic()
        self.next = ctx.Value("i", cards)
        self.counts = ctx.Array("q", 4)

    def claim(self, rank, parts):
        yield parts[rank]
        while True:
            with self.next.get_lock():
                i = self.next.value
                if i >= len(parts):
                    return
                self.next.value += 1
            yield parts[i]

    def update(self, rows):
        suspect = [sum(r["edges"][i]["category"] == "suspect" for r in rows) for i in range(2)]
        errors = sum(any(e["category"] == "error" for e in r["edges"]) for r in rows)
        with self.counts.get_lock():
            for i, value in enumerate((len(rows), *suspect, errors)):
                self.counts[i] += value
            new, head, tail, failed = self.counts[:]
        speed = new / max(monotonic() - self.started, 1e-6)
        done = new + self.reused
        eta = (self.total - done) / speed / 60
        return (f"全卡 {done:,}/{self.total:,} 条，复用 {self.reused:,}，新增 {new:,}，"
                f"其中开头疑似 {head:,}，末尾疑似 {tail:,}，检查失败 {failed:,}，"
                f"{speed:.2f} 条/s，预计剩余 {eta:.1f} 分钟")


def worker(args, src, rank, pending, progress):
    gpu = args.gpus[rank]
    model = Model(args, gpu)
    from edge_asr.windows import evaluate
    threads, extra = divmod(args.workers, progress.cards)
    with ThreadPoolExecutor(max(1, threads + int(rank < extra))) as pool:
        parts = progress.claim(rank, pending)

        def read(part):
            return [pool.submit(decode, job, src, args) for job in plan.jobs(src, part)]

        part = next(parts)
        batch = read(part)
        while part:
            inputs = [f.result() for f in batch]
            following = next(parts, None)
            batch = read(following) if following else None
            rows = evaluate(model, inputs)
            ck.save(ck.result_file(args.output_dir, part), b"".join(map(ck.line, rows)))
            print(f"[GPU {gpu}] 分片 {part['id']}，{progress.update(rows)}，{model.performance()}", flush=True)
            part = following


def launch(args, src, parts):
    root = args.output_dir
    (root / "blocks").mkdir(exist_ok=True)
    pending = [p for p in parts if not ck.result_file(root, p).is_file()]
    total = sum(p["count"] for p in parts)
    reused = total - sum(p["count"] for p in pending)
    print(f"[断点] 目标 {total:,} 条录音，已有 {reused:,} 条，剩余 {len(pending):,} 片", flush=True)
    if not pending:
        return
    if args.report_only:
        raise ValueError("仍有未完成分片，请去掉 --report-only 继续运行")
    ctx = mp.get_context("spawn")
    cards = min(len(args.gpus), len(pending))
    progress = Progress(ctx, cards, total, reused)
    print(f"[开始] GPU {args.gpus[:cards]}，每卡批量上限 {args.batch_size}，"
          f"窗口向内 {args.context_ms} ms，向外 {args.pad_ms} ms", flush=True)
    processes = []
    try:
        for rank in range(cards):
            p = ctx.Process(target=worker, args=(args, src, rank, pending, progress))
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
    sources, warnings = discover(args.root, args.jsonl, args.audio_root, args.provenance)
    for msg in warnings:
        print("[提醒]", msg, flush=True)
    src = sources.get("file" if args.jsonl else "final")
    if not src or src.shards:
        raise ValueError("需要 final/timestamped.jsonl 或用 --jsonl 指定完整清单")
    if args.provenance and not src.provenance:
        raise ValueError("指定的来源清单不可用")
    src = replace(src, plan={})  # avoid sending the full alignment plan to each card
    print(f"[输入] {src.path}\n[来源] {src.provenance or '无干声映射，使用清单音频'}", flush=True)
    with plan.workspace(args, src) as signature:
        if not (args.prepare_only or args.report_only):
            ck.pin_model(args)
        state = plan.prepare(args, src, signature)
        print(f"[清单] {state['rows']:,} 条录音，{len(state['parts']):,} 片", flush=True)
        if args.prepare_only:
            return
        parts = plan.selected(state, args.pilot)
        launch(args, src, parts)
        return report.publish(args, src, state, parts)


if __name__ == "__main__":
    try:
        run(parse())
    except KeyboardInterrupt:
        sys.exit("\n[中断] 已保存完整分片，原命令可续跑。")
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(f"[错误] {exc}")
