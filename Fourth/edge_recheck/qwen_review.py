#!/usr/bin/env python3
"""仅用本地 Qwen 27B 复核上一轮仍待复核的首尾文本。prepare 和 finish 在 CPU 运行。"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
from multiprocessing.connection import wait
from pathlib import Path
from time import monotonic

HERE = Path(__file__).resolve().parent
if __package__ in ("", None):
    sys.path.insert(0, str(HERE.parent))

from bc_realign import resegment as shards
from edge_recheck.qwen_prompt import parse

AUDIT = HERE.parent / "datasets/1224/timestamp_audit"


def _code():
    paths = [
        HERE / name for name in ("qwen_prompt.py", "qwen_examples.py", "qwen_engine.py")
    ]
    paths.append(HERE.parent / "bc_realign/resegment_vllm.py")
    return {p.name: shards.sha(p.read_text(encoding="utf8").encode()) for p in paths}


def _config(args, manifest):
    model = args.model.resolve()
    files = [model / "config.json", *sorted(model.glob("*.safetensors"))]
    files.extend(
        p
        for p in sorted(model.iterdir())
        if p.is_file()
        and p.name.startswith(("tokenizer", "chat_template", "generation_config"))
    )
    return {
        "manifest": shards.sha(shards.dump(manifest)),
        "model": str(model),
        "files": [shards.fingerprint(p) for p in files],
        "code": _code(),
        "tp": args.tp,
        "max_model_len": args.max_model_len,
        "retries": args.retries,
    }


def _read(work, part, signature):
    rows = shards.read_part(work, part)
    answers = shards.read_result(work, part, signature)
    for row, result in zip(rows, answers, strict=True):
        if result.get("line") != row["line"]:
            raise ValueError(f"分片 {part['name']} 行号不匹配")
        answer = result["answer"]
        if "blocked" in row:
            if answer != {"blocked": row["blocked"]}:
                raise ValueError("无有效证据的记录出现了模型结论")
        elif "verdict" in answer:
            if set(answer) != {"verdict", "attempts"} or not answer["attempts"]:
                raise ValueError("模型结论格式错误")
            parse(row["job"], shards.dump(answer["verdict"]))
        elif not answer.get("error"):
            raise ValueError(f"原始第 {row['line']} 行缺少推理结果")
        yield row, answer


def _worker(args, devices, parts, counter, progress, signature, start):
    if hasattr(os, "setsid"):
        os.setsid()
    os.environ["CUDA_VISIBLE_DEVICES"] = devices
    from edge_recheck.qwen_engine import Generator

    engine = Generator(
        str(args.model.resolve()),
        args.tp,
        args.batch_size,
        args.max_model_len,
        args.gpu_memory,
        args.retries,
        queue_size=1024,
    )
    while True:
        with counter.get_lock():
            idx = counter.value
            counter.value += 1
        if idx >= len(parts):
            return
        part = parts[idx]
        rows = shards.read_part(args.work, part)
        jobs = [r["job"] for r in rows if "job" in r]
        answers = engine.generate(jobs)
        if len(answers) != len(jobs):
            raise RuntimeError(f"分片 {part['name']} 推理返回数不符")
        pending = iter(answers)
        results = [
            {
                "line": r["line"],
                "answer": next(pending) if "job" in r else {"blocked": r["blocked"]},
            }
            for r in rows
        ]
        shards.write_result(args.work, part, signature, results)
        with progress.get_lock():
            progress[0] += len(rows)
            progress[1] += sum("error" in a for a in answers)
            progress[2] += sum(a["attempts"] for a in answers)
            done, failed, requests = progress[:]
        speed = done / max(0.001, monotonic() - start)
        total = sum(p["count"] for p in parts)
        print(
            f"[GPU {devices}] {part['name']}，本次各卡 {done:,}/{total:,}，请求 {requests:,}，无有效回答 {failed:,}，{speed:.2f} 条/s，剩余约 {(total - done) / speed / 60:.1f} 分钟",
            flush=True,
        )


def _launch(args, devices, parts, signature):
    ctx = mp.get_context("spawn")
    counter, progress = ctx.Value("i", 0), ctx.Array("q", 3)
    active = {}
    start = monotonic()
    try:
        for group in devices[: len(parts)]:
            child = ctx.Process(
                target=_worker,
                args=(args, group, parts, counter, progress, signature, start),
            )
            child.start()
            active[child.sentinel] = child
        while active:
            for key in wait(list(active)):
                child = active.pop(key)
                child.join()
                if child.exitcode:
                    shards.stop_worker(child)
                    raise RuntimeError(
                        f"推理进程 {child.pid} 异常退出 {child.exitcode}，请原命令续跑"
                    )
    finally:
        for child in active.values():
            shards.stop_worker(child)
        for child in active.values():
            child.join(timeout=15)
            if child.is_alive():
                child.kill()
                child.join()


def _infer(args, manifest, parts):
    devices = shards.groups(args.gpus, args.tp)
    config = _config(args, manifest)
    shards.pin(args.work / "inference.json", config)
    signature = shards.sha(shards.dump(config))
    todo = []
    reused = 0
    for part in parts:
        if (args.work / "answers" / part["name"]).is_file():
            reused += sum(1 for _ in _read(args.work, part, signature))
        else:
            todo.append(part)
    print(
        f"[推理] 已复用 {reused:,} 条，剩余 {len(todo)} 片，GPU {devices}，每组并发上限 {args.batch_size}",
        flush=True,
    )
    if todo:
        _launch(args, devices, todo, signature)
        for part in todo:
            if not (args.work / "answers" / part["name"]).is_file():
                raise RuntimeError(f"分片未完成 {part['name']}，请原命令续跑")
    print("[推理完成] 请运行 finish" + (" --pilot" if args.pilot else ""))
    return reused


def _finish(args, manifest, parts, expected):
    from edge_recheck.qwen_data import finish

    config = shards.load(args.work / "inference.json")
    if (
        config["manifest"] != shards.sha(shards.dump(manifest))
        or config["code"] != _code()
    ):
        raise ValueError("输入清单、提示或推理代码已变化，禁止混用")
    signature = shards.sha(shards.dump(config))
    answers = {}
    for part in parts:
        if not (args.work / "answers" / part["name"]).is_file():
            raise ValueError(f"缺少分片 {part['name']}，请先续跑 infer")
        for r, answer in _read(args.work, part, signature):
            if r["line"] in answers:
                raise ValueError(f"分片中原始行号重复 {r['line']}")
            answers[r["line"]] = (r["pos"], r["offset"], r["digest"], answer)
    if len(answers) != expected:
        raise ValueError("结果数量与清单不符")
    return finish(args, manifest, answers, config["model"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="step", required=True)
    a = sub.add_parser("prepare", help="核对两份待复核清单，按语种和原因抽样")
    b = sub.add_parser("infer", help="仅加载本地 Qwen 27B，可断点续跑")
    c = sub.add_parser("finish", help="核实引文、导出四份建议和时间戳副本")
    c.add_argument(
        "--final",
        action="store_true",
        help="使用 Qwen 的文字结论，合并三轮可用记录并标出去尾区间，不重新推理",
    )
    c.add_argument("--triage-dir", type=Path, help="配合 --final 读取三分类清单")
    c.add_argument(
        "--paired-dir",
        type=Path,
        help="配合 --final 追加 paired_speech 对齐成功的录音，首尾直接通过，批次标识取目录末两级",
    )
    c.add_argument(
        "--output-dir", type=Path, help="配合 --final 指定新目录，默认 timestamp_final"
    )
    for parser in (a, b, c):
        parser.add_argument(
            "--work-dir", dest="work", type=Path, default=AUDIT / "review_qwen"
        )
    for parser in (a, c):
        parser.add_argument("--workers", type=int, default=32)
    for parser in (b, c):
        parser.add_argument(
            "--pilot", action="store_true", help="只用试跑分片，默认全量含试跑"
        )
    a.add_argument("--input-dir", type=Path, default=AUDIT / "review_rejudge")
    a.add_argument("--expect-rows", type=int)
    a.add_argument("--pilot-rows", type=int, default=1024)
    b.add_argument("--model", type=Path, default=Path("/data/yb/models/Qwen3.8-27B"))
    b.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    b.add_argument("--tp", type=int, default=2)
    b.add_argument("--max-model-len", type=int, default=8192)
    b.add_argument("--batch-size", type=int, default=256)
    b.add_argument("--gpu-memory", type=float, default=0.90)
    b.add_argument(
        "--retries", type=int, default=1, help="无效格式或引文的额外重试次数"
    )
    args = p.parse_args(argv)
    if args.step == "finish":
        if args.final and args.pilot:
            p.error("--final 需要完整推理结果，不能与 --pilot 同用")
        if not args.final and (args.triage_dir or args.output_dir or args.paired_dir):
            p.error("--triage-dir、--output-dir 和 --paired-dir 仅适用于 --final")
        if args.paired_dir:
            from edge_recheck.paired_batch import FILES

            args.paired_dir = args.paired_dir.expanduser().resolve()
            for name in FILES:
                if not (args.paired_dir / name).is_file():
                    p.error(
                        f"缺少 {args.paired_dir / name}，请指定已对齐的 paired_speech 工作目录"
                    )
    if (
        not 1 <= getattr(args, "workers", 1) <= 128
        or getattr(args, "pilot_rows", 1) < 1
    ):
        p.error("进程数应为 1 到 128，试跑条数为正")
    if args.step == "infer" and not (
        1 <= args.batch_size <= 512
        and 0 < args.gpu_memory <= 1
        and args.retries >= 0
        and args.max_model_len > 512
    ):
        p.error("检查批量 1 到 512、显存比例、非负重试次数和上下文长度")
    args.work = args.work.resolve()
    try:
        if args.step == "prepare":
            from edge_recheck.qwen_data import prepare

            return prepare(args)
        with shards.exclusive(args.work):
            manifest = shards.load(args.work / "manifest.json")
            parts = [
                part for part in manifest["parts"] if not args.pilot or part["pilot"]
            ]
            expected = manifest["pilot_rows" if args.pilot else "total"]
            if not parts or sum(part["count"] for part in parts) != expected:
                raise ValueError("分片清单不完整")
            if args.step == "infer":
                return _infer(args, manifest, parts)
            return _finish(args, manifest, parts, expected)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
