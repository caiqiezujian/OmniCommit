#!/usr/bin/env python3
"""B/C 全量重切。prepare、recover 和 finish 只用 CPU，infer 在本地 GPU 上运行 Qwen。"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from contextlib import contextmanager, ExitStack
from itertools import islice
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
from time import monotonic

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bc_realign import resegment_prompt as prompt, resegment_text as text, text_screen
from bc_realign.partition import abc
from bc_realign.run import dump, fingerprint, load, pin, sha

CPU_BATCH = 64
PART_SIZE = 1024
PACK_LIMIT = 32


@contextmanager
def new_dir(output):
    if output.exists() or output.is_symlink():
        raise ValueError(f"目录已存在，请另选新目录 {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".bc_text_") as folder:
        stage = Path(folder) / "result"
        stage.mkdir()
        yield stage
        if output.exists():
            raise ValueError(f"输出已存在 {output}")
        stage.rename(output)


@contextmanager
def exclusive(work):
    """Release on process exit, including a crash, without deleting a stale lock."""
    with (work / ".lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"无法独占工作目录，请检查是否已有任务运行 {work}") from exc
        yield


def chunks(items, size=CPU_BATCH):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield (batch,)


def raw_rows(merged, index, limit):
    counts = Counter()
    with ExitStack() as stack:
        source = stack.enter_context(merged.open("rb"))
        side = stack.enter_context(index.open("rb")) if index else None
        for line, raw in enumerate(islice(source, limit), 1):
            meta = dict(merged_line=line, source_sha256=sha(raw))
            if side:
                record = json.loads(side.readline())
                grade = record["grade"]
                counts[grade] += 1
                if (record["merged_line"] != line or grade not in ("B", "C")
                        or record["grade_line"] != counts[grade]):
                    raise ValueError(f"index.jsonl 第 {line} 行与合并顺序不符")
                meta.update(grade=grade, grade_line=counts[grade], line=record.get("line"),
                            original_line=record.get("original_line"))
            yield raw, meta
        if side and limit is None and side.readline():
            raise ValueError("index.jsonl 比 merged.jsonl 长")


def decode(raw):
    return json.loads(raw, parse_constant=abc.bad_constant)


def prepare_batch(batch):
    result = []
    for raw, meta in batch:
        try:
            row = decode(raw)
            job, _ = text.build(row)
            if meta.get("original_line") and "_bc_audio" in row:
                if row["_bc_audio"]["original_line"] != meta["original_line"]:
                    raise ValueError("混音来源行与索引不符")
            result.append(dict(meta=meta, job=job))
        except abc.audit.BAD_ROW as exc:
            result.append(dict(meta=meta, error=str(exc)[:512] or "invalid source"))
    return result


def prepare(merged, work, workers=32, limit=None):
    index = merged.with_name("index.jsonl")
    index = index if index.is_file() and merged.name == "merged.jsonl" else None
    files = [merged] + ([index] if index else [])
    before = list(map(fingerprint, files))
    print(f"[开始] {merged}，{workers} 进程，全量读取，不过滤旧分组", flush=True)
    with new_dir(work) as stage:
        (stage / "inputs").mkdir()
        parts, preview, totals = [], {}, Counter()
        tasks = chunks(raw_rows(merged, index, limit))
        items = (entry for batch in abc.audit.parallel(prepare_batch, tasks, workers) for entry in batch)
        for (group,) in chunks(items, PART_SIZE):
            name = f"{len(parts):06d}.jsonl"
            payload = b"".join(map(dump, group))
            (stage / "inputs" / name).write_bytes(payload)
            parts.append(dict(name=name, count=len(group), digest=sha(payload)))
            for entry in group:
                totals["rows"] += 1
                if "error" in entry:
                    totals["invalid"] += 1
                    continue
                totals["jobs"] += 1
                job = entry["job"]
                kind = "mixed" if len({b["language"] for b in job["blocks"]}) > 1 else "single"
                if kind not in preview:
                    preview[kind] = dict(merged_line=entry["meta"]["merged_line"], messages=prompt.messages(job))
            if len(parts) % 10 == 0:
                print(f"[准备] 已读 {totals['rows']:,} 行，待推理 {totals['jobs']:,} 行", flush=True)
        if not totals["rows"]:
            raise ValueError("输入为空")
        if before != list(map(fingerprint, files)):
            raise ValueError("准备期间输入发生变化")
        info = dict(version=1, partial=limit is not None, rows=totals["rows"], jobs=totals["jobs"],
                    invalid=totals["invalid"], has_index=bool(index), parts=parts)
        (stage / "manifest.json").write_bytes(dump(info))
        (stage / "prompt_preview.json").write_text(
            json.dumps(preview, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[准备完成] {info['rows']:,} 行，{len(parts):,} 片，待推理 {info['jobs']:,}，"
          f"原始数据异常 {info['invalid']:,}，见 {work}")
    return info


def manifest(work):
    info = load(work / "manifest.json")
    if (info["version"] != 1 or info["rows"] <= 0 or info["jobs"] + info["invalid"] != info["rows"]
            or sum(p["count"] for p in info["parts"]) != info["rows"]
            or any(p["name"] != f"{i:06d}.jsonl" for i, p in enumerate(info["parts"]))):
        raise ValueError("分片清单错误")
    return info


def read_part(work, part, *, copy_to=None):
    raw = (work / "inputs" / part["name"]).read_bytes()
    if sha(raw) != part["digest"]:
        raise ValueError(f"输入分片已损坏 {part['name']}")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != part["count"]:
        raise ValueError(f"输入分片数量错误 {part['name']}")
    if copy_to is not None:
        (copy_to / "inputs" / part["name"]).write_bytes(raw)
    return rows


def read_result(work, part, signature):
    path = work / "answers" / part["name"]
    with path.open("rb") as stream:
        header = json.loads(stream.readline())
        body = stream.read()
    if (header != dict(signature=signature, source=part["digest"], digest=sha(body))
            or body.count(b"\n") != part["count"]):
        raise ValueError(f"断点不匹配或损坏，请移走该结果分片后续跑 {path}")
    return [json.loads(line) for line in body.splitlines()]


def write_result(work, part, signature, results):
    if len(results) != part["count"]:
        raise ValueError(f"断点结果数量错误 {part['name']}")
    path = work / "answers" / part["name"]
    body = b"".join(map(dump, results))
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(dump(dict(signature=signature, source=part["digest"], digest=sha(body))) + body)
    tmp.replace(path)


def needs_model(result, retry):
    return "error" in result and not result.get("source_error") and (retry or result.get("pending", False))


def work_batches(work, info, signature, retry, queue_size):
    """Pool sparse recovery leftovers while keeping full shards independently resumable."""
    sparse, count = [], 0
    for part in info["parts"]:
        if not (work / "answers" / part["name"]).exists():
            yield [part]
            continue
        results = read_result(work, part, signature)
        size = sum(needs_model(r, retry) for r in results)
        if not size:
            continue
        if sparse and (count + size > queue_size or len(sparse) >= PACK_LIMIT):
            yield sparse
            sparse, count = [], 0
        sparse.append(part)
        count += size
    if sparse:
        yield sparse


def infer_batch(work, parts, signature, generator, retry, backlog=None):
    """Pack only open slots. Preserve order, file boundaries and all accepted results."""
    slots, jobs, reasons, writes = [], [], [], []
    stats = Counter()
    for part in parts:
        existing = (work / "answers" / part["name"]).is_file()
        results = read_result(work, part, signature) if existing else []
        entries = read_part(work, part)
        changed = False
        for i, entry in enumerate(entries):
            if not existing:
                # A compact handoff can mix fresh rows and unfinished retries.
                # Once there is a local checkpoint it always supersedes the seed.
                results.append(dict(error=entry["error"], attempts=0, source_error=True)
                               if "error" in entry else entry.get("retry_seed", dict(attempts=0)))
            if "job" not in entry:
                stats["source"] += 1
                continue
            if existing and not needs_model(results[i], retry):
                continue
            changed = True
            slots.append((results, i))
            jobs.append(entry["job"])
            reasons.append(results[i].get("error", ""))
        if changed or not existing:
            writes.append((part, results))
        stats["failed"] += sum("error" in r for r in results)
    if jobs:
        if backlog is not None:
            rounds = [results[i].get("retry_round", 0) for results, i in slots]
            answers = generator.generate(jobs, reasons=reasons, rounds=rounds)
        else:
            answers = generator.generate(jobs)
        if len(answers) != len(slots):
            raise RuntimeError("推理返回数量不匹配")
        for (results, i), answer in zip(slots, answers):
            previous = results[i]
            stats["requests"] += answer["attempts"]
            stats["regrouped"] += bool(answer.get("regrouped"))
            stats["passed"] += "cuts" in answer
            stats["exhausted"] += "error" in answer and not answer.get("pending", False)
            stats["failed"] += ("error" in answer) - ("error" in previous)
            results[i] = dict(answer, attempts=previous["attempts"] + answer["attempts"])
    for part, results in writes:
        write_result(work, part, signature, results)
        waiting = sum(r.get("pending", False) for r in results)
        if waiting and backlog is not None:
            backlog.append((part, waiting))
            stats["waiting"] += waiting
    stats["sent"] = len(jobs)
    return stats


def infer_part(work, part, signature, generator, retry):
    stats = infer_batch(work, [part], signature, generator, retry)
    return stats["sent"], stats["failed"]


def groups(gpus, tp):
    cards = [device.strip() for device in gpus.split(",")]
    if (tp < 1 or len(cards) % tp or len(set(cards)) != len(cards)
            or any(not c.isascii() or not c.isdecimal() or str(int(c)) != c for c in cards)):
        raise ValueError("--gpus 要用互不重复的卡号，卡数必须是 --tp 的整数倍")
    return [",".join(cards[i:i+tp]) for i in range(0, len(cards), tp)]


def retry_batch(backlog, queue_size):
    """Take a bounded wave, even if one shard alone exceeds the target."""
    parts, total = [], 0
    while backlog and len(parts) < PACK_LIMIT:
        if parts and total + backlog[0][1] > queue_size:
            break
        part, size = backlog.popleft()
        parts.append(part)
        total += size
    return parts


def worker(args, devices, parts, counter, signature, progress, started):
    if hasattr(os, "setsid"):
        os.setsid()
    os.environ["CUDA_VISIBLE_DEVICES"] = devices
    from bc_realign.resegment_vllm import Generator

    model = Generator(str(args.model), args.tp, args.batch_size, args.max_model_len,
                      args.gpu_memory, args.retries, args.queue_size)
    print(f"[GPU {devices}] 工作进程已启动，首次有效请求加载模型", flush=True)
    backlog, drained = deque(), False
    while True:
        # Keep only part names in memory. A crash after a pass leaves all
        # successful rows committed and the next round in its signed shard.
        repeat = bool(backlog) and (drained or len(backlog) >= PACK_LIMIT
                                    or sum(n for _, n in backlog) >= args.queue_size)
        if repeat:
            batch = retry_batch(backlog, args.queue_size)
            task = "批量重试"
        elif drained:
            return
        else:
            with counter.get_lock():
                i = counter.value
                counter.value += 1
            if i >= len(parts):
                drained = True
                continue
            batch = parts[i]
            task = f"第 {i+1}/{len(parts)} 个任务"
        begin = monotonic()
        stats = infer_batch(args.work, batch, signature, model, args.retry_failed and not repeat, backlog)
        duration = max(monotonic() - begin, 1e-6)
        with progress.get_lock():
            progress[0] += stats["passed"]
            progress[1] += stats["exhausted"]
            progress[2] += stats["requests"]
            passed, failed, requests = progress[:]
        elapsed = max(monotonic() - started, 1e-6)
        label = batch[0]["name"] if len(batch) == 1 else f"{len(batch)} 片合跑（首片 {batch[0]['name']}）"
        print(f"[GPU {devices}] {task} {label}，本次送模 {stats['sent']} 行，"
              f"通过 {stats['passed']} 行（归组通过 {stats['regrouped']} 行），"
              f"待重试 {stats['waiting']} 行，最终复核 {stats['exhausted']} 行，本批 {duration:.1f}s，"
              f"本次启动全卡累计通过 {passed:,}，复核 {failed:,}，请求 {requests:,}，"
              f"通过 {passed/elapsed:.2f} 行/s", flush=True)


def code_id():
    names = ("resegment_vllm.py", "resegment_prompt.py", "resegment_examples.py",
             "resegment_text.py", "text_screen.py", "resegment_response.py")
    return {name: sha((HERE / name).read_bytes().replace(b"\r\n", b"\n")) for name in names}


def stop_worker(child):
    # vLLM TP can spawn grandchildren. Only signal this job's private process group.
    if hasattr(os, "killpg"):
        try:
            os.killpg(child.pid, signal.SIGTERM)
            return
        except ProcessLookupError:
            pass  # The child may not yet have called setsid().
    if child.is_alive():
        child.terminate()


def infer(args):
    info = manifest(args.work)
    saved = args.work / "inference.json"
    prior = load(saved) if saved.exists() else {}
    if prior and prior["code"] != code_id():
        raise ValueError("断点使用旧版推理代码，请先用 recover 将旧工作目录恢复到新目录")
    if args.model is None:
        args.model = Path(prior["model"][0]).parent if prior else Path("/data/yb/models/Qwen3.8-27B")
    args.tp = args.tp or prior.get("tp", 2)
    args.max_model_len = args.max_model_len or prior.get("max_model_len", 8192)
    if args.retries is None:
        args.retries = prior.get("retries", 2)
    if not 0 < args.gpu_memory <= 1 or args.retries < 0 or args.max_model_len <= 32:
        raise ValueError("请检查显存比例、重试次数和上下文长度")
    devices = groups(args.gpus, args.tp)
    args.queue_size = max(args.batch_size, args.queue_size)
    model = args.model.resolve()
    # Bind checkpoints to source shards, prompt, validator, local weights and decoding policy.
    config = dict(manifest=sha(dump(info)), code=code_id(), model=fingerprint(model / "config.json"),
                  weights=[fingerprint(p) for p in sorted(model.glob("*.safetensors"))],
                  tp=args.tp, max_model_len=args.max_model_len, retries=args.retries)
    with exclusive(args.work):
        pin(args.work / "inference.json", config)
        signature = sha(dump(config))
        (args.work / "answers").mkdir(exist_ok=True)
        parts = list(work_batches(args.work, info, signature, args.retry_failed, args.queue_size))
        print(f"[推理] 共 {len(info['parts'])} 片，待处理 {sum(map(len, parts))} 片，合为 {len(parts)} 个任务，"
              f"GPU 分组 {devices}，每组 TP={args.tp}，并发上限 {min(512, args.batch_size)}，"
              f"送入队列 {args.queue_size}，最多额外重试 {args.retries} 次，模型 {model}", flush=True)
        if not parts:
            print("[推理完成] 已有完整断点")
            return
        ctx = mp.get_context("spawn")
        counter = ctx.Value("i", 0)
        progress = ctx.Array("q", 3)
        started = monotonic()
        active = {}
        try:
            for group in devices[:len(parts)]:
                child = ctx.Process(target=worker, args=(args, group, parts, counter, signature, progress, started))
                child.start()
                active[child.sentinel] = child
            while active:
                for key in wait(list(active)):
                    child = active.pop(key)
                    child.join()
                    if child.exitcode:
                        stop_worker(child)
                        raise RuntimeError(f"推理进程 {child.pid} 异常退出 {child.exitcode}，可用原命令续跑")
        finally:
            for child in active.values():
                stop_worker(child)
            for child in active.values():
                child.join(timeout=15)
                if child.is_alive():
                    child.kill()
                    child.join()
        if next(work_batches(args.work, info, signature, False, args.queue_size), None) is not None:
            raise RuntimeError("仍有推理分片未完成，请续跑")
        following = "请打包结果回传" if "share" in info else "请运行 finish 检查并恢复原序"
        print(f"[推理完成] 本次通过 {progress[0]:,} 行，最终复核 {progress[1]:,} 行，"
              f"实际请求 {progress[2]:,} 次。{following}")


def finish_items(merged, work, info):
    config = load(work / "inference.json")
    if config["manifest"] != sha(dump(info)) or config["code"] != code_id():
        raise ValueError("推理使用的分片或代码与当前版本不同")
    signature = sha(dump(config))
    line = 0
    with merged.open("rb") as source:
        for part in info["parts"]:
            entries = read_part(work, part)
            if not (work / "answers" / part["name"]).is_file():
                raise ValueError(f"{part['name']} 尚未推理，请先续跑 infer")
            results = read_result(work, part, signature)
            for entry, result in zip(entries, results):
                if result.get("pending"):
                    raise ValueError(f"{part['name']} 仍有待推理行，请先续跑 infer")
                line += 1
                raw = source.readline()
                meta = entry["meta"]
                if not raw or meta["merged_line"] != line or sha(raw) != meta["source_sha256"]:
                    raise ValueError(f"merged.jsonl 第 {line} 行与准备时不一致")
                yield raw, entry, result
        if line != info["rows"] or (not info["partial"] and source.readline()):
            raise ValueError("合并文件与分片行数不同")


def phrase_length(segment):
    """Display units for corpus review. No term masking or inferred duration."""
    value = segment["text"]
    code = text_screen.language(segment["language"], value)
    if code in ("zh", "ja", "th"):
        return code, text_screen.measure(value, code)
    return code, sum(any(c.isalnum() for c in part) for part in value.split())


def length_report(lengths):
    units = {"zh": "汉字", "ja": "汉字及假名", "th": "泰文基础字符"}
    report = {}
    for (lang, size), number in sorted(lengths.items()):
        stats = report.setdefault(lang, dict(unit=units.get(lang, "含字母或数字的空格分隔单位"),
                                             segments=0, histogram={}))
        stats["segments"] += number
        stats["histogram"][str(size)] = number
    for stats in report.values():
        total = 0
        for size, number in stats["histogram"].items():
            total += number
            for percentile in (50, 90):
                if total * 100 >= stats["segments"] * percentile:
                    stats.setdefault(f"p{percentile}", int(size))
    return report


def finish_batch(items):
    counts, languages, lengths, records = Counter(), Counter(), Counter(), []
    for raw, entry, result in items:
        meta = entry["meta"]
        counts["rows"] += 1
        counts["attempts"] += result["attempts"]
        if "error" in result:
            stage = "source" if "error" in entry else "model"
            counts[stage + "_errors"] += 1
            records.append((False, dump(dict(meta, ok=False, stage=stage, **result))))
            continue
        job, mapping = text.build(decode(raw))
        if job != entry["job"]:
            raise ValueError(f"原文提取规则变更，第 {meta['merged_line']} 行无法关联")
        record = text.project(job, mapping, result["cuts"])
        counts["ok"] += 1
        if result.get("recovered"):
            counts["recovered"] += 1
        if result.get("regrouped"):
            counts["regrouped"] += 1
        counts["prompt_" + result.get("prompt_level", "full")] += 1
        counts["segments"] += len(record["segments"])
        counts["blocks"] += len(record["blocks"])
        for block in record["blocks"]:
            languages[block["language"]] += 1
            counts["language_switches"] += "language" in block["change"]
            counts["speaker_switches"] += "speaker" in block["change"]
        # Soft quality signals are review hints, not permission to rewrite text.
        for s in record["segments"]:
            lengths[phrase_length(s)] += 1
            flags = text_screen.features(s, job["terms"])["reasons"]
            if flags:
                s["flags"] = sorted(flags)
                counts.update(flags)
        records.append((True, dump(dict(meta, ok=True, attempts=result["attempts"], **record))))
    return records, counts, languages, lengths


def finish(merged, work, output, workers=32):
    info = manifest(work)
    counts, languages, lengths = Counter(), Counter(), Counter()
    print(f"[恢复] 逐行核对 {info['rows']:,} 条，{workers} 进程", flush=True)
    with exclusive(work), new_dir(output) as stage:
        tasks = chunks(finish_items(merged, work, info))
        with (stage / "segmented.jsonl").open("wb") as all_rows, \
                (stage / "failed.jsonl").open("wb") as failed:
            for batch, stats, by_language, sizes in abc.audit.parallel(finish_batch, tasks, workers):
                counts.update(stats)
                languages.update(by_language)
                lengths.update(sizes)
                for ok, raw in batch:
                    all_rows.write(raw)
                    if not ok:
                        failed.write(raw)
                if counts["rows"] % 10000 < len(batch):
                    print(f"[恢复] {counts['rows']:,}/{info['rows']:,}，成功 {counts['ok']:,}", flush=True)
        errors = counts["source_errors"] + counts["model_errors"]
        if counts["rows"] != info["rows"] or counts["ok"] + errors != info["rows"]:
            raise ValueError("输出未覆盖所有 B/C 原行")
        report = dict(rows=info["rows"], partial=info["partial"], ok=counts["ok"], failed=errors,
                      counts=counts, blocks_by_language=languages, has_index=info["has_index"],
                      phrase_lengths=length_report(lengths))
        (stage / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    print(f"[完成] 成功 {counts['ok']:,} 行，复核 {errors:,} 行，输出 {output}")
    return report


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("需要正整数")
    return int(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    prep = sub.add_parser("prepare", help="提取全量原文，生成便携推理分片")
    restore = sub.add_parser("recover", help="CPU 检查旧断点，在独立新目录恢复成功行和可归组的原始回复")
    restore.add_argument("old_work", type=Path)
    restore.add_argument("work", type=Path, help="新的工作目录，保留旧断点")
    restore.add_argument("--workers", type=positive, default=32)
    restore.add_argument("--retries", type=int, default=1, help="后续每行首次推理失败后最多再试几次，默认 1")
    gpu = sub.add_parser("infer", help="多组 vLLM 离线推理，支持断点续跑")
    post = sub.add_parser("finish", help="从原清单切回文字和标签，生成新目录")
    for cmd in (prep, post):
        cmd.add_argument("merged", type=Path, help="原始 merged.jsonl")
        cmd.add_argument("work", type=Path, help="推理工作目录")
        cmd.add_argument("--workers", type=positive, default=32)
    prep.add_argument("--limit", type=positive, help="只准备前 N 行试跑，使用单独工作目录")
    post.add_argument("output", type=Path, help="新的输出目录")
    gpu.add_argument("work", type=Path)
    gpu.add_argument("--model", type=Path, help="默认从断点读取，新任务默认 /data/yb/models/Qwen3.8-27B")
    gpu.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    gpu.add_argument("--tp", type=positive, help="默认从断点读取，新任务默认 2")
    gpu.add_argument("--batch-size", type=positive, default=256, help="每组同时运行的序列上限，最多 512")
    gpu.add_argument("--queue-size", type=positive, default=1024, help="每组每次排队的行数，默认 1024")
    gpu.add_argument("--max-model-len", type=positive, help="默认从断点读取，新任务默认 8192")
    gpu.add_argument("--gpu-memory", type=float, default=0.90)
    gpu.add_argument("--retries", type=int, help="默认从断点读取，新任务默认额外重试 2 次")
    gpu.add_argument("--retry-failed", action="store_true", help="只重跑断点中推理失败的行和未完成片")
    args = parser.parse_args(argv)
    try:
        if args.stage == "infer":
            infer(args)
        elif args.stage == "recover":
            from bc_realign.resegment_recover import recover
            recover(args.old_work, args.work, args.workers, args.retries)
        elif args.stage == "prepare":
            prepare(args.merged, args.work, args.workers, args.limit)
        else:
            finish(args.merged, args.work, args.output, args.workers)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
