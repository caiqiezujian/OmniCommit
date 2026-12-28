#!/usr/bin/env python3
"""B/C 重标。已切分时用 align --segmented → finish → publish，见 resegment.md。"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

FOURTH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOURTH))
sys.path.insert(0, str(FOURTH / "Data-Scripts"))
from merge_codeswitch_background import ordered
from bc_realign import phrase_timing
from bc_realign.batching import BatchLimits, DEFAULT_BUDGET

VERSION = 1
ALIGN_POLICY = "switch_local_v1"
ISSUES = ("text_mismatch", "language_mismatch", "switch_error", "alignment_failed", "abnormal_duration",
          "switch_edge", "switch_gap", "switch_probe_failed",
          "long_segments", "invalid_source", "audio_error", "unsupported_language", "asr_failed", "oom",
          "semantic_failed", "invalid_output")


def dump(obj):
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def pin(path, obj):
    """Only resume with identical input versions and model settings."""
    if path.exists():
        if load(path) != obj:
            raise ValueError(f"{path} 记录的输入、参数或模型发生变化，请换新工作目录")
    else:
        with path.open("xb") as stream:
            stream.write(dump(obj))


def fingerprint(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def model_id(path):
    return fingerprint(path / "config.json") if path else None


def index(prepared, shards, limit):
    files, parts = [], []
    for grade in "BC":
        path = prepared / f"{grade}.jsonl"
        files.append(fingerprint(path))
        size = path.stat().st_size
        with path.open("rb") as f:
            if limit:
                for _ in range(limit):
                    if not f.readline():
                        break
                size = f.tell()
            lo = 0
            for i in range(1, shards + 1):
                if i == shards:
                    hi = size
                else:
                    f.seek(size*i//shards)
                    f.readline()
                    hi = min(size, f.tell())
                if hi > lo:
                    parts.append(dict(name=f"{grade}-{i:04d}", grade=grade, start=lo, end=hi))
                lo = hi
    if not parts:
        raise ValueError("B、C 均为空")
    return files, parts


def check_inputs(plan):
    for path, size, modified in plan["sources"]:
        if fingerprint(Path(path)) != [path, size, modified]:
            raise ValueError(f"清单已改变，请换新工作目录 {path}")


def configure(args):
    work = args.work.resolve()
    if args.command == "align":
        prep = args.prepared.resolve()
        summary = load(prep / "summary.json")
        if args.ctc_model and not args.ctc_model.is_dir():
            raise ValueError(f"CTC 目录不存在 {args.ctc_model}")
        fa = None
        if args.ctc_model:
            from bc_realign import mms_fa

            fa = mms_fa.vocabulary(args.ctc_model)
        if fa:
            mms_fa.check_dependency()
            print("[CTC] 使用 MMS-300M 强制对齐共享词表，按语种用 uroman 转写，保留原文", flush=True)
        elif args.ctc_model:
            from bc_realign.ctc import MMS_LANGUAGES
            ctc = args.ctc_model
            missing = [lang for lang, code in MMS_LANGUAGES.items()
                       if not (ctc / lang / "config.json").is_file()
                       and not ((ctc / "config.json").is_file()
                                and (ctc / f"adapter.{code}.safetensors").is_file())]
            if len(missing) == len(MMS_LANGUAGES):
                raise ValueError(f"CTC 目录下没有可用的分语种模型、MMS 适配器或 MMS-FA 权重 {ctc}")
            if missing:
                print("[提示] 缺少以下语种的 CTC 权重，相关录音将单列复核", *missing)
        if phrase_timing.is_native(getattr(args, "alignment_policy", None)):
            if args.asr_model or args.similarity is not None or not getattr(args, "wave_phrases", None):
                raise ValueError("原生短语对齐仅用于已核验的 27B 批次，不接受 ASR 配置")
        elif not 0 < args.similarity <= 1:
            raise ValueError("--similarity 必须在 (0,1] 内")
        asr_id, align_id = model_id(args.asr_model), model_id(args.align_model)
        root = args.audio_root or Path(summary.get("original", str(prep / "unused"))).parent
        source, partial = prep, bool(args.limit)
        if getattr(args, "wave_phrases", None):
            # Sparse per-wave input preserves the original grade_line. Only
            # parallel.py can join both waves against the full clean manifest.
            source, partial = args.wave_phrases.resolve(), True
            refs = [fingerprint(source / "index.json"), *load(source / "index.json")["inputs"]]
        elif args.segmented:
            from bc_realign import precut
            if (work / "plan.json").exists() and "phrases" not in load(work / "plan.json"):
                raise ValueError("旧对齐目录未使用 27B 切分，请用新工作目录")
            source, trial, refs = precut.prepare(prep, summary, args.segmented, work, args.workers)
            partial = partial or trial
        else:
            refs = [fingerprint(prep / name) for name in ("summary.json", "audio_map.jsonl")]
        files, parts = index(source, args.shards, args.limit)
        plan = dict(version=VERSION, prepared=str(prep), sources=files + refs, parts=parts,
                    alignment_policy=getattr(args, "alignment_policy", ALIGN_POLICY),
                    multilingual_global=args.multilingual_global,
                    partial=partial, counts=summary["counts"], audio_root=str(root.resolve()),
                    audio_map_sha256=summary["audio_map_sha256"], similarity=args.similarity,
                    asr=asr_id, align=align_id,
                    ctc=fingerprint(args.ctc_model) if args.ctc_model else None)
        if fa:
            from importlib.metadata import version
            plan["mms_fa"] = dict(uroman=version("uroman"), files=[
                fingerprint(args.ctc_model / name) for name in
                ("config.json", "preprocessor_config.json", "vocab.json", "model.safetensors")])
        if getattr(args, "wave_phrases", None):
            plan["phrases"] = str(source)
            plan["sparse_wave"] = True
            if plan["alignment_policy"] == phrase_timing.SWITCH:
                from bc_realign import switch_source
                plan["source_index"] = switch_source.prepare_index(prep, args.root, args.workers, summary)
                if getattr(args, "supplemental_overlap", None):
                    plan["overlap_overlay"] = switch_source.overlay(prep, args.root, args.supplemental_overlap, summary)
        elif args.segmented:
            plan["phrases"] = str(source)
            plan["segmented"] = str(args.segmented.resolve())
        work.mkdir(parents=True, exist_ok=True)
        pin(work / "plan.json", plan)
        if not args.ctc_model:
            print("[提示] 未配置 CTC，阿语、泰语等录音将保留并列入复核，不会使用虚构时间戳")
    else:
        plan = load(work / "plan.json")
        if plan.get("sparse_wave"):
            raise ValueError("分批重标必须使用 parallel.py finish 核验完整覆盖")
        if plan["version"] != VERSION or plan.get("alignment_policy") != ALIGN_POLICY:
            raise ValueError("旧声学断点缺少换语种边界检查，请保留切分结果并用新工作目录运行 align")
        check_inputs(plan)
        for part in plan["parts"]:
            if not (work / "align" / (part["name"] + ".jsonl")).is_file():
                raise ValueError(f"请先完成 align 分片 {part['name']}")
        if args.command == "segment":
            if plan.get("phrases"):
                raise ValueError("已使用 27B 切分，align 后直接运行 finish，不可二次切分")
            pin(work / "segment.json", dict(version=VERSION, model=model_id(args.model),
                                            rules_only=args.rules_only))
    return plan


def batches(f, end, size):
    while f.tell() < end:
        batch = []
        while len(batch) < size and f.tell() < end:
            raw = f.readline()
            if not raw or f.tell() > end:
                raise ValueError(f"分片边界与文件不一致 {f.name}")
            batch.append(raw)
        yield batch


def resume(src, pending, end):
    count = 0
    pending.seek(0)
    while True:
        start = pending.tell()
        raw = pending.readline()
        if not raw:
            return count
        if not raw.endswith(b"\n"):
            pending.truncate(start)
            pending.seek(start)
            return count
        original = src.readline()
        if not original or src.tell() > end or load_hash(raw) != sha(original):
            raise ValueError(f"断点与输入不一致 {pending.name} 第 {count+1} 行")
        count += 1


def load_hash(raw):
    return json.loads(raw)["source_sha256"]


def divide(rows, model):
    jobs, outputs = [], [dict(cuts=[]) for _ in rows]
    for index, row in enumerate(rows):
        if row["issues"]:
            continue
        langs = [r["lang"] for r in row["runs"] for _ in range(r["unit_count"])]
        if len(langs) != len(row["words"]):
            raise ValueError("单元与语种数量不一致")
        for lang, words in zip(langs, row["words"]):
            jobs.append((index, dict(lang=lang, words=words, text="".join(t["text"] for t in words))))
    decisions = model.split_many([job for _, job in jobs])
    if len(decisions) != len(jobs):
        raise RuntimeError("切分模型返回条数异常")
    for (index, _), value in zip(jobs, decisions):
        target = outputs[index]
        if isinstance(value, ValueError):
            target["error"] = str(value)
        else:
            target["cuts"].append(value)
    return outputs


def _line_count(stream, size, *, partial=False):
    """Count an exact source range, or only flushed newline-terminated checkpoint rows."""
    count, last = 0, b""
    while size:
        block = stream.read(min(size, 4 * 1024 * 1024))
        if not block:
            raise ValueError(f"进度统计时文件意外结束 {stream.name}")
        count += block.count(b"\n")
        last = block[-1:]
        size -= len(block)
    return count + int(not partial and last not in (b"", b"\n"))


def _input_rows(plan, parts):
    """Each alignment and division result has exactly one corresponding source line."""
    root = Path(plan.get("phrases", plan["prepared"]))
    total = 0
    with ExitStack() as stack:
        streams = {}
        for part in parts:
            grade = part["grade"]
            if grade not in streams:
                streams[grade] = stack.enter_context((root / f"{grade}.jsonl").open("rb"))
            src = streams[grade]
            src.seek(part["start"])
            total += _line_count(src, part["end"] - part["start"])
    return total


def _workload(plan, folder):
    """Fast path for a fresh full run. On resume count the smaller side by source bytes."""
    complete, waiting = [], []
    for part in plan["parts"]:
        path = folder / (part["name"] + ".jsonl")
        (complete if path.is_file() else waiting).append(part)
    if not waiting:
        return [], 0, 0
    if plan["partial"]:
        # prepare --limit and align --limit can reduce different parts of B/C.
        reused = _input_rows(plan, complete)
        total = reused + _input_rows(plan, waiting)
    else:
        total = sum(plan["counts"].get(g, 0) for g in "BC")
        if sum(p["end"] - p["start"] for p in complete) <= sum(p["end"] - p["start"] for p in waiting):
            reused = _input_rows(plan, complete)
        else:
            reused = total - _input_rows(plan, waiting)
    partials = set()
    for part in waiting:
        path = folder / (part["name"] + ".partial")
        if path.is_file():
            partials.add(part["name"])
            with path.open("rb") as fp:
                reused += _line_count(fp, path.stat().st_size, partial=True)
    if not 0 <= reused <= total:
        raise ValueError("分片断点行数与原始 B/C 清单不一致")
    # Resume work first. A deterministic largest-first queue limits tail idle time.
    waiting.sort(key=lambda p: (p["name"] not in partials, p["start"] - p["end"]))
    return waiting, total, reused


class _Progress:
    """All-device source-row throughput. Neither restored nor retried items inflate it."""

    def __init__(self, ctx, total, reused, *, native=False, switch=False):
        self.total, self.reused = total, reused
        self.started = monotonic()
        self.native = native
        self.switch = switch
        self.stats = ctx.Array("q", 7 if switch else 4)

    def record(self, results):
        issues = sum(bool(r.get("issues") or r.get("error")) for r in results)
        # Each input at most once, regardless of local ASR, alignment or retries.
        source_ms = sum(r.get("duration_ms", 0) for r in results)
        with self.stats.get_lock():
            self.stats[0] += len(results)
            self.stats[1] += issues
            self.stats[2] += source_ms
            if self.native:
                self.stats[3] += sum(bool(r.get("source_issue")) for r in results)
            if self.switch:
                states = Counter(r["switch_check"]["outcome"] for r in results)
                self.stats[4] += states["new"]
                self.stats[5] += states["partial"]
                self.stats[6] += states["original"] + states["recovered_cuts"]

    def label(self):
        fresh, flagged, source_ms, excluded, *extra = self.stats[:]
        done = self.reused + fresh
        elapsed = max(monotonic() - self.started, 1e-6)
        rate = fresh / elapsed
        eta = f"{max(0, self.total-done) / rate / 3600:.2f} 小时" if fresh else "待首批完成"
        if done == self.total:
            eta = "0 小时"
        audio = f"，全卡源音频 {source_ms/1000/elapsed:.2f} 秒/秒" if source_ms else ""
        counts = (f"时间通过 {fresh-flagged:,}，对齐异常 {flagged-excluded:,}，切分或源异常 {excluded:,}"
                  if self.native else f"其中异常 {flagged:,}")
        if self.switch:
            counts = (f"全新时间 {extra[0]:,}，局部回退 {extra[1]:,}，全部用旧时间 {extra[2]:,}，"
                      f"待复核 {flagged:,}")
        return (f"全卡进度 {done:,}/{self.total:,} 行，复用 {self.reused:,}，"
                f"本次新增 {fresh:,}，{counts}，{rate:.2f} 行/s，预计剩余 {eta}{audio}")


def _claim(parts, counter):
    while True:
        with counter.get_lock():
            index = counter.value
            if index >= len(parts):
                return
            counter.value += 1
        yield parts[index]


def _prefetched(source, prepare, prefetch):
    """Keep at most one future input batch ahead of inference, preserving file order."""
    if prefetch is None:
        for batch in source:
            yield batch, prepare(batch)
        return
    pending = None
    for batch in source:
        if pending is not None:
            previous, future = pending
            pending = batch, prefetch.submit(prepare, batch)
            yield previous, future.result()
            del previous, future
        else:
            pending = batch, prefetch.submit(prepare, batch)
    if pending is not None:
        yield pending[0], pending[1].result()


def worker(args, plan, parts, devices, counter, progress):
    cpu = devices == "cpu"
    if not cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = devices
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      VLLM_WORKER_MULTIPROC_METHOD="spawn", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    acoustic_step = args.command == "align"
    if acoustic_step:
        from bc_realign import acoustic
        model = acoustic.Models(args, "cpu" if cpu else "cuda:0")
    else:
        from bc_realign.semantic import Segmenter
        model = Segmenter(args.model, args.tp, args.batch_size)
    with ExitStack() as stack:
        readers = prefetch = None
        if acoustic_step and args.prefetch_workers:
            # The coordinator waits for reader.map(), so it must not occupy a reader.
            readers = stack.enter_context(ThreadPoolExecutor(max_workers=args.prefetch_workers))
            prefetch = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        _run_parts(args, plan, _claim(parts, counter), devices, model, progress, readers, prefetch)


def _run_parts(args, plan, parts, devices, model, progress, readers, prefetch):
    stage, work = args.command, args.work
    acoustic_step, precut = stage == "align", bool(plan.get("phrases"))
    native = acoustic_step and phrase_timing.is_native(plan.get("alignment_policy"))
    switch = acoustic_step and plan.get("alignment_policy") == phrase_timing.SWITCH
    size = _buffer_size(args, native) if acoustic_step else args.batch_size
    metrics = getattr(model, "metrics", None) if acoustic_step else None
    if acoustic_step:
        from bc_realign import acoustic
    if switch:
        from bc_realign import switch_align, switch_source
        originals = switch_source.Originals(plan)

    def prepare(batch):
        rows = [json.loads(raw) for raw in batch]
        ready = None
        if switch:
            ready = switch_align.prepare_rows(rows, plan["audio_root"], originals, readers)
        elif native:
            ready = acoustic.prepare_rows(rows, plan["audio_root"], precut=True, executor=readers, native=True)
        elif acoustic_step:
            ready = acoustic.prepare_rows(rows, plan["audio_root"], precut=precut, executor=readers)
        return rows, ready

    def log_progress(message):
        print(f"[{stage} {devices}] {message}，{progress.label()}", flush=True)
        if metrics is not None:
            print(f"[性能 GPU {devices}] {metrics.label()}", flush=True)

    for part in parts:
        name = part["name"] + ".jsonl"
        output = work / stage / name
        partial = output.with_suffix(".partial")
        if acoustic_step:
            source = Path(plan.get("phrases", plan["prepared"])) / (part["grade"] + ".jsonl")
            start, end = part["start"], part["end"]
        else:
            source = work / "align" / name
            start, end = 0, source.stat().st_size
        with source.open("rb") as stream, partial.open("a+b") as writer:
            stream.seek(start)
            done = resume(stream, writer, end)
            print(f"[{stage} {devices}] {name} 复用 {done:,} 行", flush=True)
            tick, reported = monotonic(), done
            for batch, (rows, prepared) in _prefetched(batches(stream, end, size), prepare, prefetch):
                if switch:
                    results = switch_align.align_rows(rows, model, prepared)
                elif native:
                    from bc_realign import native_align
                    results = native_align.align_rows(rows, model, prepared)
                elif acoustic_step:
                    results = acoustic.align_rows(rows, model, plan["audio_root"], args.similarity,
                                                  precut=precut, prepared=prepared,
                                                  global_mode=args.multilingual_global)
                else:
                    results = divide(rows, model)
                del prepared
                if len(results) != len(batch):
                    raise RuntimeError("处理结果行数异常")
                for raw, result in zip(batch, results):
                    writer.write(dump(dict(result, source_sha256=sha(raw))))
                writer.flush()
                progress.record(results)
                done += len(batch)
                if monotonic() - tick > 30:
                    log_progress(f"{name} 已写 {done:,} 行")
                    tick, reported = monotonic(), done
        partial.rename(output)
        if reported < done:
            log_progress(f"完成 {name} {done:,} 行")
        else:
            print(f"[{stage} {devices}] 完成 {name} {done:,} 行，{progress.label()}", flush=True)


def _buffer_size(args, native):
    limits = BatchLimits.from_args(args)
    return limits.align * args.batch_buffer if native else limits.buffer(args.batch_buffer)


def launch(args, plan):
    tp = getattr(args, "tp", 1)
    ids = args.gpus.split(",")
    if ids != ["cpu"] and (any(not s.isdigit() for s in ids) or len(set(map(int, ids))) != len(ids)):
        raise ValueError("--gpus 示例为 0,1,2,3")
    if len(ids) % tp or (ids == ["cpu"] and getattr(args, "model", None)):
        raise ValueError("GPU 数量须整除成 TP 组，27B 需 GPU")
    groups = [",".join(ids[i:i+tp]) for i in range(0, len(ids), tp)]
    folder = args.work / args.command
    folder.mkdir(exist_ok=True)
    pending, total, reused = _workload(plan, folder)
    if not pending:
        print("[断点] 所有分片已完成")
        return
    native = args.command == "align" and phrase_timing.is_native(plan.get("alignment_policy"))
    if args.command == "align":
        limits = BatchLimits.from_args(args)
        label = "不加载 ASR" if native else f"每卡 ASR ≤{limits.asr}"
        mode = "原生短语时间" if native else f"多语整段 {args.multilingual_global}"
        if plan.get("alignment_policy") == phrase_timing.SWITCH:
            mode = "按语种顺序独立对齐，失败按原标注回退"
        print(f"[声学配置] {label}，Aligner ≤{limits.align}，"
              f"每批补齐音频预算 {limits.seconds}s，读取 {_buffer_size(args, native)} 条/组，"
              f"预读 {args.prefetch_workers} 线程，{mode}，CUDA OOM 自动减半", flush=True)
    print(f"[{args.command}] 动态领取剩余 {len(pending)}/{len(plan['parts'])} 片，设备 {groups}，"
          f"共 {total:,} 行，断点 {reused:,} 行", flush=True)
    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    progress = _Progress(ctx, total, reused, native=native,
                         switch=plan.get("alignment_policy") == phrase_timing.SWITCH)
    if groups == ["cpu"]:
        worker(args, plan, pending, "cpu", counter, progress)
    else:
        _spawn_workers(ctx, args, plan, pending, groups, counter, progress)
    check_inputs(plan)
    if (progress.stats[0] + reused != total
            or not all((folder / (part["name"] + ".jsonl")).is_file() for part in plan["parts"])):
        raise ValueError("完成分片或处理总行数不符，请检查断点")
    print(f"[{args.command} 完成] {progress.label()}", flush=True)


def _spawn_workers(ctx, args, plan, pending, groups, counter, progress):
    procs = []
    try:
        for group in groups[:len(pending)]:
            proc = ctx.Process(target=worker, args=(args, plan, pending, group, counter, progress))
            proc.start()
            procs.append(proc)
        from multiprocessing.connection import wait
        active = {p.sentinel: p for p in procs}
        while active:
            for sentinel in wait(active):
                p = active.pop(sentinel)
                p.join()
                if p.exitcode:
                    raise RuntimeError(f"{args.command} 工作进程 {p.pid} 异常退出，已保留断点")
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join()


def combine(row, evidence, decision):
    from bc_realign.records import extract, rebuild, untimed_source
    from classify_timestamps_abc import classify
    if evidence.get("whole_recording_search"):
        row = untimed_source(row, evidence["duration_ms"])
    units = extract(row)
    if len(decision["cuts"]) != len(units) or len(evidence["words"]) != len(units):
        raise ValueError("重标单元数量不一致")
    groups, previous = [], 0
    for words, cuts in zip(evidence["words"], decision["cuts"]):
        if not cuts or cuts[-1] != len(words):
            raise ValueError("未覆盖所有字词")
        first, group = 0, []
        for end in cuts:
            if type(end) is not int or not first < end <= len(words):
                raise ValueError("切分下标无效")
            left, right = words[first]["start_ms"], words[end-1]["end_ms"]
            if not previous <= left < right <= evidence["duration_ms"] or right-left > 3000:
                raise ValueError(f"无效时间 {left}..{right}")
            group.append(dict(text="".join(w["text"] for w in words[first:end]),
                              start_ms=left, end_ms=right))
            first, previous = end, right
        groups.append(group)
    updated = rebuild(row, units, groups)
    quality = classify(updated)
    return updated, quality, sum(len(g) > 1 for g in groups)


def validate_switch_checks(ev):
    """Every passing switch needs two local recognitions and a complete gap check."""
    runs = ev.get("runs", [])
    pairs = [(i, i+1) for i, (a, b) in enumerate(zip(runs, runs[1:]), 1) if a["lang"] != b["lang"]]
    if not pairs and len(ev.get("languages", ())) < 2:
        return
    checks = ev.get("switches", [])
    if (not pairs or ev.get("global_role") not in ("reference", "skip")
            or [(c["left_run"], c["right_run"]) for c in checks] != pairs):
        raise ValueError("缺少换语种边界核验或检查顺序异常")
    for run in runs:
        if run.get("reason") or not run.get("local_asr", {}).get("text"):
            raise ValueError("多语录音缺少局部识别证据")
    for c in checks:
        a = runs[c["left_run"]-1]["aligned_ms"][1]
        b = runs[c["right_run"]-1]["aligned_ms"][0]
        if a > b or c["probe_ms"] != [a, b] or c["gap_ms"] != b-a or c["strong"]:
            raise ValueError("换语种间隙异常或存在未解决的强活动")
        if not c["risk"]:
            if c.get("probes") or c.get("probe_chunks_ms"):
                raise ValueError("换语种间隙核验状态不符")
            continue
        probes = c.get("probes", [])
        windows = c["probe_chunks_ms"]
        if not windows or [p["interval_ms"] for p in probes] != windows:
            raise ValueError("可疑换语种间隙缺少补识别")
        last = a
        for (start, end), p in zip(windows, probes):
            if (not a <= start <= last < end <= b or "error" in p
                    or not isinstance(p.get("text"), str) or any(ch.isalnum() for ch in p["text"])):
                raise ValueError("换语种间隙补识别有缺口、错误或额外正文")
            last = end
        if last != b:
            raise ValueError("换语种间隙未核验到结束")


def finish_batch(batch):
    out = []
    for g, n, original, aligned, divided, precut in batch:
        row, ev, dec = json.loads(original), json.loads(aligned), json.loads(divided)
        first, second = (dec, ev) if precut else (ev, dec)
        if (sha(original) != first["source_sha256"]
                or sha(divided if precut else aligned) != second["source_sha256"]):
            raise ValueError(f"{g} 第 {n} 行的原文、对齐或切分文件不配套")
        if precut and (dec["grade"], dec["grade_line"], dec["merged_line"]) != (g, n, ev["merged_line"]):
            raise ValueError(f"{g} 第 {n} 行的原文、对齐或切分行号不一致")
        issues, changed, after, raw = list(ev["issues"]), 0, None, original
        if dec.get("error"):
            issues.append("long_segments" if "3000" in dec["error"] else "semantic_failed")
            ev["detail"] = dec["error"]
        if not issues:
            try:
                validate_switch_checks(ev)
                if precut:
                    from bc_realign.precut import rebuild
                    from classify_timestamps_abc import classify
                    updated = rebuild(row, dec, ev)
                    quality = classify(updated)
                    if any(t["end_ms"] - t["start_ms"] > 3000 for t in updated["timestamps"]):
                        issues.append("long_segments")
                        ev["detail"] = "已切短语实际对齐后仍超过 3000 ms"
                    else:
                        changed = len(updated["timestamps"])
                else:
                    updated, quality, changed = combine(row, ev, dec)
                after = quality["grade"]
                ev["after_reasons"] = quality["reasons"]
                if after == "C":
                    issues.append("invalid_output")
                if not issues:
                    raw = dump(updated)
            except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
                issues.append("invalid_output")
                ev["detail"] = str(exc)
        status = dict(grade=g, grade_line=n, ok=not issues, sha256=sha(raw), issues=issues,
                      new_grade=after, split_units=changed if not issues else 0)
        if len(ev.get("languages", [])) > 1:
            checks = ev.get("switches", [])
            status.update(switches=len(checks), probed_gaps=sum(bool(c.get("probes")) for c in checks),
                          probes=sum(len(c.get("probes", [])) for c in checks),
                          global_asr_issue=ev.get("global_asr_issue"))
        ev.update(grade=g, grade_line=n, issues=issues, audio=row.get("audios", row.get("audio")),
                  original_line=row.get("_bc_audio", {}).get("original_line"))
        audit = dump(ev)
        if issues:
            ev["reference"] = [m.get("content") for m in row.get("messages") or []
                               if isinstance(m, dict) and m.get("role") == "assistant"] \
                if isinstance(row.get("messages"), list) else row.get("text")
        out.append((status, raw, audit, dump(ev) if issues else None, ev.get("languages", [])))
    return out


def finish_jobs(plan, work):
    precut = bool(plan.get("phrases"))
    for grade in "BC":
        line, size, batch = 0, 0, []
        with ExitStack() as stack:
            src = stack.enter_context((Path(plan.get("phrases", plan["prepared"])) /
                                       f"{grade}.jsonl").open("rb"))
            if precut:
                originals = stack.enter_context((Path(plan["prepared"]) / f"{grade}.jsonl").open("rb"))
            for part in plan["parts"]:
                if part["grade"] != grade:
                    continue
                if src.tell() != part["start"]:
                    raise ValueError("分片起点不一致")
                name = part["name"] + ".jsonl"
                with ExitStack() as shard:
                    a = shard.enter_context((work / "align" / name).open("rb"))
                    if not precut:
                        d = shard.enter_context((work / "segment" / name).open("rb"))
                    while src.tell() < part["end"]:
                        ar = a.readline()
                        raw, dr = (originals.readline(), src.readline()) if precut else (src.readline(), d.readline())
                        line += 1
                        if not raw or not ar or not dr:
                            raise ValueError(f"{name} 缺少记录，请检查 {grade} 第 {line} 行")
                        batch.append((grade, line, raw, ar, dr, precut))
                        size += len(raw) + len(ar) + len(dr)
                        if size >= 1024 * 1024:
                            yield (batch,)
                            size, batch = 0, []
                    if a.readline() or (not precut and d.readline()) or src.tell() != part["end"]:
                        raise ValueError(f"{name} 有多余行或分片错位")
            if not plan["partial"] and (src.readline() or (precut and originals.readline())
                                        or line != plan["counts"].get(grade, 0)):
                raise ValueError(f"{grade} 录音数与 prepare 不同")
        if batch:
            yield (batch,)


def finish(args, plan, *, jobs=None):
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"请使用新的重标输出目录 {output}")
    if jobs is not None:
        cfg = dict(mode="precut", waves=plan["waves"])
    elif plan.get("phrases"):
        cfg = dict(segmented=plan["segmented"], mode="precut")
    else:
        cfg = load(args.work / "segment.json")
        for p in plan["parts"]:
            if not (args.work / "segment" / (p["name"] + ".jsonl")).is_file():
                raise ValueError(f"请先完成 segment 分片 {p['name']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".bc_finish_") as tmp:
        stage = Path(tmp) / "result"
        (stage / "review").mkdir(parents=True)
        results = {g: Counter(rows=0, passed=0, pending=0, split_units=0) for g in "BC"}
        errors, languages, grades, digest, count = Counter(), {}, Counter(), hashlib.sha256(), 0
        words_digest, stats = hashlib.sha256(), Counter()
        with ExitStack() as stack:
            def writer(name):
                return stack.enter_context((stage / name).open("wb"))
            streams = {g: writer(g + ".jsonl") for g in "BC"}
            reviews = {code: writer(f"review/{code}.jsonl") for code in ISSUES}
            statuses, words = writer("status.jsonl"), writer("word_timestamps.jsonl")
            pool = stack.enter_context(ProcessPoolExecutor(args.workers)) if args.workers > 1 else None
            tasks = jobs if jobs is not None else finish_jobs(plan, args.work)
            for batch in ordered(pool, finish_batch, tasks, args.workers):
                for status, raw, audit, review, langs in batch:
                    g = status["grade"]
                    streams[g].write(raw)
                    line = dump(status)
                    statuses.write(line)
                    digest.update(line)
                    words.write(audit)
                    words_digest.update(audit)
                    if len(langs) > 1:
                        stats["multilingual"] += 1
                        stats["multilingual_passed"] += int(status["ok"])
                        for field in ("switches", "probed_gaps", "probes"):
                            stats[field] += status[field]
                        if status["global_asr_issue"]:
                            stats["reference_disagreements"] += 1
                            stats["reference_disagreements_passed"] += int(status["ok"])
                    elif langs:
                        stats["monolingual"] += 1
                    else:
                        stats["undetermined"] += 1
                    for reason in status["issues"]:
                        reviews[reason].write(review)
                        errors[reason] += 1
                    stat = results[g]
                    stat["rows"] += 1
                    key = "passed" if status["ok"] else "pending"
                    stat[key] += 1
                    if status["ok"]:
                        stat["split_units"] += status["split_units"]
                    if status["new_grade"]:
                        grades[g + "→" + status["new_grade"]] += 1
                    for lang in langs:
                        languages.setdefault(lang, Counter())[key] += 1
                    count += 1
                    if count % 50000 == 0:
                        print(f"[核验] {count:,} 条，待复核 {sum(s['pending'] for s in results.values()):,}", flush=True)
        check_inputs(plan)
        summary = dict(results=results, issues=errors, languages=languages, grades=grades, partial=plan["partial"],
                       plan_sha256=sha((args.work / "plan.json").read_bytes()),
                       alignment_policy=plan["alignment_policy"], multilingual_global=plan["multilingual_global"],
                       word_timestamps_sha256=words_digest.hexdigest(), switch_stats=stats,
                       segment=cfg, audio_map_sha256=plan["audio_map_sha256"], status_sha256=digest.hexdigest())
        (stage / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        metric = "通过的新短语" if cfg.get("mode") == "precut" else "已拆分的旧单元"
        lines = ["# B/C 重标结果", "", f"| 组别 | 录音数 | 通过 | 待复核 | {metric} |",
                 "|---|---:|---:|---:|---:|"]
        for g, s in results.items():
            lines.append(f"| {g} | {s['rows']:,} | {s['passed']:,} | {s['pending']:,} | {s['split_units']:,} |")
        lines.extend(["", "## 换语种核验", "",
                      f"单语 {stats['monolingual']:,} 条，多语 {stats['multilingual']:,} 条，语种未确定 {stats['undetermined']:,} 条。",
                      f"多语通过 {stats['multilingual_passed']:,} 条。局部核验通过后共检查 {stats['switches']:,} 处切换，"
                      f"其中 {stats['probed_gaps']:,} 处间隙补识别，共 {stats['probes']:,} 次。",
                      f"多语整段识别模式为 {plan['multilingual_global']}。整段未达阈值或失败 {stats['reference_disagreements']:,} 条，"
                      f"其中 {stats['reference_disagreements_passed']:,} 条通过本阶段。"])
        lines.extend(["", "## 待复核原因", "", "同一条录音可能有多个原因。未通过行保留旧标注，发布时单列。", ""])
        lines.extend(f"- [{k}](review/{k}.jsonl) 共 {v:,} 条" for k, v in errors.most_common())
        lines.extend(["", "## 语种统计", "", "多语录音分别计入各语种。", ""])
        lines.extend(f"- {k} 通过 {v['passed']:,}，待复核 {v['pending']:,}" for k, v in sorted(languages.items()))
        (stage / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
        stage.rename(output)
    print(f"[核验完成] {output} {json.dumps(results, ensure_ascii=False)}")


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("必须大于零")
    return int(value)


def nonnegative(value):
    if int(value) < 0:
        raise argparse.ArgumentTypeError("不能为负数")
    return int(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    align = cmds.add_parser("align", help="复核正文并按语种做声学对齐")
    align.add_argument("prepared", type=Path)
    align.add_argument("work", type=Path)
    align.add_argument("--segmented", type=Path, help="用 resegment.py finish 生成的 segmented.jsonl 打时间戳")
    align.add_argument("--workers", type=positive, default=32, help="关联 27B 切分的 CPU 进程数")
    align.add_argument("--prefetch-workers", type=nonnegative, default=4,
                       help="每卡读取音频的线程数，0 关闭下一批预读")
    align.add_argument("--batch-buffer", type=positive, default=2,
                       help="准备 ASR 批量的几倍录音，至少覆盖一个 Aligner 批次")
    align.add_argument("--batch-size", type=positive, help="兼容旧参数，为未单独指定批量的两个模型设置共同上限")
    align.add_argument("--asr-batch-size", type=positive, help="每卡 Qwen3-ASR 每批上限，默认 64")
    align.add_argument("--align-batch-size", type=positive, help="每卡 Qwen3-ForcedAligner 每批上限，默认 128")
    align.add_argument("--audio-budget-seconds", type=positive, default=DEFAULT_BUDGET,
                       help="每次调用最长音频秒数乘以批量的上限，默认 1920，超长单条独立处理")
    align.add_argument("--asr-model", type=Path, required=True)
    align.add_argument("--align-model", type=Path, required=True)
    align.add_argument("--ctc-model", type=Path)
    align.add_argument("--audio-root", type=Path, help="有相对路径时，默认原始清单所在目录")
    align.add_argument("--shards", type=positive, default=32, help="每组分片数，与 GPU 数相互独立")
    align.add_argument("--limit", type=positive, help="每组前 N 条试跑，不能 publish")
    align.add_argument("--similarity", type=float, default=0.8)
    align.add_argument("--multilingual-global", choices=("reference", "skip"), default="reference",
                       help="多语录音整段 ASR 仅作参考，skip 跳过这次推理。逐段和换语种检查始终执行")
    segment = cmds.add_parser("segment", help="根据真实字词边界拆分长段")
    segment.add_argument("work", type=Path)
    method = segment.add_mutually_exclusive_group(required=True)
    method.add_argument("--model", type=Path)
    method.add_argument("--rules-only", action="store_true")
    segment.add_argument("--tp", type=positive, default=1)
    segment.add_argument("--batch-size", type=positive, default=32)
    for cmd in (align, segment):
        cmd.add_argument("--gpus", default="0", help="例如 0,1,2,3 或 cpu")
    check = cmds.add_parser("finish", help="汇总时间戳、重建 spans 并导出异常")
    check.add_argument("work", type=Path)
    check.add_argument("output", type=Path)
    final = cmds.add_parser("publish", help="恢复混音，按原顺序合入 A，隔离异常")
    for name in ("abc", "prepared", "realigned", "output"):
        final.add_argument(name, type=Path)
    for cmd in (check, final):
        cmd.add_argument("--workers", type=positive, default=32)
    args = parser.parse_args(argv)
    if args.command == "publish":
        from bc_realign.publish import publish
        summary = publish(args.abc, args.prepared, args.realigned, args.output, args.workers)
        print(f"[发布完成] {args.output} {json.dumps(summary, ensure_ascii=False)}")
        return
    if args.command == "align":
        args.work.mkdir(parents=True, exist_ok=True)
    # Protect .partial files from a second launch on the Linux training server.
    # A killed parent releases the advisory lock without leaving stale PID files.
    with (args.work / ".run.lock").open("a+b") as lock:
        if os.name == "posix":
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"已有任务正在运行 {args.work}") from exc
        plan = configure(args)
        if args.command == "finish":
            finish(args, plan)
        else:
            launch(args, plan)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        sys.exit(f"[错误] {exc}")
