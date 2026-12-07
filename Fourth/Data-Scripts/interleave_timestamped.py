#!/usr/bin/env python3
"""从单语时间戳记录按语义块交错合成多轮录音；在服务器直接运行本文件。"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory, TemporaryFile
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourth_asr.interleave_manifest import detect_format, iter_records, read_record
from fourth_asr.interleave_plan import origin_key
from fourth_asr.interleave_scan import scan
from fourth_asr.interleave_worker import close_source_threads, run_render


# 只改这两处路径。新清单自动写在原清单旁边，保留原来的 JSON 数组或 JSONL 格式。
INPUT_MANIFEST = Path("/data/yb/Code/OmniCommit/Fourth/datasets/timestamps/All_data/timestamps_filter.jsonl")
AUDIO_OUTPUT_DIR = INPUT_MANIFEST.parent / "interleaved_wavs"
LANGUAGES = "en zh pt fr es it de ru ja ko ar".split()
TARGET = 15000
SEED = 20261207
POOL_PER_LANGUAGE = 30000
MODE_WEIGHTS = {1: 3, 2: 94, 3: 3}
MAX_SECONDS = 120
ATTEMPTS_PER_SAMPLE = 60
# 大清单解析和 WAV 合成依次使用进程池。每个合成进程中的 I/O 线程只读自己选中的来源。
AVAILABLE_CPUS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
SCAN_WORKERS = min(8, AVAILABLE_CPUS)
WAV_WORKERS = min(8, AVAILABLE_CPUS)
SOURCE_IO_THREADS = 2
# 固定调度批次，保证同一 seed 在单进程和多进程中得到相同的候选、回收顺序和输出。
JOBS_PER_BATCH = 32


def dump(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def jobs_for(target, modes, rng):
    weights = {m: MODE_WEIGHTS[m] for m in modes}
    total = sum(weights.values())
    quotas = {m: target*w//total for m, w in weights.items()}
    for m in sorted(modes, key=lambda m: target*weights[m] % total, reverse=True)[:target-sum(quotas.values())]:
        quotas[m] += 1
    jobs = [m for m, qty in quotas.items() for _ in range(qty)]
    rng.shuffle(jobs)
    return quotas, jobs


def draw_slots(active, pools, mode, rng):
    minimum_sources = 2 if mode == 1 else 1
    available = [lang for lang in active if len(pools[lang]) >= minimum_sources]
    if len(available) < mode:
        return []
    slots = rng.sample(available, mode)
    desired = rng.choice((2, 3, 4)) if mode < 3 else rng.choice((3, 4, 5))
    while len(slots) < desired:
        choices = [lang for lang in slots if len(pools[lang]) > slots.count(lang)]
        if mode == 2:
            choices = [lang for lang in choices if slots.count(lang) == 1]
        if not choices:
            break
        slots.append(rng.choice(choices))
    rng.shuffle(slots)
    return slots if len(slots) >= 2 else []


def reserve_sources(stream, fmt, root, pools, slots, rng, used_paths, reserved_paths, counts):
    """主进程独占候选池。已占用但尚未成功的同路径记录放回，整批结束后可再选。"""
    picked, families, deferred = [], set(), []
    try:
        for lang in slots:
            pool = pools[lang]
            for _ in range(min(40, len(pool))):
                ix = rng.randrange(len(pool))
                pool[ix], pool[-1] = pool[-1], pool[ix]
                offset = pool.pop()
                row = read_record(stream, offset, fmt)
                path = str((root / row["audios"][0]).resolve())
                if path in used_paths:
                    continue
                family = origin_key(row["audios"][0])
                if family in families or any(prev[2] == path for prev in picked):
                    counts["same_origin_draws"] += 1
                    deferred.append((lang, offset))
                    continue
                if path in reserved_paths:
                    deferred.append((lang, offset))
                    continue
                picked.append((lang, offset, path, row))
                families.add(family)
                break
            else:
                deferred.extend((code, offset) for code, offset, _, _ in picked)
                return []
        reserved_paths.update(item[2] for item in picked)
        return picked
    finally:
        for code, offset in deferred:
            pools[code].append(offset)


def generate(stream, fmt, root, pools, jobs, rng, stage, folder, out, executor, io_threads, report):
    used_paths, excluded = set(), set()
    active = [lang for lang in pools if pools[lang]]
    counts = report["counts"]
    started = monotonic()
    for begin in range(0, len(jobs), JOBS_PER_BATCH):
        end = min(begin + JOBS_PER_BATCH, len(jobs))
        remaining = list(range(begin, end))
        finished = {}
        for _ in range(ATTEMPTS_PER_SAMPLE):
            if not remaining:
                break
            # 完成顺序由任务编号决定，不依赖某个工作进程的速度。
            reserved, dispatched, retry = set(), [], []
            for idx in remaining:
                slots = draw_slots(active, pools, jobs[idx], rng)
                if not slots:
                    if dispatched:
                        retry.append(idx)  # 当前批次可能会退回可用素材。
                    continue
                picked = reserve_sources(stream, fmt, root, pools, slots, rng, used_paths, reserved, counts)
                if not picked:
                    retry.append(idx)
                    continue
                wav = stage / f"interleave_{idx+1:06d}.wav"
                args = (picked, rng.getrandbits(64), MAX_SECONDS, wav, io_threads)
                result = executor.submit(run_render, *args) if executor is not None else run_render(*args)
                dispatched.append((idx, wav, picked, result))
            for idx, wav, picked, result in dispatched:
                if executor is not None:
                    result = result.result()
                if "row" not in result:
                    invalid = dict(result["invalid"])
                    counts["unusable_sources"] += len(invalid)
                    if not invalid:
                        report["rejected_plans"][result["reason"][:160]] += 1
                    for lang, offset, path, _ in picked:
                        if offset not in invalid:
                            pools[lang].append(offset)
                        elif len(report["invalid_source_examples"]) < 15:
                            report["invalid_source_examples"].append({"audio": path, "reason": invalid[offset]})
                    retry.append(idx)
                    continue
                used_paths.update(item[2] for item in picked)
                excluded.update(result["whole_offsets"])
                row = result["row"]
                row["audios"] = [str(folder / wav.name)]
                finished[idx] = (dump(row) + "\n").encode("utf-8")
                mode, seconds, switches = jobs[idx], result["seconds"], result["switches"]
                counts["generated"] += 1
                report["generated_by_language_count"][mode] += 1
                report["directed_switches"].update(switches)
                if mode == 2:
                    report["bilingual_switch_counts"][len(switches)] += 1
                bucket = "<60s" if seconds < 60 else "60-<90s" if seconds < 90 else "90-120s"
                report["duration_bins"][bucket] += 1
            remaining = sorted(retry)
        counts["attempt_limit"] += len(remaining)
        for idx in sorted(finished):
            out.write(finished[idx])
        if begin == 0 or end // 100 > begin // 100 or end == len(jobs):
            elapsed = monotonic() - started
            eta = (len(jobs) - end) * elapsed / end / 60
            print(f"[拼接] 任务 {end}/{len(jobs)}，成功 {counts['generated']}，"
                  f"本阶段预计剩余 {eta:.1f} 分钟", flush=True)
    return excluded


def write_manifest(source, fmt, generated, output, excluded_offsets, report):
    """写一个最终清单；不复制任何旧音频。原记录仍相对于同一目录解析。"""
    with NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", suffix=".tmp", delete=False) as out:
        tmp = Path(out.name)
    try:
        with tmp.open("wb") as out:
            written = 0

            def write_item(raw):
                nonlocal written
                if fmt == "array" and written:
                    out.write(b",\n")
                out.write(raw)
                if fmt == "jsonl":
                    out.write(b"\n")
                written += 1

            if fmt == "array":
                out.write(b"[\n")
            source.seek(0)
            for offset, raw in iter_records(source, fmt):
                if offset in excluded_offsets or not raw.strip():
                    continue
                # 第一遍已逐条解析，这里原样保留字段、内容和相对路径。
                write_item(raw)
            report["original_rows_kept"] = written
            generated.seek(0)
            for raw in generated:
                write_item(raw.rstrip(b"\r\n"))
            if fmt == "array":
                out.write(b"\n]\n")
            report["combined_rows"] = written
        if output.exists():
            raise FileExistsError(output)
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)


def build(input_path, audio_dir, *, output_path=None, target=TARGET, seed=SEED, languages=LANGUAGES,
          pool_per_language=POOL_PER_LANGUAGE, workers=WAV_WORKERS, scan_workers=SCAN_WORKERS,
          source_io_threads=SOURCE_IO_THREADS):
    source_path, folder = Path(input_path).resolve(strict=True), Path(audio_dir).resolve()
    output = (Path(output_path).resolve() if output_path is not None else
              source_path.with_name(source_path.stem + ".interleaved" + source_path.suffix))
    if output.parent != source_path.parent or output == source_path:
        raise ValueError("输出清单须为输入旁边的另一个文件")
    if output.exists():
        raise FileExistsError(output)
    if not languages or len(set(languages)) != len(languages) or min(target, pool_per_language) < 1:
        raise ValueError("语种列表、目标条数或抽样池设置无效")
    folder.mkdir(parents=True, exist_ok=True)
    if next(folder.glob("interleave_*.wav"), None) is not None:
        raise FileExistsError(f"目录中已有 interleave_*.wav，请为本次生成指定独立音频目录：{folder}")
    if any(type(n) is not int or n < 1 for n in (workers, scan_workers, source_io_threads)):
        raise ValueError("workers、scan_workers、source_io_threads 必须是正整数")
    rng = random.Random(seed)
    counts = Counter()
    produced, length_bins, bilingual_switch_counts = Counter(), Counter(), Counter()
    examples, bad = [], Counter()
    report = dict(input=str(source_path), output=str(output), audio_dir=str(folder), seed=seed,
                  requested=target, generated_by_language_count=produced, duration_bins=length_bins,
                  directed_switches=Counter(), bilingual_switch_counts=bilingual_switch_counts,
                  counts=counts, invalid_source_examples=examples, rejected_plans=bad)
    with ExitStack() as stack:
        for lock in (output.with_name(output.name + ".lock"), folder / ".interleave.lock"):
            lock.touch(exist_ok=False)
            stack.callback(lock.unlink, missing_ok=True)
        stream = stack.enter_context(source_path.open("rb"))
        before = source_path.stat()
        fmt = detect_format(stream)
        started = monotonic()
        pools, seen = scan(stream, fmt, languages, pool_per_language, rng, counts, workers=scan_workers)
        report["scan_seconds"] = monotonic() - started
        if not any(pools.values()):
            raise ValueError("没有可用的单语候选；请检查输入路径、文件名及语种标签")
        quotas, jobs = jobs_for(target, range(1, min(3, len(languages))+1), rng)
        wav_workers = min(workers, len(jobs), JOBS_PER_BATCH)
        print(f"[候选] {dict(seen)}；[目标] {quotas}；扫描耗时 {report['scan_seconds']:.1f} 秒", flush=True)
        print(f"[合成并发] {wav_workers} 个进程，每进程最多 {source_io_threads} 个源音频读取线程", flush=True)
        stage = Path(stack.enter_context(TemporaryDirectory(prefix=".interleave-", dir=folder)))
        out = stack.enter_context(TemporaryFile(mode="w+b", dir=output.parent))
        started = monotonic()
        with ExitStack() as processes:
            executor = processes.enter_context(ProcessPoolExecutor(wav_workers)) if wav_workers > 1 else None
            if executor is None:
                processes.callback(close_source_threads)
            excluded = generate(stream, fmt, source_path.parent, pools, jobs, rng, stage, folder,
                                out, executor, source_io_threads, report)
        report["render_seconds"] = monotonic() - started
        after = source_path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError("输入文件在构建期间发生变化")
        counts["original_rows_consumed"] = len(excluded)
        print("[清单] 开始顺序写入最终清单", flush=True)
        started = monotonic()
        # 只发布本次成功生成的 WAV。独占创建防止覆盖，清单发布失败则撤回本次文件。
        with ExitStack() as rollback:
            for wav in stage.glob("*.wav"):
                final = folder / wav.name
                final.touch(exist_ok=False)
                rollback.callback(final.unlink, missing_ok=True)
                wav.replace(final)
            write_manifest(stream, fmt, out, output, excluded, counts)
            rollback.pop_all()
        report["manifest_seconds"] = monotonic() - started
    report.update(generated=counts["generated"], requested_by_language_count=quotas,
                  candidate_rows_by_language=seen, rejected_plans=bad.most_common(15))
    print(f"[完成] 新增 {counts['generated']}/{target} 条，替换原行 {len(excluded)}，"
          f"保留原行 {counts['original_rows_kept']}，总行数 {counts['combined_rows']}。"
          f"\n[语种数分布] {dict(produced)}  [时长分布] {dict(length_bins)}"
          f"\n[双语样本按实际切换次数] {dict(sorted(bilingual_switch_counts.items()))}"
          f"\n[耗时] 扫描 {report['scan_seconds']:.1f} 秒，拼接 {report['render_seconds']:.1f} 秒，"
          f"发布 WAV 和总清单 {report['manifest_seconds']:.1f} 秒"
          f"\n[清单] {output}\n[音频] {folder}", flush=True)
    if counts["generated"] < target:
        print(f"[未达目标] 素材错误 {counts['unusable_sources']}；示例 {examples[:3]}；"
              f"常见拼接失败原因 {bad.most_common(3)}", flush=True)
    return report


if __name__ == "__main__":
    result = build(INPUT_MANIFEST, AUDIO_OUTPUT_DIR)
    sys.exit(0 if result["generated"] == TARGET else 1)
