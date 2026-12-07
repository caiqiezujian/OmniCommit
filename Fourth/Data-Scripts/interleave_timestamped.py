#!/usr/bin/env python3
"""从单语时间戳记录按语义块交错合成多轮录音；在服务器直接运行本文件。"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import json
import math
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile, TemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profile_monolingual_audio_names import assistant_languages
from fourth_asr.interleave_audio import load_source, render_sample
from fourth_asr.interleave_manifest import detect_format, iter_records, read_record
from fourth_asr.interleave_plan import origin_key, plan_blocks


# 只改这两处路径。新清单自动写在原清单旁边，保留原来的 JSON 数组或 JSONL 格式。
INPUT_MANIFEST = Path("/data/yb/Code/OmniCommit/Fourth/datasets/timestamps/All_data/timestamps_filter.jsonl")
AUDIO_OUTPUT_DIR = INPUT_MANIFEST.parent / "interleaved_wavs"
LANGUAGES = "en zh pt fr es it de ru ja ko ar".split()
TARGET = 15000
SEED = 20261207
POOL_PER_LANGUAGE = 30000
MODE_WEIGHTS = {1: 30, 2: 60, 3: 10}
MAX_SECONDS = 120
ATTEMPTS_PER_SAMPLE = 60
SOURCE_ERRORS = (ValueError, KeyError, TypeError, IndexError, OverflowError, RuntimeError, OSError)


def dump(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def scan(source, fmt, languages, capacity, rng, counts):
    """单遍蓄水池抽样。数百万条只存有限数量的文件偏移，不逐条打开音频。"""
    pools = {lang: [] for lang in languages}
    seen = Counter()
    for here, raw in iter_records(source, fmt):
        counts["input_lines"] += 1
        if counts["input_lines"] % 100000 == 0:
            print(f"[扫描] {counts['input_lines']:,} 行，候选 {sum(seen.values()):,}", flush=True)
        try:
            row = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"输入清单在字节 {here} 处包含无效 JSON") from exc
        try:
            codes = assistant_languages(row)
            if len(codes) != 1:
                counts["multi_or_untagged"] += 1
                continue
            lang, = codes
            if lang not in pools:
                counts["unselected_language"] += 1
                continue
            if row.get("synthesis"):
                counts["previously_synthesized"] += 1
                continue
            audio = row.get("audios")
            if not isinstance(audio, list) or len(audio) != 1 or not isinstance(audio[0], str):
                raise ValueError("missing audio")
            if not audio[0].lower().endswith(".wav") or not origin_key(audio[0]):
                counts["unrecognized_name_or_non_wav"] += 1
                continue
            if not isinstance(row.get("timestamps"), list) or not row["timestamps"]:
                raise ValueError("missing timestamps")
        except (ValueError, TypeError, KeyError, RecursionError):
            counts["invalid_candidate"] += 1
            continue
        seen[lang] += 1
        pool = pools[lang]
        if len(pool) < capacity:
            pool.append(here)
        else:
            i = rng.randrange(seen[lang])
            if i < capacity:
                pool[i] = here
    for pool in pools.values():
        rng.shuffle(pool)
    return pools, seen


def jobs_for(target, modes, rng):
    weights = {m: MODE_WEIGHTS[m] for m in modes}
    total = sum(weights.values())
    quotas = {m: target*w//total for m, w in weights.items()}
    for m in sorted(modes, key=lambda m: target*weights[m] % total, reverse=True)[:target-sum(quotas.values())]:
        quotas[m] += 1
    jobs = [m for m, qty in quotas.items() for _ in range(qty)]
    rng.shuffle(jobs)
    return quotas, jobs


def take_sources(stream, fmt, root, pools, slots, rng, consumed_paths, counts, examples):
    # 失败的组合可以换搭档；只有坏素材或成功使用的素材才永久离开候选池。
    picked, families, deferred = [], set(), []
    try:
        for lang in slots:
            pool = pools[lang]
            for _ in range(min(40, len(pool))):
                ix = rng.randrange(len(pool))
                pool[ix], pool[-1] = pool[-1], pool[ix]
                offset = pool.pop()
                row = read_record(stream, offset, fmt)
                path = (root / row["audios"][0]).resolve()
                if path in consumed_paths:
                    continue
                family = origin_key(row["audios"][0])
                if family in families:
                    deferred.append((lang, offset))
                    counts["same_origin_draws"] += 1
                    continue
                try:
                    source = load_source(row, path, lang)
                except SOURCE_ERRORS as exc:
                    counts["unusable_sources"] += 1
                    if len(examples) < 15:
                        examples.append({"audio": str(path), "reason": str(exc)})
                    continue
                picked.append((lang, offset, source))
                families.add(family)
                break
            else:
                for code, offset, _ in picked:
                    deferred.append((code, offset))
                return []
        return picked
    finally:
        for code, offset in deferred:
            pools[code].append(offset)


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
          pool_per_language=POOL_PER_LANGUAGE):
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
    rng = random.Random(seed)
    counts, produced, directed, bad = Counter(), Counter(), Counter(), Counter()
    examples = []
    used_paths, excluded = set(), set()
    length_bins = Counter()
    with ExitStack() as stack:
        stream = stack.enter_context(source_path.open("rb"))
        # 避免同一个源清单启动两个写任务。正常退出和异常退出均清理标记。
        lock = output.with_name(output.name + ".lock")
        lock.touch(exist_ok=False)
        stack.callback(lock.unlink, missing_ok=True)
        before = source_path.stat()
        fmt = detect_format(stream)
        stream.seek(0)
        pools, seen = scan(stream, fmt, languages, pool_per_language, rng, counts)
        active = [lang for lang, pool in pools.items() if pool]
        if not active:
            raise ValueError("没有可用的单语候选；请检查输入路径、文件名及语种标签")
        quotas, jobs = jobs_for(target, range(1, min(3, len(active))+1), rng)
        print(f"[候选] {dict(seen)}；[目标] {quotas}", flush=True)
        # 少量新增行先暂存，在同一清单写入剩余原行后追加；对外只有一个结果清单。
        with TemporaryFile(mode="w+b", dir=output.parent) as out:
            for job_no, mode in enumerate(jobs, 1):
                for _ in range(ATTEMPTS_PER_SAMPLE):
                    available = [lang for lang in active if pools[lang]]
                    if len(available) < mode or sum(len(pool) for pool in pools.values()) < 2:
                        break
                    slots = rng.sample(available, mode)
                    # 同语至少两个不同源；多语偶尔加入同语的另一位来源。
                    desired = rng.choice((2, 3, 4)) if mode < 3 else rng.choice((3, 4, 5))
                    while len(slots) < desired:
                        choices = [l for l in slots if len(pools[l]) > slots.count(l)]
                        if not choices:
                            break
                        slots.append(rng.choice(choices))
                    if len(slots) < 2:
                        continue
                    rng.shuffle(slots)
                    picked = take_sources(stream, fmt, source_path.parent, pools, slots, rng, used_paths, counts, examples)
                    if not picked:
                        continue
                    sources = [s for _, _, s in picked]
                    try:
                        plan = plan_blocks(sources, rng, max_seconds=MAX_SECONDS)
                        # 半数连接不加静音，其余短停顿。总长度同时包含自然停顿及添加的静音。
                        duration = sum(max(u.end_ms for u in sources[i].units[a:b]) - sources[i].units[a].start_ms
                                       for i,a,b in plan)
                        budget = max(0, math.floor(MAX_SECONDS*1000-duration-len(plan)))
                        gaps = [0]
                        for _block in plan[1:]:
                            gap = min(budget, rng.randint(80, 400)) if rng.random() < .5 else 0
                            gaps.append(gap)
                            budget -= gap
                        number = counts["generated"] + 1
                        wav = folder / f"interleave_{number:06d}.wav"
                        row = render_sample(sources, plan, gaps, wav)
                        clips = row["synthesis"]["clips"]
                        seconds = clips[-1]["end_frame"] / row["synthesis"]["sample_rate"]
                        if seconds > MAX_SECONDS:
                            wav.unlink()
                            raise ValueError("拼接后音频超过 120 秒")
                    except ValueError as exc:
                        bad[str(exc)[:160]] += 1
                        for lang, offset, _ in picked:
                            pools[lang].append(offset)
                        continue
                    order = [picked[i][0] for i, _, _ in plan]
                    row["synthesis"].update(scenario="semantic_interleave", languages=order)
                    for i, (_, offset, src) in enumerate(picked):
                        used_paths.add(src.path)
                        used = [clip for clip in clips if clip["audio"] == str(src.path)]
                        all_units = sum(b-a for k,a,b in plan if k == i) == len(src.units)
                        all_frames = (used[0]["source_start_frame"] == 0 and used[-1]["source_end_frame"] == src.frames
                                      and all(a["source_end_frame"] == b["source_start_frame"]
                                              for a, b in zip(used, used[1:])))
                        for clip in used:
                            clip["whole_source_used"] = all_units and all_frames
                        if all_units and all_frames:
                            excluded.add(offset)
                    out.write((dump(row) + "\n").encode("utf-8"))
                    out.flush()
                    counts["generated"] += 1
                    produced[mode] += 1
                    directed.update(f"{a}->{b}" for a,b in zip(order, order[1:]) if a != b)
                    length_bins["<60s" if seconds < 60 else "60-<90s" if seconds < 90 else "90-120s"] += 1
                    break
                else:
                    counts["attempt_limit"] += 1
                if job_no == 1 or job_no % 100 == 0:
                    print(f"[拼接] 任务 {job_no}/{target}，成功 {counts['generated']}，分布 {dict(produced)}", flush=True)
            if (before.st_size, before.st_mtime_ns) != (source_path.stat().st_size, source_path.stat().st_mtime_ns):
                raise RuntimeError("输入文件在构建期间发生变化")
            counts["original_rows_consumed"] = len(excluded)
            write_manifest(stream, fmt, out, output, excluded, counts)
    report = dict(input=str(source_path), output=str(output), audio_dir=str(folder), seed=seed,
                  requested=target, generated=counts["generated"],
                  requested_by_language_count=quotas, generated_by_language_count=produced,
                  duration_bins=length_bins, directed_switches=directed, candidate_rows_by_language=seen,
                  counts=counts, invalid_source_examples=examples, rejected_plans=bad.most_common(15))
    print(f"[完成] 新增 {counts['generated']}/{target} 条，替换原行 {len(excluded)}，"
          f"保留原行 {counts['original_rows_kept']}，总行数 {counts['combined_rows']}。"
          f"\n[语种数分布] {dict(produced)}  [时长分布] {dict(length_bins)}"
          f"\n[清单] {output}\n[音频] {folder}", flush=True)
    if counts["generated"] < target:
        print(f"[未达目标] 素材错误 {counts['unusable_sources']}；示例 {examples[:3]}；"
              f"常见拼接失败原因 {bad.most_common(3)}", flush=True)
    return report


if __name__ == "__main__":
    result = build(INPUT_MANIFEST, AUDIO_OUTPUT_DIR)
    sys.exit(0 if result["generated"] == TARGET else 1)
