#!/usr/bin/env python3
"""B/C 重标。已切分时用 align --segmented → finish → publish，见 resegment.md。"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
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

VERSION = 1
ISSUES = ("text_mismatch", "language_mismatch", "switch_error", "alignment_failed", "abnormal_duration",
          "long_segments", "invalid_source", "audio_error", "unsupported_language", "asr_failed",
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
        if not 0 < args.similarity <= 1:
            raise ValueError("--similarity 必须在 (0,1] 内")
        asr_id, align_id = model_id(args.asr_model), model_id(args.align_model)
        root = args.audio_root or Path(summary.get("original", str(prep / "unused"))).parent
        source, partial = prep, bool(args.limit)
        if args.segmented:
            from bc_realign import precut
            if (work / "plan.json").exists() and "phrases" not in load(work / "plan.json"):
                raise ValueError("旧对齐目录未使用 27B 切分，请用新工作目录")
            source, trial, refs = precut.prepare(prep, summary, args.segmented, work, args.workers)
            partial = partial or trial
        else:
            refs = [fingerprint(prep / name) for name in ("summary.json", "audio_map.jsonl")]
        files, parts = index(source, args.shards, args.limit)
        plan = dict(version=VERSION, prepared=str(prep), sources=files + refs, parts=parts,
                    partial=partial, counts=summary["counts"], audio_root=str(root.resolve()),
                    audio_map_sha256=summary["audio_map_sha256"], similarity=args.similarity,
                    asr=asr_id, align=align_id,
                    ctc=fingerprint(args.ctc_model) if args.ctc_model else None)
        if fa:
            from importlib.metadata import version
            plan["mms_fa"] = dict(uroman=version("uroman"), files=[
                fingerprint(args.ctc_model / name) for name in
                ("config.json", "preprocessor_config.json", "vocab.json", "model.safetensors")])
        if args.segmented:
            plan["phrases"] = str(source)
            plan["segmented"] = str(args.segmented.resolve())
        work.mkdir(parents=True, exist_ok=True)
        pin(work / "plan.json", plan)
        if not args.ctc_model:
            print("[提示] 未配置 CTC，阿语、泰语等录音将保留并列入复核，不会使用虚构时间戳")
    else:
        plan = load(work / "plan.json")
        if plan["version"] != VERSION:
            raise ValueError("工作目录版本不兼容")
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


def worker(args, plan, parts, devices):
    cpu = devices == "cpu"
    if not cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = devices
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      VLLM_WORKER_MULTIPROC_METHOD="spawn", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    stage, work = args.command, args.work
    acoustic_step = stage == "align"
    if acoustic_step:
        from bc_realign import acoustic
        model = acoustic.Models(args, "cpu" if cpu else "cuda:0")
    else:
        from bc_realign.semantic import Segmenter
        model = Segmenter(args.model, args.tp, args.batch_size)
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
            tick = monotonic()
            for batch in batches(stream, end, args.batch_size):
                rows = [json.loads(raw) for raw in batch]
                if acoustic_step:
                    results = acoustic.align_rows(rows, model, plan["audio_root"], args.similarity,
                                                  precut=bool(plan.get("phrases")))
                else:
                    results = divide(rows, model)
                if len(results) != len(batch):
                    raise RuntimeError("处理结果行数异常")
                for raw, result in zip(batch, results):
                    writer.write(dump(dict(result, source_sha256=sha(raw))))
                writer.flush()
                done += len(batch)
                if monotonic() - tick > 30:
                    print(f"[{stage} {devices}] {name} {done:,} 行，分片进度 "
                          f"{(stream.tell()-start)/(end-start):.1%}", flush=True)
                    tick = monotonic()
        partial.rename(output)
        print(f"[{stage} {devices}] 完成 {name} {done:,} 行", flush=True)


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
    pending = [p for p in plan["parts"] if not (folder / (p["name"] + ".jsonl")).exists()]
    if not pending:
        print("[断点] 所有分片已完成")
        return
    print(f"[{args.command}] 剩余 {len(pending)}/{len(plan['parts'])} 片，设备 {groups}", flush=True)
    if groups == ["cpu"]:
        worker(args, plan, pending, "cpu")
        return
    ctx = mp.get_context("spawn")
    procs = []
    try:
        for i, group in enumerate(groups[:len(pending)]):
            proc = ctx.Process(target=worker, args=(args, plan, pending[i::len(groups)], group))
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
    check_inputs(plan)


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


def finish_batch(batch):
    out = []
    for g, n, original, aligned, divided, precut in batch:
        first, second = (divided, aligned) if precut else (aligned, divided)
        if sha(original) != load_hash(first) or sha(first) != load_hash(second):
            raise ValueError(f"{g} 第 {n} 行的原文、对齐或切分文件不配套")
        row, ev, dec = json.loads(original), json.loads(aligned), json.loads(divided)
        if precut and (dec["grade"], dec["grade_line"], dec["merged_line"]) != (g, n, ev["merged_line"]):
            raise ValueError(f"{g} 第 {n} 行的原文、对齐或切分行号不一致")
        issues, changed, after, raw = list(ev["issues"]), 0, None, original
        if dec.get("error"):
            issues.append("long_segments" if "3000" in dec["error"] else "semantic_failed")
            ev["detail"] = dec["error"]
        if not issues:
            try:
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


def finish(args, plan):
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"请使用新的重标输出目录 {output}")
    if plan.get("phrases"):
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
        with ExitStack() as stack:
            def writer(name):
                return stack.enter_context((stage / name).open("wb"))
            streams = {g: writer(g + ".jsonl") for g in "BC"}
            reviews = {code: writer(f"review/{code}.jsonl") for code in ISSUES}
            statuses, words = writer("status.jsonl"), writer("word_timestamps.jsonl")
            pool = stack.enter_context(ProcessPoolExecutor(args.workers)) if args.workers > 1 else None
            for batch in ordered(pool, finish_batch, finish_jobs(plan, args.work), args.workers):
                for status, raw, audit, review, langs in batch:
                    g = status["grade"]
                    streams[g].write(raw)
                    line = dump(status)
                    statuses.write(line)
                    digest.update(line)
                    words.write(audit)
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
                       segment=cfg, audio_map_sha256=plan["audio_map_sha256"], status_sha256=digest.hexdigest())
        (stage / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        metric = "通过的新短语" if plan.get("phrases") else "已拆分的旧单元"
        lines = ["# B/C 重标结果", "", f"| 组别 | 录音数 | 通过 | 待复核 | {metric} |",
                 "|---|---:|---:|---:|---:|"]
        for g, s in results.items():
            lines.append(f"| {g} | {s['rows']:,} | {s['passed']:,} | {s['pending']:,} | {s['split_units']:,} |")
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    align = cmds.add_parser("align", help="复核正文并按语种做声学对齐")
    align.add_argument("prepared", type=Path)
    align.add_argument("work", type=Path)
    align.add_argument("--segmented", type=Path, help="用 resegment.py finish 生成的 segmented.jsonl 打时间戳")
    align.add_argument("--workers", type=positive, default=32, help="关联 27B 切分的 CPU 进程数")
    align.add_argument("--asr-model", type=Path, required=True)
    align.add_argument("--align-model", type=Path, required=True)
    align.add_argument("--ctc-model", type=Path)
    align.add_argument("--audio-root", type=Path, help="有相对路径时，默认原始清单所在目录")
    align.add_argument("--shards", type=positive, default=32, help="每组分片数，与 GPU 数相互独立")
    align.add_argument("--limit", type=positive, help="每组前 N 条试跑，不能 publish")
    align.add_argument("--similarity", type=float, default=0.8)
    segment = cmds.add_parser("segment", help="根据真实字词边界拆分长段")
    segment.add_argument("work", type=Path)
    method = segment.add_mutually_exclusive_group(required=True)
    method.add_argument("--model", type=Path)
    method.add_argument("--rules-only", action="store_true")
    segment.add_argument("--tp", type=positive, default=1)
    for cmd, size in ((align, 8), (segment, 32)):
        cmd.add_argument("--gpus", default="0", help="例如 0,1,2,3 或 cpu")
        cmd.add_argument("--batch-size", type=positive, default=size)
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
