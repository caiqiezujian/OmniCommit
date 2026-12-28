"""Join native phrase clocks with the original transcript and mixed path in one pass."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from heapq import merge
import json
from pathlib import Path

from . import partition, phrase_timing, precut, quality, resegment as pipe, waves
from .run import check_inputs, dump, fingerprint, load, sha


def _paired(prepared, source, phases, final):
    """Merge sparse waves in grade order, reading clean rows in the audio map's order."""
    with ExitStack() as stack:
        readers = {g: stack.enter_context((prepared / f"{g}.jsonl").open("rb")) for g in "BC"}
        streams = {g: merge(*(waves._grade_stream(work, plan, g) for work, plan in phases),
                            key=lambda item: item[0]) for g in "BC"}
        heads = {g: next(stream, None) for g, stream in streams.items()}
        for n, (g, pos, _, raw, entry) in enumerate(partition.source_order(prepared, source, readers), 1):
            head = heads[g]
            if not raw or not entry or (head and head[0] < pos):
                raise ValueError(f"{g} 第 {pos} 行音频映射或批次错序")
            if not head or head[0] != pos:
                if final:
                    raise ValueError(f"{g} 第 {pos} 行没有对齐结果")
                continue
            yield n, entry, raw, head[1], head[2]
            heads[g] = next(streams[g], None)
        if any(heads.values()):
            raise ValueError("B/C 对齐结果有重复行或多余行")


def _rebuild(batch):
    out = []
    for n, entry, raw, aligned, phrases in batch:
        row, ev, job = json.loads(raw), json.loads(aligned), json.loads(phrases)
        partition.verify_map(row, entry)
        if (sha(raw) != job["source_sha256"] or sha(phrases) != ev["source_sha256"]
                or n != ev["merged_line"] or n != job["merged_line"]
                or job["audio"] != entry["clean_audio"] or ev.get("granularity") != "phrase"
                or any(job[key] != entry[key] for key in ("original_line", "grade", "grade_line"))):
            raise ValueError(f"合并第 {n} 行的原文、切分、对齐或路径不配套")
        issues = list(ev["issues"])
        detail = ev.get("detail", "")
        flags = []
        switch = ev.get("switch_check")
        if not issues:
            retained = switch and switch["outcome"] == "original" and ev.get("retained_row")
            if (job.get("issue") and not retained) or not ev.get("native_check", {}).get("valid"):
                raise ValueError(f"合并第 {n} 行缺少有效的原生时间记录")
            try:
                if retained:
                    from .switch_source import validate_original
                    validate_original(row, ev["recording_ms"])
                else:
                    row = precut.rebuild(row, job, ev)
            except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
                issues.append("invalid_output")
                detail = str(exc)
            else:
                flags = [k for k, yes in quality.native_flags(job, ev).items() if yes]
        if entry["background_audio"] is not None:
            row.pop(partition.mapping.MARKER)
            row["audios"] = [entry["background_audio"]]
        review = None
        if issues or flags:
            review = dump(dict(entry, merged_line=n, issues=issues, detail=detail,
                               flags=flags, timing=ev.get("native_check")))
        origin = None
        if switch:
            origin = dict(entry, merged_line=n, outcome="pending" if issues else switch["outcome"],
                          runs=ev.get("runs", []), check=switch)
        out.append((entry["line"], entry["grade"], entry["grade_line"], dump(row), issues, flags, review, origin))
    return out


def _with_a(abc, counts, results):
    """Read A in the parent process so unchanged audio records never enter the worker pool."""
    seen = Counter()
    with (abc / "A.jsonl").open("rb") as a, (abc / "index.tsv").open(encoding="utf-8-sig") as index:
        if index.readline().rstrip("\r\n") != "line\tgrade\tgrade_line\treasons":
            raise ValueError("ABC index.tsv 表头不符")
        for line, record in enumerate(index, 1):
            fields = record.split("\t", 3)
            if len(fields) != 4 or fields[0] != str(line) or fields[1] not in ("A", "B", "C"):
                raise ValueError(f"ABC 索引第 {line} 条缺失或错序")
            grade = fields[1]
            seen[grade] += 1
            if fields[2] != str(seen[grade]):
                raise ValueError(f"ABC 索引第 {line} 条组内行号错误")
            if grade == "A":
                raw = a.readline()
                if not raw.strip():
                    raise ValueError(f"A 第 {seen[grade]} 条为空或缺失")
                yield line, grade, seen[grade], raw if raw.endswith(b"\n") else raw+b"\n", [], [], None, None
            else:
                item = next(results, None)
                if not item or item[:3] != (line, grade, seen[grade]):
                    raise ValueError(f"ABC 索引第 {line} 条与 B/C 映射不一致")
                yield item
        if (a.readline() or next(results, None) or
                any(seen[g] != counts.get(g, 0) for g in "ABC")):
            raise ValueError("ABC 索引、路径映射与实际行数不一致")


def export(args, phases, expected, *, final):
    dest = args.root / ("final" if final else "first_export")
    source = load(args.prepared / "summary.json")
    if any(not phrase_timing.is_native(plan["alignment_policy"]) for _, plan in phases):
        raise ValueError("只可导出原生时间戳批次")
    switch = args.alignment_policy == phrase_timing.SWITCH
    plan = waves.final_plan(args.prepared, phases) if phases else dict(sources=[])
    if final:
        if source.get("abc") and Path(source["abc"]).exists() and not args.abc.samefile(source["abc"]):
            raise ValueError("ABC 目录与干声准备时使用的目录不同")
        plan["sources"].extend(fingerprint(args.abc / f) for f in ("A.jsonl", "index.tsv"))
    identity = sha(dump(dict(plan=plan, expected=expected, final=final)))
    names = ("timestamped.jsonl", "pending.jsonl", "pending_reasons.jsonl", "risks.jsonl")
    if switch:
        names += ("provenance.jsonl",)
    if dest.exists():
        result = load(dest / "summary.json")
        if (result["identity"] != identity or
                result["files"] != {f: fingerprint(dest / f)[1:] for f in names}):
            raise ValueError(f"导出目录与当前批次不符或文件发生变化 {dest}")
        print(f"[导出] 复用已完成结果 {dest}", flush=True)
        return result

    total = expected + (source["counts"].get("A", 0) if final else 0)
    counts, published, reasons, flags = (Counter() for _ in range(4))
    num = pending = risks = 0
    outcomes = Counter()
    print(f"[导出] 共 {total:,} 条，{args.workers} 进程恢复语种、说话人和混音路径", flush=True)
    with pipe.new_dir(dest) as stage:
        with ExitStack() as stack:
            main, rejected, details, warnings = [stack.enter_context((stage / f).open("wb")) for f in names[:4]]
            if switch:
                origins = stack.enter_context((stage / names[4]).open("wb"))
            jobs = pipe.chunks(_paired(args.prepared, source, phases, final), size=24)
            batches = partition.abc.audit.parallel(_rebuild, jobs, args.workers)
            items = (item for batch in batches for item in batch)
            for num, (_, grade, _, raw, issues, markers, review, origin) in enumerate(
                    _with_a(args.abc, source["counts"], items) if final else items, 1):
                counts[grade] += 1
                if issues:
                    rejected.write(raw)
                    details.write(review)
                    pending += 1
                    reasons.update(issues)
                else:
                    main.write(raw)
                    published[grade] += 1
                    if markers:
                        warnings.write(review)
                        risks += 1
                        flags.update(markers)
                if switch and grade != "A":
                    if not origin:
                        raise ValueError("分语种结果缺少来源，不能混用其他策略的断点")
                    outcomes[origin["outcome"]] += 1
                    origin["pending_line" if issues else "timestamped_line"] = pending if issues else num-pending
                    origins.write(dump(origin))
                if num % 50000 == 0:
                    print(f"[导出] {num:,}/{total:,} 条，待复核 {pending:,} 条", flush=True)
        if num != total or counts["B"]+counts["C"] != expected:
            raise ValueError("导出数量与批次清单不符")
        check_inputs(plan)
        result = dict(identity=identity, final=final, counts=dict(counts), published=dict(published),
                      timestamped_rows=num-pending, pending_rows=pending, issues=dict(reasons),
                      risk_rows=risks, flags=dict(flags), files={f: fingerprint(stage / f)[1:] for f in names})
        if switch:
            if sum(outcomes.values()) != expected or outcomes["pending"] != pending:
                raise ValueError("分语种标注来源与导出条数不符")
            result["bc_outcomes"] = dict(outcomes)
        (stage / "summary.json").write_bytes(dump(result))
    print(f"[完成] 时间戳 {num-pending:,} 条，其中带风险提示 {risks:,} 条。另存待复核 {pending:,} 条。见 {dest}",
          flush=True)
    return result
