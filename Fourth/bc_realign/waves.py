"""Link each frozen decision to its clean audio. Reassemble both waves in B/C order."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import csv
from heapq import merge
import json
from pathlib import Path

from bc_realign import handoff, partition, precut, resegment as pipe, run
from bc_realign.run import dump, fingerprint, load, sha


def _overlaps(path):
    """The folder filter index uses physical pre-mix lines, including skipped blanks."""
    if not path:
        return
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not {"original_line", "line", "grade", "grade_line"}.issubset(reader.fieldnames or []):
            raise ValueError("Overlap 索引须提供 original_line、line、grade、grade_line 四列")
        previous = 0
        for item in reader:
            key = int(item["original_line"])
            if key <= previous or item["grade"] not in "BC" or len(item["grade"]) != 1:
                raise ValueError("Overlap B/C 索引有重复、错序或非 B/C 行")
            previous = key
            yield key, int(item["line"]), item["grade"], int(item["grade_line"])


def _suspected(row):
    """Metadata clues only. A clip overlap need not be simultaneous speech."""
    source = row.get("synthesis")
    clips = source.get("clips") if isinstance(source, dict) else None
    ranges = sorted((c["start_frame"], c["end_frame"]) for c in clips if isinstance(c, dict)
                    and all(type(c.get(k)) is int for k in ("start_frame", "end_frame"))
                    and 0 <= c["start_frame"] < c["end_frame"]) if isinstance(clips, list) else []
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        return True
    last = {}
    for parent in row.get("timestamps") or []:
        for stamp in parent.get("spans") or [parent]:
            speaker = stamp.get("speaker") or parent.get("speaker")
            interval = precut._interval(stamp)
            if speaker and interval:
                if any(end > interval[0] for who, end in last.items() if who != speaker):
                    return True
                last[speaker] = interval[1]
    return False


def _pairs(prepared, summary, snapshot, info, other, overlap):
    with ExitStack() as stack:
        readers = {g: stack.enter_context((prepared / f"{g}.jsonl").open("rb")) for g in "BC"}
        source = partition.source_order(prepared, summary, readers)
        rows = handoff.decisions(snapshot, info, other)
        hits = _overlaps(overlap)
        hit = next(hits, None)
        for n, (src, slot) in enumerate(zip(source, rows, strict=True), 1):
            grade, pos, line, raw, entry = src
            if entry is None or not raw:
                raise ValueError(f"第 {n} 行缺少原文或音频映射")
            matched = hit is not None and hit[0] == entry["original_line"]
            if hit and hit[0] <= entry["original_line"]:
                if not matched or hit[1:] != (line, grade, pos):
                    raise ValueError(f"Overlap 索引与音频映射不符，第 {n} 行")
                hit = next(hits, None)
            if slot is not None:
                yield raw, entry, slot, matched
        if hit is not None:
            raise ValueError("Overlap 索引有未匹配行")


def _compile(batch):
    out = []
    for raw, entry, (meta, job_hash, answer), matched in batch:
        n = meta["merged_line"]
        normalized = raw.removeprefix(b"\xef\xbb\xbf").rstrip(b"\r\n") + b"\n"
        if (sha(normalized) != meta["source_sha256"]
                or any(meta.get(k) is not None and meta[k] != entry[k]
                       for k in ("grade", "grade_line", "line", "original_line"))):
            raise ValueError(f"第 {n} 行与原始切分输入或干声音频映射不一致")
        row = json.loads(raw)
        partition.verify_map(row, entry)
        grade = entry["grade"]
        job = dict(merged_line=n, grade=grade, grade_line=entry["grade_line"],
                   source_sha256=sha(raw), original_line=entry["original_line"], overlap=matched,
                   audio=entry["clean_audio"])
        if "cuts" in answer:
            task, mapping = pipe.text.build(row)
            if sha(dump(task)) != job_hash:
                raise ValueError(f"切分正文、术语或边界与第 {n} 行不一致")
            data = pipe.text.project(task, mapping, answer["cuts"])
            if job["audio"] != data["audio"]:
                raise ValueError(f"第 {n} 行对应了不同的音频路径")
            job.update(units=list(precut._targets(row, data)), suspected_overlap=_suspected(row))
        else:
            job.update(issue="invalid_source" if answer.get("source_error") else "semantic_failed",
                       detail=answer["error"])
        out.append((grade, dump(job), "issue" in job))
    return out


def prepare(prepared, snapshot, root, workers, overlap=None, other=None):
    """Compile just one wave. Never make up WAIT labels or fill time slots with old times."""
    info = handoff.snapshot_info(snapshot)
    summary = load(prepared / "summary.json")
    if not summary.get("audio_map_sha256") or sum(summary["counts"].get(g, 0) for g in "BC") != info["rows"]:
        raise ValueError("干声 B/C 目录与全量快照行数不符或缺少音频映射")
    paths = [prepared / name for name in ("B.jsonl", "C.jsonl", "audio_map.jsonl", "summary.json")]
    paths.append(snapshot / "summary.json")
    if overlap:
        paths.append(overlap)
    expected = info["rows"] - info["remaining"]
    if other is not None:
        expected = info["remaining"]
        child, _ = handoff.returned_info(snapshot, info, other)
        paths.extend([other / name for name in ("manifest.json", "inference.json", "verified.json", "packed.json")])
        paths.extend(other / "answers" / p["name"] for p in child["parts"])
    inputs = list(map(fingerprint, paths))
    if root.exists():
        index = load(root / "index.json")
        if (index["inputs"] != inputs or index["rows"] != expected
                or index["outputs"] != [fingerprint(root / f"{g}.jsonl")[1:] for g in "BC"]):
            raise ValueError(f"分批输入或输出已改变，请核对 {root}")
        print(f"[断点] 已核对的短语直接复用，共 {expected:,} 行", flush=True)
        return index
    print(f"[关联] 当前批次 {expected:,} 行，{workers} 个进程核对切点、语言、说话人和路径", flush=True)
    counts = Counter(rows=0, failed=0, B=0, C=0)
    with pipe.new_dir(root) as stage:
        with ExitStack() as stack:
            writers = {g: stack.enter_context((stage / f"{g}.jsonl").open("wb")) for g in "BC"}
            tasks = pipe.chunks(_pairs(prepared, summary, snapshot, info, other, overlap))
            for group in partition.abc.audit.parallel(_compile, tasks, workers):
                for grade, raw, failed in group:
                    writers[grade].write(raw)
                    counts[grade] += 1
                    counts["rows"] += 1
                    counts["failed"] += failed
                if counts["rows"] % 10000 < len(group):
                    print(f"[关联] {counts['rows']:,}/{expected:,}", flush=True)
        if counts["rows"] != expected or inputs != list(map(fingerprint, paths)):
            raise ValueError("关联期间输入发生变化或行数不符")
        if other is None and expected - counts["failed"] != info["counts"]["ready"]:
            raise ValueError("已通过切分的首批行数不符")
        outputs = [fingerprint(stage / f"{g}.jsonl")[1:] for g in "BC"]
        index = dict(inputs=inputs, outputs=outputs, overlap_index=bool(overlap), **counts)
        (stage / "index.json").write_bytes(dump(index))
    return index


def _grade_stream(work, plan, grade):
    last = 0
    with (Path(plan["phrases"]) / f"{grade}.jsonl").open("rb") as src:
        for part in plan["parts"]:
            if part["grade"] != grade:
                continue
            if src.tell() != part["start"]:
                raise ValueError("分批输入分片错序")
            with (work / "align" / (part["name"] + ".jsonl")).open("rb") as evidence:
                while src.tell() < part["end"]:
                    raw, ev = src.readline(), evidence.readline()
                    if not raw or not ev.endswith(b"\n") or src.tell() > part["end"]:
                        raise ValueError(f"{part['name']} 声学断点不完整")
                    job = json.loads(raw)
                    pos = job["grade_line"]
                    if job["grade"] != grade or pos <= last:
                        raise ValueError("分批行号重复或错序")
                    last = pos
                    yield pos, ev, raw
                if evidence.readline():
                    raise ValueError(f"{part['name']} 声学断点有额外行")
        if src.readline():
            raise ValueError("分片未覆盖全文件")


def joined_batches(prepared, phases, counts):
    """Bounded, monotone two-way merge. finish_batch checks both links in the hash chain."""
    for grade in "BC":
        streams = [_grade_stream(work, plan, grade) for work, plan in phases]
        batch, size, total = [], 0, 0
        with (prepared / f"{grade}.jsonl").open("rb") as source:
            for pos, ev, job in merge(*streams, key=lambda x: x[0]):
                total += 1
                original = source.readline()
                if pos != total or not original:
                    raise ValueError(f"{grade} 第 {total} 行重复、缺失或错序")
                batch.append((grade, pos, original, ev, job, True))
                size += len(original) + len(ev) + len(job)
                if size >= 1 << 20:
                    yield (batch,)
                    batch, size = [], 0
            if source.readline() or total != counts.get(grade, 0):
                raise ValueError(f"{grade} 合计行数与全量清单不一致")
        if batch:
            yield (batch,)


def final_plan(prepared, phases):
    summary = load(prepared / "summary.json")
    sources, waves = [], {}
    policies = {plan["alignment_policy"] for _, plan in phases}
    if len(policies) != 1:
        raise ValueError("两批标注策略不一致")
    for work, plan in phases:
        run.check_inputs(plan)
        sources.extend(plan["sources"])
        sources.append(fingerprint(work / "plan.json"))
        sources.extend(fingerprint(work / "align" / (p["name"] + ".jsonl")) for p in plan["parts"])
        waves[work.name] = sha(dump(plan))
    return dict(version=run.VERSION, alignment_policy=policies.pop(), waves=waves,
                sources=sources, partial=False, counts=summary["counts"],
                audio_map_sha256=summary["audio_map_sha256"],
                multilingual_global=phases[0][1]["multilingual_global"])
