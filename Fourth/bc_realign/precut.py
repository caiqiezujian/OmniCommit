"""Use whole-dialogue Qwen cuts as alignment targets, never as estimated times."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from itertools import groupby, islice
import json
import math

from bc_realign import partition, records, resegment_text
from bc_realign.resegment import chunks, new_dir
from bc_realign.run import dump, fingerprint, load, sha
from fourth_asr.timestamped_source import parse_record


def _checked_segments(row, item):
    """Recompute attribution and verify *every* cut against the original row."""
    job, mapping = resegment_text.build(row)
    if any(item[k] != v for k, v in mapping.items()):
        raise ValueError("正文、音频、原标注索引或归属不匹配")
    cuts = [[] for _ in mapping["blocks"]]
    for segment in item["segments"]:
        i = segment["block"]
        if type(i) is not int or not 0 <= i < len(cuts):
            raise ValueError("切分块编号错误")
        cuts[i].append(segment["end"] - mapping["blocks"][i]["start"])
    projected = resegment_text.project(job, mapping, cuts)
    if projected["segments"] != [
            {k: v for k, v in s.items() if k != "flags"} for s in item["segments"]]:
        raise ValueError("新短语与原文切点、顺序或归属不匹配")
    return projected


def _interval(stamp):
    a, b = stamp.get("start_ms"), stamp.get("end_ms")
    if (all(type(n) in (int, float) and math.isfinite(n) for n in (a, b))
            and 0 <= round(a) < round(b)):
        return round(a), round(b)


def _targets(row, data):
    """Overlapping old spans locate a search window only. A reading is atomic."""
    keys, readings = [], {}
    text = data["text"]
    for parent in data["source_units"]:
        old = row["timestamps"][parent["position"]]
        window = _interval(old)
        leaves = parent.get("spans") or [parent]
        for ref, stamp in zip(leaves, old.get("spans") or [old]):
            if text[ref["start"]:ref["end"]].strip():
                keys.append((ref["start"], ref["end"], _interval(stamp) or window))
        for ref in [parent, *leaves]:
            value = ref.get("alignment_text")
            if isinstance(value, str) and value.strip():
                readings[ref["start"], ref["end"]] = value

    first = 0
    for segment in data["segments"]:
        lo, hi = segment["start"], segment["end"]
        while first < len(keys) and keys[first][1] <= lo:
            first += 1
        windows = []
        for i in range(first, len(keys)):
            a, b, window = keys[i]
            if a >= hi:
                break
            if text[max(lo, a):min(hi, b)].strip():
                windows.append(window)
        unit = dict(text=segment["text"], language=segment["language"], block=segment["block"],
                    speaker=segment["speaker"])
        if windows and all(windows):
            unit["search_ms"] = [min(w[0] for w in windows), max(w[1] for w in windows)]
        # Never split a spoken numeral by the character offsets of its written form.
        if (lo, hi) in readings:
            unit["alignment_text"] = readings[lo, hi]
        yield unit


def _convert(raw, entry, number, line, grade, pos):
    item = json.loads(line)
    normalized = raw.removeprefix(b"\xef\xbb\xbf").rstrip(b"\r\n") + b"\n"
    if not raw or item["merged_line"] != number or sha(normalized) != item["source_sha256"]:
        raise ValueError("与原始 merged 行号或摘要不匹配")
    for field in ("grade", "grade_line", "line", "original_line"):
        if item.get(field) is not None and item[field] != entry[field]:
            raise ValueError(f"{field} 与路径映射不一致")
    row = json.loads(raw)
    partition.verify_map(row, entry)
    result = dict(source_sha256=sha(raw), merged_line=number, grade=grade, grade_line=pos)
    if item["ok"] is False and item["stage"] in ("source", "model"):
        result.update(issue="invalid_source" if item["stage"] == "source" else "semantic_failed",
                      detail=item["error"])
    elif item["ok"] is True:
        data = _checked_segments(row, item)
        result.update(audio=data["audio"], units=list(_targets(row, data)))
    else:
        raise ValueError("切分状态无效")
    return result


def _batch(rows):
    out = []
    for grade, pos, raw, entry, number, line in rows:
        try:
            job = _convert(raw, entry, number, line, grade, pos)
            out.append((grade, dump(job), "issue" in job))
        except partition.abc.audit.BAD_ROW as exc:
            raise ValueError(f"切分第 {number} 行与 {grade} 第 {pos} 行无法关联，{exc}") from exc
    return out


def _pairs(prepared, summary, segmented, report):
    with ExitStack() as stack:
        readers = {g: stack.enter_context((prepared / f"{g}.jsonl").open("rb")) for g in "BC"}
        stream = stack.enter_context(segmented.open("rb"))
        source = partition.source_order(prepared, summary, readers)
        if report["partial"]:
            source = islice(source, report["rows"])
        for n, (grade, pos, _, raw, entry) in enumerate(source, 1):
            linked = stream.readline()
            if not linked or entry is None:
                raise ValueError(f"缺少切分或路径映射第 {n} 行")
            yield grade, pos, raw, entry, n, linked
        if stream.readline():
            raise ValueError("切分结果存在多余行")


def prepare(prepared, summary, segmented, work, workers):
    """Stream the interleaved results back into B/C, keeping failed slots for publish."""
    segmented = segmented.resolve()
    report_path = segmented.with_name("summary.json")
    report = load(report_path)
    if type(report["partial"]) is not bool or report["rows"] != report["ok"] + report["failed"]:
        raise ValueError("切分汇总无效")
    root = work / "phrases"
    paths = [prepared / name for name in ("B.jsonl", "C.jsonl", "audio_map.jsonl", "summary.json")]
    paths.extend([segmented, report_path])
    inputs = list(map(fingerprint, paths))
    meta = root / "index.json"
    if root.exists():
        saved = load(meta)
        if saved["inputs"] != inputs or saved["outputs"] != [fingerprint(root / f"{g}.jsonl")[1:] for g in "BC"]:
            raise ValueError("切分输入或分组文件已改变，请换新工作目录")
        print("[断点] 已核对的 Qwen 切点可复用", flush=True)
    else:
        print(f"[关联] {report['rows']:,} 条切分，{workers} 个进程核对原文和归属", flush=True)
        with new_dir(root) as stage:
            counts = Counter()
            with ExitStack() as stack:
                writers = {g: stack.enter_context((stage / f"{g}.jsonl").open("wb")) for g in "BC"}
                tasks = chunks(_pairs(prepared, summary, segmented, report))
                for batch in partition.abc.audit.parallel(_batch, tasks, workers):
                    for grade, raw, failed in batch:
                        writers[grade].write(raw)
                        counts["rows"] += 1
                        counts["failed"] += failed
                    if counts["rows"] % 10000 < len(batch):
                        print(f"[关联] {counts['rows']:,}/{report['rows']:,}", flush=True)
            if any(counts[k] != report[k] for k in ("rows", "failed")):
                raise ValueError("切分行数或失败数与 summary.json 不符")
            if inputs != list(map(fingerprint, paths)):
                raise ValueError("关联切分时输入发生变化")
            outputs = [fingerprint(stage / f"{g}.jsonl")[1:] for g in "BC"]
            (stage / "index.json").write_bytes(dump(dict(inputs=inputs, outputs=outputs)))
    return root, report["partial"], [*inputs, fingerprint(meta)]


def acoustic_units(job, duration, *, native=False):
    """Old intervals constrain search only. No proportional timing or old word boundaries."""
    units = []
    for item in job["units"]:
        a, b = item.get("search_ms", (0, 0))
        if not 0 <= a < b <= duration + 1:
            if not native and (job["units"][-1]["block"] != 0 or duration > 90000):
                raise ValueError("缺少可靠的分语种、说话人搜索范围")
            a, b = 0, duration
        units.append(dict(item, lang=records.normalized_language(item["language"]) or item["language"],
                          start_ms=a, end_ms=min(b, duration)))
    return units


def resolved_units(job, evidence):
    """Fallback may replace cuts inside a block, never its text or attribution."""
    units = job.get("units", [])
    if "resolved_units" not in evidence:
        return units
    def owners(items):
        for key, group in groupby(items, key=lambda u: (u["block"], u["language"], u["speaker"])):
            yield key, "".join(u["text"] for u in group)
    replacement = evidence["resolved_units"]
    if not evidence.get("switch_check") or list(owners(units)) != list(owners(replacement)):
        raise ValueError("局部回退改变了正文或说话人、语种归属")
    return replacement


def timestamps(job, evidence, *, annotated):
    """One parent and child per timed phrase, respecting documented cross-speaker overlaps."""
    words, units = evidence["words"], resolved_units(job, evidence)
    if not units or len(words) != len(units):
        raise ValueError("声学结果与新短语数量不同")
    backends = [run["backend"] for run in evidence["runs"] for _ in range(run["unit_count"])]
    if len(backends) != len(units):
        raise ValueError("新短语与声学窗口数量不一致")
    overlap = set(evidence.get("switch_check", {}).get("overlap_starts", []))
    times, previous, last_start = [], 0, 0
    for i, (unit, group) in enumerate(zip(units, words), 1):
        body, lang, speaker = unit["text"], unit["language"], unit["speaker"]
        if not group or "".join(w["text"] for w in group) != body:
            raise ValueError(f"第 {i} 片字词未覆盖原文")
        for j, word in enumerate(group):
            left, right = word["start_ms"], word["end_ms"]
            old = backends[i-1] in ("original_span", "original_segment") and "switch_check" in evidence
            types = (int, float) if old else (int,)
            bound = evidence.get("recording_ms", evidence["duration_ms"]) if old else evidence["duration_ms"]
            simultaneous = (not j and i > 1 and i in overlap and units[i-2]["speaker"] != speaker)
            if (type(left) not in types or type(right) not in types
                    or not (last_start if simultaneous else previous) <= left < right <= bound):
                raise ValueError(f"第 {i} 片声学时间无效")
            last_start, previous = left, right
        start, end = group[0]["start_ms"], group[-1]["end_ms"]
        marked = f"<{lang}><{speaker}>{body}" if annotated else body
        span = dict(text=marked, text_plain=body, language=lang, speaker=speaker,
                    start_ms=start, end_ms=end)
        if "alignment_text" in unit:
            span["alignment_text"] = unit["alignment_text"]
        times.append(dict(span, index=i, source_text=marked, languages=[lang], speakers=[speaker],
                          backend=backends[i-1], spans=[span]))
    return times


def rebuild(row, job, evidence):
    annotated = "messages" in row
    times = timestamps(job, evidence, annotated=annotated)
    updated = dict(row, timestamps=times)
    if annotated:
        annotation = dict(error=None, segments=[dict(source_text=t["source_text"]) for t in times])
        updated["output"] = (json.dumps(annotation, ensure_ascii=False)
                             if isinstance(row.get("output"), str) else annotation)
        parse_record(updated, evidence["duration_ms"], release_on="timed-span")
    return updated
