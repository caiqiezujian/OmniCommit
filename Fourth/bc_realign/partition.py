#!/usr/bin/env python3
"""合并 B、C，按正文而非时长筛选语义切分候选。只读清单，不加载模型。"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

FOURTH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FOURTH), str(FOURTH / "Data-Scripts")]
import classify_timestamps_abc as abc
import restore_bc_audio as mapping
from bc_realign import text_screen
from bc_realign.run import VERSION, dump, fingerprint, load, sha


def source_order(root, summary, readers):
    """Read the existing provenance stream. A lines count towards the source index only."""
    table, tsv = root / mapping.MAP, root / "index.tsv"
    counts = Counter()
    if summary.get("audio_map_sha256") and not table.is_file():
        raise ValueError("路径恢复目录缺少 audio_map.jsonl")
    if table.is_file():
        if not summary.get("audio_map_sha256"):
            raise ValueError("路径恢复目录缺少配套的 summary.json 或音频映射校验值")
        digest = hashlib.sha256()
        last = 0
        with table.open("rb") as stream:
            for item in stream:
                digest.update(item)
                entry = json.loads(item)
                grade, line = entry["grade"], entry["line"]
                if grade not in ("B", "C") or type(line) is not int or line <= last:
                    raise ValueError("audio_map.jsonl 等级或原行号错序")
                last = line
                counts[grade] += 1
                if entry["grade_line"] != counts[grade]:
                    raise ValueError(f"audio_map.jsonl 组内行号错误，预期 {grade} 第 {counts[grade]} 行")
                yield grade, counts[grade], line, readers[grade].readline(), entry
        if digest.hexdigest() != summary.get("audio_map_sha256"):
            raise ValueError("audio_map.jsonl 与 prepare 的 summary.json 校验值不符")
    elif tsv.is_file():
        with tsv.open(encoding="utf-8-sig") as stream:
            if stream.readline().rstrip("\r\n") != "line\tgrade\tgrade_line\treasons":
                raise ValueError("ABC index.tsv 表头不符")
            for line, record in enumerate(stream, 1):
                parts = record.split("\t", 3)
                if len(parts) != 4 or parts[0] != str(line) or parts[1] not in ("A", "B", "C"):
                    raise ValueError(f"ABC index.tsv 第 {line} 条缺失或错序")
                grade = parts[1]
                counts[grade] += 1
                if parts[2] != str(counts[grade]):
                    raise ValueError(f"ABC index.tsv 第 {line} 条组内行号错误")
                if grade != "A":
                    yield grade, counts[grade], line, readers[grade].readline(), None
    else:
        if summary.get("labels"):
            raise ValueError("分组目录缺少配套的 audio_map.jsonl 或 index.tsv")
        for grade in "BC":
            for raw in readers[grade]:
                counts[grade] += 1
                yield grade, counts[grade], None, raw, None

    for grade in "BC":
        if readers[grade].readline() or (summary.get("counts") is not None
                                        and counts[grade] != summary["counts"].get(grade, 0)):
            raise ValueError(f"{grade}.jsonl 与分级或路径映射行数不符")


def aligned_stream(work, plan, grade):
    """Read completed align shards in source order, independently for each grade."""
    end = 0
    for part in plan["parts"]:
        if part["grade"] != grade:
            continue
        if part["start"] != end or part["end"] <= end:
            raise ValueError(f"{grade} 对齐分片顺序或范围异常")
        end = part["end"]
        with (work / "align" / (part["name"] + ".jsonl")).open("rb") as stream:
            yield from stream


def batches(root, summary, work, plan, pending):
    with ExitStack() as stack:
        readers = {g: stack.enter_context((root / f"{g}.jsonl").open("rb")) for g in "BC"}
        refs = {g: aligned_stream(work, plan, g) for g in "BC"} if work else {}
        size, batch, originals = 0, [], []
        for grade, pos, line, raw, entry in source_order(root, summary, readers):
            if not raw:
                raise ValueError(f"{grade}.jsonl 缺第 {pos} 行")
            aligned = next(refs[grade], None) if work else b""
            if work and not aligned:
                raise ValueError(f"缺少 {grade} 第 {pos} 行对齐结果")
            batch.append((grade, pos, line, entry, raw, aligned))
            originals.append(raw.removeprefix(b"\xef\xbb\xbf").rstrip(b"\r\n") + b"\n")
            size += len(raw) + len(aligned)
            if size >= 1024 * 1024:
                pending.append(originals)
                yield (batch,)
                size, batch, originals = 0, [], []
        if batch:
            pending.append(originals)
            yield (batch,)
        for grade, iterator in refs.items():
            if next(iterator, None) is not None:
                raise ValueError(f"{grade} 对齐结果有多余行")


def verify_map(row, entry):
    if entry is None:
        return
    marker = row.get(mapping.MARKER)
    if mapping.audio(row) != entry["clean_audio"]:
        raise ValueError("重标音频路径与备份不同")
    if entry["background_audio"] is None:
        if marker is not None:
            raise ValueError("未混音行含意外的混音标记")
    elif (not isinstance(marker, dict) or marker.get("original_line") != entry["original_line"]
          or marker.get("background_audio") != entry["background_audio"]):
        raise ValueError("混音标记与备份不符，不能可靠换回")


def read_phrases(row):
    """Retain the ABC text and attribution checks even if old time coordinates are broken."""
    if "messages" not in row and "output" not in row:
        # The simplified ABC reader strips markup. Guard against losing an internal
        # speaker/language transition before using that text for grouping.
        for parent in row["timestamps"]:
            for leaf in parent.get("spans") or [parent]:
                for key, pattern in (("language", abc.LANG_TAG), ("speaker", abc.SPEAKER_TAG)):
                    values = set(leaf.get(key + "s") or [])
                    if leaf.get(key):
                        values.add(leaf[key])
                    for k in ("text", "source_text", "text_plain"):
                        if leaf.get(k) and "<" in leaf[k]:
                            values.update(pattern.findall(leaf[k]))
                    if len(values) > 1:
                        raise ValueError(f"multiple {key} values without separate spans")
    try:
        return list(abc.read_units(row)), None
    except abc.audit.BAD_ROW as error:
        timing_issue = str(error)[:240] or "invalid_timing"
    # The ABC reader also checks parent/spans, reference copies and speaker tags.
    # A single dummy interval lets just those checks run. Never export these times.
    stamps = []
    for source in row["timestamps"]:
        parent = dict(source, start_ms=0, end_ms=1)
        if source.get("spans") is not None:
            if not isinstance(source["spans"], list):
                raise ValueError("invalid spans")
            parent["spans"] = [dict(child, start_ms=0, end_ms=1) for child in source["spans"]]
        stamps.append(parent)
    view = dict(row, timestamps=stamps)
    view.pop("duration_ms", None)
    view.pop("duration_s", None)
    return list(abc.read_units(view)), timing_issue


def inspect_text(row, aligned):
    if not (mapping.audio(row) or "").strip():
        raise ValueError("missing audio path")
    if not row.get("timestamps"):
        raise ValueError("missing timestamps")
    units, timing_issue = read_phrases(row)
    if not units:
        raise ValueError("empty annotation")
    if aligned and len(units) != len(aligned["words"]):
        raise ValueError("aligned unit count mismatch")
    previous = 0
    phrases = []
    for i, (start, end, parts, origin) in enumerate(units):
        if len(parts) != 1:
            raise ValueError(f"unit {i+1} has multiple languages or speakers without separate spans")
        lang, speaker, text = parts[0]
        if not isinstance(lang, str) or not isinstance(speaker, str):
            raise ValueError(f"unit {i+1} has invalid language or speaker")
        text = abc.audit.TAG.sub("", text)
        if not text.strip():
            raise ValueError(f"unit {i+1} has empty text")
        if timing_issue:
            start = end = None
        if aligned:
            words = aligned["words"][i]
            if not words or "".join(w["text"] for w in words) != text:
                raise ValueError(f"unit {i+1} aligned text mismatch")
            for word in words:
                a, b = word["start_ms"], word["end_ms"]
                if (type(a) is not int or type(b) is not int
                        or not previous <= a < b <= aligned["duration_ms"]):
                    raise ValueError(f"unit {i+1} invalid word interval")
                previous = b
            start, end = words[0]["start_ms"], words[-1]["end_ms"]
        phrases.append(dict(unit=i+1, origin=origin, language=lang, speaker=speaker, text=text,
                            start_ms=start, end_ms=end,
                            duration_ms=None if end is None else round(end - start, 6)))
    targets, groups = text_screen.screen(phrases, row)
    return targets, groups, timing_issue


def inspect_batch(batch):
    items = []
    for grade, pos, line, entry, raw, result in batch:
        try:
            row = json.loads(raw, parse_constant=abc.bad_constant)
            if not isinstance(row, dict):
                raise ValueError("需要 JSON 对象")
            verify_map(row, entry)
            aligned = json.loads(result) if result else None
            if result and (not isinstance(aligned, dict) or aligned.get("source_sha256") != sha(raw)):
                raise ValueError("align 结果与 B/C 源行校验值不同")
        except abc.audit.BAD_ROW as exc:
            raise ValueError(f"{grade} 第 {pos} 行无法安全关联，{exc}") from exc

        issues, targets, groups, timing_issue = [], [], [], None
        if aligned and aligned["issues"]:
            issues = aligned["issues"]
        elif "_abc_error" in row:
            issues = [str(row["_abc_error"])[:240]]
        else:
            try:
                targets, groups, timing_issue = inspect_text(row, aligned)
            except abc.audit.BAD_ROW as exc:
                issues = [str(exc)[:240] or "invalid_annotation"]
        items.append(dict(grade=grade, grade_line=pos, line=line,
                          original_line=entry["original_line"] if entry else None,
                          review_only=bool(issues), issues=issues, timing_issue=timing_issue,
                          targets=targets, groups=groups))
    return items


def snapshot(root, work, plan):
    paths = [root / name for name in ("B.jsonl", "C.jsonl")]
    paths.extend(root / name for name in (mapping.MAP, "index.tsv", "summary.json") if (root / name).exists())
    if work:
        paths.append(work / "plan.json")
        for part in plan["parts"]:
            if part["grade"] not in ("B", "C") or not re.fullmatch(part["grade"] + r"-\d+", part["name"]):
                raise ValueError("对齐计划分片名不正确")
            paths.append(work / "align" / (part["name"] + ".jsonl"))
    return [fingerprint(p) for p in paths]


def write_partition(root, stage, summary, workers, work, plan):
    def counters():
        return Counter(rows=0, need_split=0, no_split=0, review_only=0, timing_issue_rows=0,
                       candidate_rows=0, target_units=0, target_groups=0)

    pending = deque()
    totals = counters()
    grades = {grade: counters() for grade in "BC"}
    reasons, row_reasons, languages, samples = Counter(), Counter(), Counter(), Counter()
    with ExitStack() as stack:
        files = {name: stack.enter_context((stage / (name + ".jsonl")).open("wb"))
                 for name in ("merged", "need_split", "no_split", "index", "review", "examples")}
        tasks = batches(root, summary, work, plan, pending)
        for items in abc.audit.parallel(inspect_batch, tasks, workers):
            raw_rows = pending.popleft()
            if len(raw_rows) != len(items):
                raise ValueError("分批结果缺行")
            for raw, item in zip(raw_rows, items):
                targets, review = item["targets"], item["review_only"]
                bucket = "need_split" if targets or review else "no_split"
                for counter in (totals, grades[item["grade"]]):
                    counter["rows"] += 1
                    counter[bucket] += 1
                    counter["review_only"] += review
                    counter["timing_issue_rows"] += item["timing_issue"] is not None
                    if targets:
                        counter["candidate_rows"] += 1
                        counter["target_units"] += len(targets)
                        counter["target_groups"] += len(item["groups"])
                matches = sorted({r for t in targets for r in t["reasons"]})
                row_reasons.update(matches)
                for target in targets:
                    reasons.update(target["reasons"])
                    languages[target["language"] or "unknown"] += 1
                item.update(merged_line=totals["rows"], bucket=bucket, bucket_line=totals[bucket])
                files["merged"].write(raw)
                files[bucket].write(raw)
                encoded = dump(item)
                files["index"].write(encoded)
                if review:
                    files["review"].write(encoded)
                for reason in matches:
                    if samples[reason] >= 5:
                        continue
                    sample = next(t for t in targets if reason in t["reasons"])
                    members = [t for t in targets if t["group"] == sample["group"]]
                    files["examples"].write(dump(dict(
                        reason=reason, merged_line=item["merged_line"], grade=item["grade"],
                        grade_line=item["grade_line"], language=sample["language"],
                        group=item["groups"][sample["group"]-1],
                        fragments=[t["text"][:100] for t in members[:12]])))
                    samples[reason] += 1
                if totals["rows"] % 50000 == 0:
                    print(f"[进度] {totals['rows']:,} 行，候选 {totals['candidate_rows']:,}，"
                          f"仅复核 {totals['review_only']:,}，无需重切 {totals['no_split']:,}", flush=True)
    if not totals["rows"]:
        raise ValueError("B、C 均为空")
    if (pending or totals["rows"] != totals["need_split"] + totals["no_split"]
            or totals["need_split"] != totals["candidate_rows"] + totals["review_only"]):
        raise ValueError("分流数量不一致")
    return dict(totals, by_grade=grades, row_reasons=row_reasons,
                unit_reasons=reasons, target_languages=languages)


def run(root, output, workers=32, work=None):
    root, output = root.resolve(), output.absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"输出目录已存在，换一个新目录 {output}")
    if not 1 <= workers <= 32:
        raise ValueError("--workers 取 1 至 32")
    summary = load(root / "summary.json") if (root / "summary.json").is_file() else {}
    plan = {}
    if work:
        work = work.resolve()
        plan = load(work / "plan.json")
        if (plan.get("version") != VERSION or plan.get("partial") is not False
                or not summary.get("audio_map_sha256")
                or plan.get("audio_map_sha256") != summary["audio_map_sha256"]
                or plan.get("counts") != summary.get("counts")):
            raise ValueError("需提供与输入清单匹配的完整 align 工作目录，不可使用试跑分片")
    before = snapshot(root, work, plan)
    order = ("audio_map.jsonl" if (root / mapping.MAP).is_file() else
             "index.tsv" if (root / "index.tsv").is_file() else "B_then_C")
    print(f"[开始] {root}，顺序 {order}，{workers} 个 CPU 进程，"
          "按正文长度、内部标点和跨片段断词筛选，不按时长筛选，不加载模型", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".bc_partition_") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        report = write_partition(root, stage, summary, workers, work, plan)
        if before != snapshot(root, work, plan):
            raise ValueError("运行期间输入文件变化，请使用同一版本重新执行")
        report.update(input=str(root), workers=workers, order=order,
                      selection="text_v2", length_limits=text_screen.LIMITS,
                      audio_map_sha256=summary.get("audio_map_sha256"),
                      timing_source="aligned_words" if work else "timestamps",
                      aligned_work=str(work) if work else None)
        (stage / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
        if output.exists():
            raise ValueError(f"输出目录已存在 {output}")
        stage.rename(output)
    print(f"[完成] 合并 {report['rows']:,} 行，需处理 {report['need_split']:,} 行"
          f"（其中候选 {report['candidate_rows']:,}，仅复核 {report['review_only']:,}），"
          f"无需重切 {report['no_split']:,} 行，目标片段 {report['target_units']:,} 个\n[输出] {output}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="恢复路径后的 timestamp_bc_clean 目录，也可传 ABC 分级目录")
    parser.add_argument("output_dir", type=Path, help="新建的输出目录")
    parser.add_argument("--workers", type=int, default=32, help="CPU 进程数，默认 32")
    parser.add_argument("--aligned-work", type=Path, help="可选，核对已有完整 align 结果，时长不参与切分判断")
    args = parser.parse_args()
    try:
        run(args.input_dir, args.output_dir, args.workers, args.aligned_work)
    except (*abc.audit.BAD_ROW, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
