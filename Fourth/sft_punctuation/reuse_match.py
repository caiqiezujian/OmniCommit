"""Validate the old review and match attributed switch contexts without editing them."""

from __future__ import annotations

import hashlib
import sqlite3
from collections import Counter
from contextlib import closing

import artifacts
import orjson
from switch_rules import LABELS, MARKER, comma

OLD_FILES = (
    "plan.json",
    "summary.json",
    "candidates.jsonl",
    "decisions.jsonl",
    "failed.jsonl",
)
REASONS = {
    "audio_not_found": "旧候选中找不到相同完整音频路径",
    "context_changed": "正文、语种或说话人上下文变化",
    "boundary_changed": "切换点、语种方向或原句号不符",
    "trim_context_changed": "去尾后切点相邻段不完整或无法核实原文前缀",
    "ambiguous": "同一音频存在冲突的旧判断或替换方案",
    "old_failed": "旧推理失败，原流程回退为保留",
    "uncertain": "旧模型明确返回 UNCERTAIN",
}


def _same(point, edit):
    return all(
        edit.get(k) == point[k]
        for k in ("id", "run", "offset", "from", "to", "original")
    )


def _failures(work):
    failed = {}
    with (work / "failed.jsonl").open("rb") as f:
        for row in map(orjson.loads, f):
            line = row["source_line"]
            if line in failed or "error" not in row:
                raise ValueError(f"旧失败清单在原第 {line} 行重复或缺少失败原因")
            failed[line] = row
    return failed


def _validated(work, plan, summary):
    """Verify old line numbers and hashes within the old snapshot only."""
    failed = _failures(work)
    digest = hashlib.sha256()
    counts = Counter()
    previous = rows = size = 0
    with (work / "decisions.jsonl").open("rb") as decisions:
        for job in plan["jobs"]:
            candidates = artifacts.read_candidates(work, job)
            if job["offset"] != size or job["count"] != len(candidates):
                raise ValueError("旧候选批次不连续或数量不符")
            size += job["size"]
            for item in candidates:
                raw = decisions.readline()
                digest.update(raw)
                row = orjson.loads(raw)
                line = item["source_line"]
                if not previous < line <= plan["counts"]["rows"] or any(
                    item[k] != row[k] for k in ("source_line", "source_audio", "sha256")
                ):
                    raise ValueError(f"旧候选与决策在原第 {line} 行错位")
                previous = line
                failure = failed.pop(line, None)
                if failure:
                    if any(failure.get(k) != v for k, v in item.items()):
                        raise ValueError(f"旧失败记录与候选在原第 {line} 行不符")
                    counts["failed_rows"] += 1
                edits = row["boundaries"]
                if not edits or len(item["boundaries"]) != len(edits):
                    raise ValueError(f"旧决策在原第 {line} 行缺少切换点")
                for point, edit in zip(item["boundaries"], edits, strict=True):
                    label, mark = edit["decision"], edit["replacement"]
                    valid = (
                        ("", comma(point["from"]))
                        if label == "INCOMPLETE"
                        else (point["original"],)
                    )
                    if (
                        not _same(point, edit)
                        or label not in LABELS
                        or mark not in valid
                        or (failure and label != "UNCERTAIN")
                    ):
                        raise ValueError(f"旧切换点或判断在原第 {line} 行不符")
                    counts[label] += 1
                    counts[
                        "kept"
                        if mark == point["original"]
                        else "to_comma"
                        if mark
                        else "removed"
                    ] += 1
                yield (
                    item["source_audio"],
                    line,
                    item["text"],
                    orjson.dumps(edits),
                    bool(failure),
                )
                rows += 1
                if rows % 100000 == 0:
                    print(
                        f"[旧判断] 已核对 {rows:,}/{plan['counts']['candidates']:,} 条",
                        flush=True,
                    )
        if decisions.read(1) or digest.hexdigest() != summary["decisions_sha256"]:
            raise ValueError("旧 decisions.jsonl 摘要或长度不符")
    if (
        size != (work / "candidates.jsonl").stat().st_size
        or failed
        or rows != plan["counts"]["candidates"]
        or sum(counts[k] for k in LABELS) != plan["counts"]["periods"]
        or counts != Counter(summary["decisions"])
    ):
        raise ValueError("旧候选、决策或失败数量与旧报告不符")


def build_index(work, database):
    plan = artifacts.existing_plan(work)
    summary = artifacts.load(work / "summary.json")
    if plan["signature"] != summary["plan"] or plan["counts"] != summary["scan"]:
        raise ValueError("旧筛选计划与决策报告不匹配")
    # Single writer. All workers subsequently share this immutable on-disk index.
    with closing(sqlite3.connect(database)) as db, db:
        db.execute(
            "CREATE TABLE old (audio TEXT, line INTEGER PRIMARY KEY, text TEXT, edits BLOB, failed INTEGER)"
        )
        db.executemany(
            "INSERT INTO old VALUES (?,?,?,?,?)", _validated(work, plan, summary)
        )
        db.execute("CREATE INDEX by_audio ON old(audio)")
    print(
        f"[旧判断] {summary['scan']['candidates']:,} 条，{summary['scan']['periods']:,} 处，校验完成",
        flush=True,
    )
    return summary


def _restore(text, points):
    # Trimming the last run can turn an earlier [Bn] into an ordinary final period.
    marks = {"[" + p["id"] + "]": p["original"] for p in points}
    return MARKER.sub(lambda m: marks[m[0]], text)


def _contexts(item, old, trimmed):
    """Keep all matching candidates. Never choose one duplicate by database order."""
    points = item["boundaries"]
    exact, prefixes = [], []
    reason = "trim_context_changed" if trimmed else "context_changed"
    current = _restore(item["text"], points) if trimmed else None
    for line, text, raw, failed in old:
        edits = orjson.loads(raw)
        if text == item["text"]:
            if len(points) == len(edits) and all(
                _same(p, e) for p, e in zip(points, edits, strict=True)
            ):
                exact.append((line, edits, failed, None))
            else:
                reason = "boundary_changed"
        elif trimmed:
            original = _restore(text, edits)
            if original.startswith(current) and len(original) > len(current):
                prefixes.append((line, edits, failed, original.split("\n")))
    if exact:
        return exact, "exact", None
    if prefixes:
        return prefixes, "trim_prefix", current.split("\n")
    return [], reason if old else "audio_not_found", None


def _vote(point, edits, failed, original, current):
    run = point["run"]
    if original is not None and (
        run + 1 >= len(current)
        or current[run : run + 2] != original[run : run + 2]
        or not current[run + 1].split(">", 2)[-1].strip()
    ):
        return ("trim_context_changed",)
    edit = next((e for e in edits if e["run"] == run), None)
    if not edit or not _same(point, edit):
        return ("boundary_changed",)
    if failed:
        return ("old_failed",)
    if edit["decision"] == "UNCERTAIN":
        return ("uncertain",)
    return edit["decision"], edit["replacement"]


def match(db, item, trimmed):
    old = db.execute(
        "SELECT line,text,edits,failed FROM old WHERE audio=? ORDER BY line",
        (item["source_audio"],),
    ).fetchall()
    matches, mode, current = _contexts(item, old, trimmed)
    # B1/B2 and the offsets always refer to the NEW full candidate. Keep its
    # context intact even if only one of several switches needs a new review.
    common = dict(item, trimmed=trimmed, old_lines=[r[0] for r in (matches or old)])
    good, pending = [], []
    for point in item["boundaries"]:
        votes = {
            _vote(point, edits, failed, original, current)
            for _, edits, failed, original in matches
        }
        if len(votes) != 1:
            pending.append(dict(point, reason="ambiguous" if votes else mode))
            continue
        vote = votes.pop()
        if len(vote) == 1:
            pending.append(dict(point, reason=vote[0]))
        else:
            good.append(dict(point, decision=vote[0], replacement=vote[1], match=mode))
    accepted = dict(common, boundaries=good) if good else None
    unresolved = dict(common, boundaries=pending) if pending else None
    if unresolved and len(old) == 1:
        unresolved["old_text"] = old[0][1]
    return accepted, unresolved
