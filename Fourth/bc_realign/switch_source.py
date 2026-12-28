"""Look up the exact clean record behind a sparse job and its original timed text."""
from __future__ import annotations

from bisect import bisect_right
from contextlib import ExitStack
import json
from pathlib import Path
from struct import Struct

from . import partition, precut, records, resegment as pipe, resegment_text, run
from fourth_asr.timestamped_source import parse_record

_OFFSET = Struct("<Q")
BAD_SOURCE = (TypeError, KeyError, ValueError, AttributeError, IndexError, OverflowError)


def _scan(path, part):
    offsets = bytearray()
    pos = part["start"]
    with path.open("rb", buffering=1024*1024) as f:
        f.seek(pos)
        while pos < part["end"]:
            line = f.readline()
            if not line:
                raise ValueError(f"原始清单读取中断 {path} {pos}")
            offsets.extend(_OFFSET.pack(pos))
            pos += len(line)
    if pos != part["end"]:
        raise ValueError(f"原始清单分片错位 {path} {pos}")
    return part["grade"], offsets


def prepare_index(prepared, root, workers, summary):
    """Only 8 bytes per clean row. Both waves and the pilot share the same read-only lookup."""
    dest = root / "source_index"
    inputs = [run.fingerprint(prepared / f"{g}.jsonl") for g in "BC"]
    counts = {g: summary["counts"].get(g, 0) for g in "BC"}
    if not dest.exists():
        print(f"[原文索引] 首次扫描 B/C 共 {sum(counts.values()):,} 行，{workers} 进程，只记录字节位置", flush=True)
        _, parts = run.index(prepared, max(32, workers*4), None)
        with pipe.new_dir(dest) as stage:
            with ExitStack() as stack:
                writers = {g: stack.enter_context((stage / g).open("wb")) for g in "BC"}
                tasks = ((prepared / (part["grade"] + ".jsonl"), part) for part in parts)
                for i, (grade, offsets) in enumerate(partition.abc.audit.parallel(_scan, tasks, workers), 1):
                    writers[grade].write(offsets)
                    if i % 32 == 0 or i == len(parts):
                        print(f"[原文索引] {i}/{len(parts)} 片", flush=True)
            run.check_inputs({"sources": inputs})
            digest = {}
            for g in "BC":
                data = (stage / g).read_bytes()
                if len(data) != counts[g] * _OFFSET.size:
                    raise ValueError(f"{g} 清单行数与汇总不一致")
                digest[g] = run.sha(data)
            (stage / "index.json").write_bytes(run.dump(dict(inputs=inputs, counts=counts, digest=digest)))
    meta = run.load(dest / "index.json")
    if meta["inputs"] != inputs or meta["counts"] != counts:
        raise ValueError("干声清单与原文索引不匹配")
    return dict(path=str(dest), digest=meta["digest"])


def overlay(prepared, root, index, summary):
    """Validate a newly supplied overlap index against the full audio map, not a sparse wave."""
    from .waves import _overlaps
    dest = root / "overlap_overlay"
    inputs = [run.fingerprint(index), run.fingerprint(prepared / "audio_map.jsonl")]
    if not dest.exists():
        flags = {g: bytearray(summary["counts"].get(g, 0)) for g in "BC"}
        hits = _overlaps(index)
        hit = next(hits, None)
        # source_order verifies the map's digest and line numbers; the raw
        # grade streams are unnecessary for this pass.
        import io
        empty = {g: io.BytesIO() for g in "BC"}
        for g, pos, line, _, entry in partition.source_order(prepared, summary, empty):
            if hit and hit[0] <= entry["original_line"]:
                if hit != (entry["original_line"], line, g, pos):
                    raise ValueError(f"追加的 Overlap 索引与音频映射不符，原第 {line} 行")
                flags[g][pos-1] = 1
                hit = next(hits, None)
        if hit:
            raise ValueError("追加的 Overlap 索引有未匹配行")
        run.check_inputs(dict(sources=inputs))
        with pipe.new_dir(dest) as stage:
            for g in "BC":
                (stage / g).write_bytes(flags[g])
            (stage / "index.json").write_bytes(run.dump(dict(inputs=inputs,
                                                            digest={g: run.sha(flags[g]) for g in "BC"})))
    info = run.load(dest / "index.json")
    if info["inputs"] != inputs:
        raise ValueError("追加的 Overlap 索引已变化")
    return dict(path=str(dest), digest=info["digest"])


class Originals:
    def __init__(self, plan):
        self.prepared = Path(plan["prepared"])
        meta = plan["source_index"]
        self.offsets = {g: (Path(meta["path"]) / g).read_bytes() for g in "BC"}
        if any(run.sha(self.offsets[g]) != meta["digest"][g] for g in "BC"):
            raise ValueError("原文索引损坏，不能用于回退")
        self.overlay = {}
        if "overlap_overlay" in plan:
            overlay = plan["overlap_overlay"]
            self.overlay = {g: (Path(overlay["path"]) / g).read_bytes() for g in "BC"}
            if any(run.sha(self.overlay[g]) != overlay["digest"][g] for g in "BC"):
                raise ValueError("追加的 Overlap 索引损坏")

    def overlap(self, job):
        if self.overlay:
            return bool(self.overlay[job["grade"]][job["grade_line"]-1])
        return bool(job.get("overlap"))

    def rows(self, jobs):
        with ExitStack() as stack:
            streams = {}
            for job in jobs:
                grade, pos = job["grade"], job["grade_line"]
                if grade not in self.offsets or not 0 < pos <= len(self.offsets[grade]) // _OFFSET.size:
                    raise ValueError(f"无效的原始清单位置 {grade} {pos}")
                if grade not in streams:
                    streams[grade] = stack.enter_context((self.prepared / (grade + ".jsonl")).open("rb"))
                f = streams[grade]
                offset, = _OFFSET.unpack_from(self.offsets[grade], (pos-1)*_OFFSET.size)
                if f.tell() != offset:
                    f.seek(offset)
                raw = f.readline()
                # A mismatched source is a broken handoff. Never silently use another row's old times.
                if not raw or run.sha(raw) != job["source_sha256"]:
                    raise ValueError(f"{grade} 第 {pos} 条原记录与已核验的切分不匹配")
                yield json.loads(raw)


def validate_original(row, duration):
    """A fully retained row must also be readable by the existing SFT data parser."""
    if "messages" in row:
        row = records.normalize_source_record(row)
        parts = parse_record(row, duration, release_on="timed-span")
        if not parts:
            raise ValueError("缺少完整的原时间戳")
        return (sorted({l for p in parts for l, _, _ in p.spans}),
                [p.end_ms-p.start_ms for p in parts])
    else:
        parts = records.extract(row)
        if not parts or any(not 0 <= u["start_ms"] < u["end_ms"] <= duration for u in parts):
            raise ValueError("原时间戳越界或为空")
        return sorted({u["lang"] for u in parts}), [u["end_ms"]-u["start_ms"] for u in parts]


def original_map(row, units):
    _, mapping = resegment_text.build(row)
    chars = "".join(u["text"] for u in units)
    if chars != mapping["text"]:
        raise ValueError("回退时发现正文与切分不一致")
    return mapping


def old_region(row, mapping, lo, hi, duration, *, parents=False):
    """A fallback changes cuts AND clocks together. No copying a parent onto new pieces."""
    text, blocks = mapping["text"], mapping["blocks"]
    starts = [b["start"] for b in blocks]
    saved = []
    for parent in mapping["source_units"]:
        if parent["end"] <= lo or parent["start"] >= hi:
            continue
        stamp = row["timestamps"][parent["position"]]
        leaves = list(zip(parent.get("spans", []), stamp.get("spans") or []))
        if parents or not leaves or any(not _valid_time(s, duration) for _, s in leaves):
            leaves = [(parent, stamp)]
        for ref, value in leaves:
            a, b = ref["start"], ref["end"]
            if b <= lo or a >= hi or not text[a:b].strip():
                continue
            if a < lo or b > hi or not _valid_time(value, duration):
                return []
            k = bisect_right(starts, a) - 1
            owner = blocks[k]
            if b > owner["end"]:
                return []  # One untimed mixed parent cannot give each language an interval.
            unit = dict(text=text[a:b], block=k, speaker=owner["speaker"], language=owner["language"],
                        search_ms=[value["start_ms"], value["end_ms"]])
            if ref.get("alignment_text"):
                unit["alignment_text"] = ref["alignment_text"]
            saved.append((a, b, unit, "original_segment" if ref is parent else "original_span"))
    if not saved:
        return []
    # Preserve pure separators without turning them into empty assistant messages.
    cursor = lo
    result = []
    for i, (a, b, u, origin) in enumerate(saved):
        limit = min(hi, blocks[u["block"]]["end"], saved[i+1][0] if i+1 < len(saved) else hi)
        if a < cursor or b > limit or cursor < blocks[u["block"]]["start"] or text[cursor:a].strip() or text[b:limit].strip():
            return []
        u["text"] = text[cursor:limit]
        result.append((u, origin))
        cursor = limit
    return result if cursor == hi else []


def _valid_time(stamp, duration):
    bounds = precut._interval(stamp)
    return bounds and 0 <= stamp["start_ms"] < stamp["end_ms"] <= duration
