"""Append one-second all-WAIT recordings to a published train without remixing its prefix."""

from __future__ import annotations

import os
import random
from collections import Counter
from itertools import islice
from pathlib import Path

import checkpoints as cp
import finish
import mix_chunk_lengths as mix
import orjson
import recast_1s
from stages import line

from bc_realign.resegment import new_dir
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.protocol import EOS, WAIT
from fourth_asr.sft_checks import validate_row
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS

OUTPUT = "final_with_silence"
BUFFER = 4 << 20
SHARD_ROWS = 512


def _key(row):
    path = (
        row.get("recast", {}).get("source_audio")
        or decode_chunk_ref(row["audios"][0])["path"]
    )
    return os.path.normcase(os.path.normpath(path))


def _records(part):
    with Path(part["path"]).open("rb") as source:
        source.seek(part["start"])
        for n, raw in enumerate(islice(source, part["rows"]), part["first"]):
            try:
                row = orjson.loads(raw.removeprefix(b"\xef\xbb\xbf") if n == 1 else raw)
                system = row["messages"][0]
                if system["role"] != "system" or not isinstance(system["content"], str):
                    raise ValueError("缺少 system 指令")
                changed = system["content"] != ENTITY_SPEAKER_DIGITS
                system["content"] = ENTITY_SPEAKER_DIGITS
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise ValueError(f"静音清单第 {n} 行，{exc}") from exc
            yield n, row, changed
        if source.tell() != part["stop"]:
            raise ValueError("静音清单分片长度已变化")


def _scan(part):
    """Reject invalid targets instead of converting speech into WAIT."""
    rows = []
    for n, row, _ in _records(part):
        try:
            messages = row["messages"]
            if (
                "history_intervention" in row
                or messages[-2]["content"] != EOS
                or any(m["content"] != "<audio>" for m in messages[1:-2:2])
                or any(m["content"] != WAIT for m in messages[2::2])
            ):
                raise ValueError("仅接受完整、无干预的全 WAIT 录音")
            refs = row["audios"]
            if not refs or row.get("recast", {}).get("chunk_ms", 1000) != 1000:
                raise ValueError("需要原始 1 秒静音分块")
            seconds = mix.full_seconds(row)
            last = decode_chunk_ref(refs[-1])
            if seconds < len(refs) - 1 or last["input_seconds"] > 1.001:
                raise ValueError("静音输入已混合或不符合 1 秒分块")
            validate_row(row, recast_1s.POLICY.tokens, check_headers=True)
            eligible = bool(mix.mergeable_runs(seconds, mix.protected_turns(row)))
            rows.append((_key(row), eligible))
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            RuntimeError,
            OSError,
        ) as exc:
            raise ValueError(f"静音清单第 {n} 行，{exc}") from exc
    return rows


def _copy_base(base, dest, candidates, counts, log):
    """Copy both streams verbatim. Never open the original recordings."""
    overlaps = set()
    n = mixed = 0
    with (
        (base / "train.jsonl").open("rb", buffering=BUFFER) as train,
        (base / "origins.jsonl").open("rb", buffering=BUFFER) as origins,
        (dest / "train.jsonl").open("xb", buffering=BUFFER) as out,
        (dest / "origins.jsonl").open("xb", buffering=BUFFER) as idx,
    ):
        for n, (raw, entry) in enumerate(zip(train, origins, strict=True), 1):
            row, origin = orjson.loads(raw), orjson.loads(entry)
            if (
                origin["train_line"] != n
                or not raw.endswith(b"\n")
                or not entry.endswith(b"\n")
            ):
                raise ValueError(f"原 train 或 origins 在第 {n} 行不完整或错位")
            if row["messages"][0]["content"] != ENTITY_SPEAKER_DIGITS:
                raise ValueError(f"原 train 第 {n} 行与当前干预 Prompt 不符")
            key = _key(row)
            hit = candidates.pop(key, None)
            if hit is not None:
                overlaps.add(hit)
                log.write(
                    line({"source_line": hit, "existing_train_line": n, "path": key})
                )
            mixed += "mix_widths" in origin
            out.write(raw)
            idx.write(entry)
            if n % 250000 == 0:
                print(
                    f"[保留原数据] {n:,}/{counts['rows']:,} 行，静音路径重合 {len(overlaps):,} 条",
                    flush=True,
                )
        if n != counts["rows"] or mixed != counts.get("mixed", 0):
            raise ValueError("原训练集记录数或混合数量与 summary.json 不符")
        for stream in (out, idx):
            stream.flush()
            os.fsync(stream.fileno())
    return overlaps


def _prepare(base, src, dest, summary, snapshot, workers):
    parts = list(cp.split_parts(src, "silence", SHARD_ROWS))
    if not parts:
        raise ValueError(f"静音清单为空 {src}")
    for i, part in enumerate(parts):
        part.update(id=f"{i:06d}", path=str(src))
    counts = summary["counts"]
    candidates, skipped, eligible = {}, set(), set()
    with (dest / "duplicates.jsonl").open("xb") as log:
        jobs = ((p,) for p in parts)
        for part, rows in zip(parts, cp.ordered(_scan, jobs, workers), strict=True):
            for n, (key, can_mix) in enumerate(rows, part["first"]):
                first = candidates.setdefault(key, n)
                if first != n:
                    skipped.add(n)
                    log.write(
                        line(
                            {"source_line": n, "first_silence_line": first, "path": key}
                        )
                    )
                elif can_mix:
                    eligible.add(n)
            if int(part["id"]) % 50 == 0:
                print(f"[静音预检] {len(candidates) + len(skipped):,} 行", flush=True)
        duplicates = len(skipped)
        overlaps = _copy_base(base, dest, candidates, counts, log)
    skipped.update(overlaps)
    total = counts["rows"]
    for part in parts:
        skip = sorted(
            skipped.intersection(range(part["first"], part["first"] + part["rows"]))
        )
        part.update(base=total, kept=part["rows"] - len(skip), skip=skip)
        total += part["kept"]

    old = summary["mix"]
    target = total * 2 // 100
    extra = target - old["selected"]
    if extra < 0:
        raise ValueError("旧数据已超过合并后的 2% 目标，无法只通过追加保持比例")
    # Select by new global train line, accounting for every skipped source line.
    pool = [
        counts["rows"] + i
        for i, n in enumerate(candidates.values(), 1)
        if n in eligible
    ]
    selected = random.Random(old["seed"]).sample(pool, min(extra, len(pool)))
    quotas = dict(old["quotas"])
    quotas["all_wait"] += len(selected)
    plan = dict(
        old, target=target, selected=old["selected"] + len(selected), quotas=quotas
    )
    detail = {
        "inputs": snapshot,
        "original_rows": counts["rows"],
        "original_mixed": old["selected"],
        "input_rows": sum(p["rows"] for p in parts),
        "duplicates": duplicates,
        "overlaps": len(overlaps),
        "added": total - counts["rows"],
        "eligible": len(pool),
        "extra_mixed": len(selected),
        "shortfall": extra - len(selected),
    }
    cp.save(
        dest / "append.json",
        {"parts": parts, "selected": selected, "plan": plan, "detail": detail},
    )


def _render(_root, part, dest, selected, seed):
    dest.mkdir()
    skip = set(part["skip"])
    counts, first = Counter(), {}
    with (
        (dest / "train.jsonl").open("xb") as train,
        (dest / "origins.jsonl").open("xb") as origins,
    ):
        for source_line, row, changed in _records(part):
            if source_line in skip:
                continue
            n = part["base"] + counts["rows"] + 1
            origin = {"source": "silence", "source_line": source_line, "train_line": n}
            if n in selected:
                row, origin["mix_widths"] = finish.merge_recording(
                    row, seed + n, counts
                )
                validate_row(row, recast_1s.POLICY.tokens, check_headers=True)
            first.setdefault("plain", train.tell())
            train.write(line(row))
            origins.write(line(origin))
            counts["rows"] += 1
            counts["silence_prompt_updates"] += changed
    if counts["rows"] != part["kept"] or counts["mixed"] != len(selected):
        raise ValueError(f"静音分片 {part['id']} 输出数量不符")
    return dest, counts, first


def _report(detail, stats, plan):
    return (
        "# 追加静音录音\n\n"
        f"保留原 train {detail['original_rows']:,} 行，其中已混合 {detail['original_mixed']:,} 行，原行号和内容不变。\n"
        f"静音输入 {detail['input_rows']:,} 行，批内重复 {detail['duplicates']:,} 行，"
        f"与原 train 路径重合 {detail['overlaps']:,} 行，新增 {detail['added']:,} 行。"
        f"其中更新 Prompt {stats['silence_prompt_updates']:,} 行。\n"
        f"新增录音中可混合 {detail['eligible']:,} 行，实际混合 {detail['extra_mixed']:,} 行。"
        f"合计 {stats['rows']:,} 行，2% 目标 {plan['target']:,} 行，实际 {stats['mixed']:,} 行"
        f"（{stats['mixed'] / stats['rows']:.5%}），不足 {detail['shortfall']:,} 行。\n"
    )


def append(root, silence, workers):
    parent = cp.stage_root(root, "entities")
    base, output = parent / "final", parent / OUTPUT
    stage = parent / ".appending_silence"
    src = silence.expanduser().resolve(strict=True)
    snapshot = {
        "path": str(src),
        "identity": cp.identity(src),
        "base_summary": cp.identity(base / "summary.json"),
    }
    summary = cp.read(base / "summary.json")

    def check_inputs():
        cp.require_files(base, summary["files"])
        cp.require_files(base, {"summary.json": snapshot["base_summary"]})
        if cp.identity(src) != snapshot["identity"]:
            raise ValueError("静音输入已变化，未发布结果")

    check_inputs()
    audit = cp.read(base / "train.jsonl.preflight.json")
    counts, old = summary["counts"], summary["mix"]
    if (
        audit["prompt"] != ENTITY_SPEAKER_DIGITS
        or audit["rows"] != counts["rows"]
        or [audit["source_size"], audit["source_mtime_ns"]]
        != cp.identity(base / "train.jsonl")
        or old["selected"] != counts.get("mixed", 0)
        or sum(old["quotas"].values()) != old["selected"]
    ):
        raise ValueError("原 train 的 Prompt、预检或 Mix 汇总不匹配")
    if output.exists():
        result = cp.read(output / "summary.json")
        if result.get("silence", {}).get("inputs") != snapshot:
            raise ValueError(f"已有结果输入不同，未覆盖 {output}")
        cp.require_files(output, result["files"])
        print(f"[复用] {output / 'train.jsonl'}")
        return
    if not stage.exists():
        with new_dir(stage) as dest:
            _prepare(base, src, dest, summary, snapshot, workers)
            check_inputs()
    task = cp.read(stage / "append.json")
    detail, plan = task["detail"], task["plan"]
    if detail["inputs"] != snapshot:
        raise ValueError(f"输入与静音断点不符，未修改 {stage}")
    prefix = {
        "ends": {name: summary["files"][name][0] for name in finish.FILES},
        "counts": counts,
        "first": audit["first_offsets"],
    }
    stats, first = finish.assemble(
        root,
        task["parts"],
        workers,
        stage,
        set(task["selected"]),
        plan,
        renderer=_render,
        prefix=prefix,
    )
    if (
        stats["rows"] != counts["rows"] + detail["added"]
        or stats["mixed"] != plan["selected"]
    ):
        raise ValueError("静音追加后的总行数或混合数量不符")
    check_inputs()
    report = _report(detail, stats, plan)
    (stage / "report.md").write_text(report, encoding="utf-8")
    finish.seal(stage, output, stats, first, plan, silence=detail)
    print(report, f"[完成] {output / 'train.jsonl'}", sep="\n")
