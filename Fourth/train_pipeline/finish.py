"""Global stratified mix and ordered, resumable publication of checked train.jsonl."""

from __future__ import annotations

import os
import random
import shutil
from array import array
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import mix_chunk_lengths as mix
import orjson
import recast_1s
from checkpoints import (
    identity,
    ordered,
    read,
    require_files,
    save,
    stage_root,
    verify_inputs,
)
from stages import line, overlay

from fourth_asr.sft_checks import validate_row
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS

FILES = ("train.jsonl", "origins.jsonl")


def sample(root, parts, recipe):
    eligible = {k: array("Q") for k in mix.KINDS}
    entities = stage_root(root, "entities") / "entities"
    total = 0
    for part in parts:
        classes = (entities / part["id"] / "classes.bin").read_bytes()
        if len(classes) != part["kept"]:
            raise ValueError(f"{part['id']} 分类与录音数不符")
        for tag in classes:
            total += 1
            if tag:
                eligible[mix.KINDS[tag - 1]].append(total)
    target = total * recipe["percent"] // 100
    selected, quota = mix.sample_rows(eligible, target, random.Random(recipe["seed"]))
    print(
        f"[mix] {total:,} 条，目标 {target:,}，选中 {len(selected):,}，分配 {quota}",
        flush=True,
    )
    return selected, {
        "target": target,
        "selected": len(selected),
        "quotas": quota,
        "seed": recipe["seed"],
    }


def merge_recording(row, seed, counts):
    hints = mix.hint_turns(row)
    widths = mix.group_widths(
        mix.full_seconds(row),
        len(row["audios"]),
        random.Random(seed),
        protected=mix.protected_turns(row),
        hints=hints,
        maximum=mix.max_width(row, hints),
    )
    if max(widths) == 1:
        raise ValueError("已选中录音无法合并")
    result = mix.mix_row(row, widths, recast_1s.POLICY)
    counts["mixed"] += 1
    counts.update(f"seconds_{w}" for w in widths if w > 1)
    return result, widths


def render(root, part, dest, selected, seed):
    base = root / "build" / part["id"]
    patch = stage_root(root, "entities") / "entities" / part["id"] / "patches.jsonl"
    counts, first = Counter(), {}
    dest.mkdir()
    with (
        (base / "train.jsonl").open("rb") as src,
        (base / "turns.jsonl").open("rb") as meta,
        patch.open("rb") as changes,
        (dest / "train.jsonl").open("xb") as train,
        (dest / "origins.jsonl").open("xb") as origins,
    ):
        for (i, row, _), entry in zip(overlay(src, changes), meta, strict=True):
            n = part["base"] + i
            info = orjson.loads(entry)
            origin = {
                k: info[k]
                for k in (
                    "source",
                    "source_line",
                    "terms_batch",
                    "term",
                    "edge_triage",
                    "source_batch",
                    "source_batch_line",
                )
                if k in info
            }
            origin["train_line"] = n
            try:
                if n in selected:
                    row, origin["mix_widths"] = merge_recording(row, seed + n, counts)
                if row["messages"][0]["content"] != ENTITY_SPEAKER_DIGITS:
                    raise ValueError("system prompt 不匹配")
                validate_row(row, recast_1s.POLICY.tokens, check_headers=True)
                hints = mix.hint_turns(row)
            except (
                ValueError,
                RuntimeError,
                OSError,
                TypeError,
                KeyError,
                IndexError,
            ) as exc:
                raise ValueError(
                    f"预检第 {n} 行 {part['source']} 原第 {info['source_line']} 行，{exc}"
                ) from exc
            first.setdefault("entity" if hints else "plain", train.tell())
            counts["rows"] += 1
            counts["entity_rows"] += bool(hints)
            counts["entity_turns"] += len(hints)
            train.write(line(row))
            origins.write(line(origin))
    if counts["rows"] != part["kept"] or counts["mixed"] != len(selected):
        raise ValueError(f"{part['id']} 合并后数量不符")
    return dest, counts, first


def assemble(
    root, parts, workers, stage, selected, plan, *, renderer=render, prefix=None
):
    """Commit file offsets only after flushing BOTH streams, never append twice."""
    progress = stage / "progress.json"
    base = prefix or {"ends": dict.fromkeys(FILES, 0), "counts": {}, "first": {}}
    if not progress.exists():
        save(
            progress,
            {
                "done": 0,
                "plan": plan,
                **base,
            },
        )
    state = read(progress)
    if state["plan"] != plan:
        raise ValueError("mix 断点抽样方案不匹配")
    done = state["done"]
    stats = Counter(state["counts"])
    expected = base["counts"].get("rows", 0) + sum(p["kept"] for p in parts[:done])
    if not 0 <= done <= len(parts) or stats["rows"] != expected:
        raise ValueError("mix 断点行数与源分片不一致")
    print(f"[mix] 复用 {done}/{len(parts)} 片，按顺序写出并核查音频文件头", flush=True)
    with TemporaryDirectory(dir=root, prefix=".render-") as tmp, ExitStack() as stack:
        dst = {}
        for name in FILES:
            path = stage / name
            if path.is_symlink():
                raise ValueError(f"不接受软链接作为临时训练文件 {path}")
            stream = stack.enter_context(path.open("a+b"))
            end = state["ends"][name]
            if end < base["ends"][name] or stream.tell() < end:
                raise ValueError(f"已保存的训练文件不完整 {name}")
            if stream.tell() != end:
                stream.truncate(end)
                stream.seek(end)
            dst[name] = stream
        jobs = (
            (
                root,
                p,
                Path(tmp) / p["id"],
                selected.intersection(range(p["base"] + 1, p["base"] + p["kept"] + 1)),
                plan["seed"],
            )
            for p in parts[done:]
        )
        for index, (dest, delta, first) in enumerate(
            ordered(renderer, jobs, workers), done + 1
        ):
            for kind, pos in first.items():
                state["first"].setdefault(kind, dst["train.jsonl"].tell() + pos)
            for name, stream in dst.items():
                path = dest / name
                with path.open("rb") as incoming:
                    shutil.copyfileobj(incoming, stream, 4 << 20)
                stream.flush()
                os.fsync(stream.fileno())
                state["ends"][name] = stream.tell()
                path.unlink()
            dest.rmdir()
            stats.update(delta)
            state.update(done=index, counts=stats)
            save(progress, state)
            if index == done + 1 or index % 10 == 0 or index == len(parts):
                print(
                    f"[mix] {index}/{len(parts)} 片，已验证 {stats['rows']:,} 行，混合 {stats['mixed']:,} 行，含热词 {stats['entity_rows']:,} 行",
                    flush=True,
                )
    return stats, state["first"]


def publish(root, parts, recipe, workers, entity_counts):
    folder = stage_root(root, "entities")
    output = folder / "final"
    if output.exists():
        result = read(output / "summary.json")
        require_files(output, result["files"])
        print("[mix] 已完成，复用最终训练集", flush=True)
        return result
    stage = folder / ".assembling"
    stage.mkdir(exist_ok=True)
    selected, plan = sample(root, parts, recipe)
    stats, first = assemble(root, parts, workers, stage, selected, plan)
    if (
        stats["rows"] != entity_counts["rows"]
        or stats["mixed"] != len(selected)
        or stats["entity_rows"] != entity_counts["output_hint_rows"]
    ):
        raise ValueError("最终训练集的录音数、混合行数或热词行数与计划不符")
    verify_inputs(recipe)
    return seal(stage, output, stats, first, plan)


def seal(stage, output, stats, first, plan, *, silence=None, backfill=None):
    """Publish a matching pair of JSONLs, token files and packing preflight."""
    size, mtime = identity(stage / "train.jsonl")
    save(
        stage / "train.jsonl.preflight.json",
        {
            "source": str(output / "train.jsonl"),
            "source_size": size,
            "source_mtime_ns": mtime,
            "rows": stats["rows"],
            "updated": stats.get("silence_prompt_updates", 0),
            "entity_rows": stats["entity_rows"],
            "entity_turns": stats["entity_turns"],
            "audio_check": "headers",
            "first_offsets": first,
            "prompt": ENTITY_SPEAKER_DIGITS,
        },
    )
    for name in ("token.txt", "train.jsonl.tokens.txt"):
        (stage / name).write_bytes(("\n".join(recast_1s.POLICY.tokens) + "\n").encode())
    result = {
        "mix": plan,
        "counts": stats,
        "files": {
            name: identity(stage / name)
            for name in (
                *FILES,
                "token.txt",
                "train.jsonl.tokens.txt",
                "train.jsonl.preflight.json",
            )
        },
    }
    if silence is not None:
        result["silence"] = silence
        result["files"]["report.md"] = identity(stage / "report.md")
        result["files"]["duplicates.jsonl"] = identity(stage / "duplicates.jsonl")
    if backfill is not None:
        result["backfill"] = backfill
        result["files"]["backfill.jsonl"] = identity(stage / "backfill.jsonl")
    save(stage / "summary.json", result)
    stage.rename(output)
    return result
