"""Apply third-batch Entity Reference edits to the sealed, post-Mix silence train."""

from __future__ import annotations

import os
import shutil
from collections import Counter
from pathlib import Path

import append_silence
import checkpoints as cp
import finish
import mix_chunk_lengths as mix
import orjson
import recast_1s
from stages import line
from update_train_prompt import copy_until

from bc_realign.resegment import new_dir
from fourth_asr.chunk_refs import decode_chunk_ref
from fourth_asr.sft_checks import validate_row
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS, audio_user_prefix

OUTPUT = "final_with_hints"
BATCH = "1230/new_data"
CHECKPOINT = 512 << 20
BUFFER = 4 << 20
BAD_ROW = (ValueError, TypeError, KeyError, IndexError, AttributeError)
CHECK_ERRORS = BAD_ROW + (OSError, RuntimeError)


def _mapping(path):
    targets, seen = {}, set()
    with path.open("rb") as stream:
        for i, raw in enumerate(stream, 1):
            try:
                m = orjson.loads(raw)
                n, batch = m["train_line"], m["source_batch_line"]
                if (
                    m["source"] != "main"
                    or m["source_batch"] != BATCH
                    or type(m["has_hint"]) is not bool
                    or any(
                        type(x) is not int or x < 1
                        for x in (n, batch, m["subset_line"])
                    )
                    or m["subset_line"] != i
                    or n in targets
                    or batch in seen
                ):
                    raise ValueError("批次、顺序或唯一性不符")
                seen.add(batch)
                targets[n] = m
            except BAD_ROW as exc:
                raise ValueError(f"mapping.jsonl 第 {i} 行无效，{exc}") from exc
    if not targets or list(targets) != sorted(targets):
        raise ValueError("第三批映射为空或 train_line 乱序")
    return targets


def _incoming(path, expected):
    # The external editor may shuffle the file or edit the exported copy in place.
    rows = {}
    with path.open("rb") as stream:
        for i, raw in enumerate(stream, 1):
            try:
                if i > expected:
                    raise ValueError(f"超过映射的 {expected} 条，请只传入第三批数据")
                if i == 1:
                    raw = raw.removeprefix(b"\xef\xbb\xbf")
                row = orjson.loads(raw)
                key = decode_chunk_ref(row["audios"][0])["path"]
                if key in rows:
                    raise ValueError(f"与第 {rows[key][0]} 行音频重复")
                rows[key] = (i, raw)
            except BAD_ROW as exc:
                raise ValueError(f"干预文件第 {i} 行无效，{exc}") from exc
    if len(rows) != expected:
        raise ValueError(f"干预文件 {len(rows)} 条，映射 {expected} 条，缺少录音")
    return rows


def _jobs(base, targets, incoming, summary):
    """Scan the two ordered streams once. Only send mapped rows to CPU workers."""
    n = offset = mixed = silence = 0
    counts = summary["counts"]
    with (
        (base / "train.jsonl").open("rb", buffering=BUFFER) as train,
        (base / "origins.jsonl").open("rb", buffering=BUFFER) as origins,
    ):
        for n, (raw, entry) in enumerate(zip(train, origins, strict=True), 1):
            origin = orjson.loads(entry)
            m = targets.get(n)
            if (
                origin["train_line"] != n
                or (origin.get("source_batch") == BATCH) != (m is not None)
                or not raw.endswith(b"\n")
            ):
                raise ValueError(f"train 第 {n} 行与来源或第三批映射不符")
            mixed += "mix_widths" in origin
            silence += origin["source"] == "silence"
            if m is not None:
                if (
                    dict(origin, subset_line=m["subset_line"], has_hint=m["has_hint"])
                    != m
                ):
                    raise ValueError(f"train 第 {n} 行的来源或 Mix 与映射不符")
                key = decode_chunk_ref(orjson.loads(raw)["audios"][0])["path"]
                if key not in incoming:
                    raise ValueError(f"干预文件未唯一覆盖 train 第 {n} 行音频 {key}")
                yield m, offset, raw, *incoming.pop(key)
            offset += len(raw)
            if n % 250000 == 0:
                print(
                    f"[核对] {n:,}/{counts['rows']:,} 行，已匹配 {len(targets) - len(incoming):,} 条",
                    flush=True,
                )
    if (
        incoming
        or n != counts["rows"]
        or mixed != summary["mix"]["selected"]
        or silence != summary["silence"]["added"]
    ):
        raise ValueError("第三批映射未全部匹配，或原行数、Mix、静音数与汇总不符")


def _patch(m, offset, raw, input_line, incoming):
    try:
        row, edited = orjson.loads(raw), orjson.loads(incoming)
        messages, other = row["messages"], edited["messages"]
        if (
            row["audios"] != edited["audios"]
            or len(messages) != len(other)
            or other[0]["role"] != "system"
            or not isinstance(other[0]["content"], str)
            or messages[0]["content"] != ENTITY_SPEAKER_DIGITS
            or edited.get("history_intervention") is not None
            or ("recast" in edited and edited["recast"] != row.get("recast"))
        ):
            raise ValueError("音频分块、轮数、系统消息或录音元数据不一致")
        before = mix.hint_turns(row)
        if bool(before) != m["has_hint"]:
            raise ValueError("原热词状态与导出映射不符")
        users = []
        supplied = 0
        for i, (old, new) in enumerate(zip(messages, other, strict=True)):
            if old["role"] != new["role"] or not isinstance(new["content"], str):
                raise ValueError(f"第 {i} 个消息角色或格式不符")
            if i == 0:
                continue
            text = new["content"]
            if i % 2 == 0 or i > 2 * len(row["audios"]):
                if old["content"] != text:
                    raise ValueError(f"第 {(i + 1) // 2} 轮答案或结束标记有变动")
            elif audio_user_prefix(text, ENTITY_SPEAKER_DIGITS):
                supplied += 1
                if old["content"] != text:
                    old["content"] = text
                    users.append([(i + 1) // 2, text])
        validate_row(row, recast_1s.POLICY.tokens, check_headers=True)
        after = mix.hint_turns(row)
    except CHECK_ERRORS as exc:
        raise ValueError(
            f"干预第 {input_line} 行对应 train 第 {m['train_line']} 行，{exc}"
        ) from exc
    return {
        "train_line": m["train_line"],
        "source_batch_line": m["source_batch_line"],
        "subset_line": m["subset_line"],
        "input_line": input_line,
        "source_offset": offset,
        "byte_delta": len(line(row)) - len(raw) if users else 0,
        "mixed": "mix_widths" in m,
        "before": len(before),
        "after": len(after),
        "supplied": supplied,
        "users": users,
    }


def _prepare(base, dest, mapping, src, snapshot, summary, workers):
    targets = _mapping(mapping)
    incoming = _incoming(src, len(targets))
    jobs = _jobs(base, targets, incoming, summary)
    counts = Counter()
    with (dest / "backfill.jsonl").open("xb") as log:
        for edit in cp.ordered(_patch, jobs, workers):
            counts["rows"] += 1
            counts["reordered"] += edit["input_line"] != edit["subset_line"]
            counts["mixed"] += edit["mixed"]
            counts["changed_rows"] += bool(edit["users"])
            counts["changed_turns"] += len(edit["users"])
            counts["supplied_turns"] += edit["supplied"]
            counts["byte_delta"] += edit["byte_delta"]
            for key in ("before", "after"):
                counts[key + "_rows"] += bool(edit[key])
                counts[key + "_turns"] += edit[key]
            log.write(line(edit))
    if counts["rows"] != len(targets) or not counts["supplied_turns"]:
        raise ValueError("没有收到有效干预词或未覆盖整批，检查 --input 文件")
    if not counts["changed_rows"]:
        raise ValueError(
            "干预词与原数据完全一致，未写出新训练集，请检查 --input 是否指向未加词的导出文件"
        )
    print(
        f"[回填预检] 匹配 {counts['rows']:,} 条，修改 {counts['changed_rows']:,} 条、{counts['changed_turns']:,} 轮",
        flush=True,
    )
    for name in ("origins.jsonl", "duplicates.jsonl"):
        shutil.copyfile(base / name, dest / name)
    cp.save(
        dest / "plan.json",
        {
            "inputs": snapshot,
            "counts": counts,
            "files": {
                name: cp.identity(dest / name)
                for name in ("backfill.jsonl", "origins.jsonl", "duplicates.jsonl")
            },
        },
    )


def _write(source, stage):
    """Copy unchanged bytes in bulk. Commit offsets only after complete edits."""
    progress = stage / "progress.json"
    state = cp.read(progress) if progress.exists() else {"read": 0, "written": 0}
    size = source.stat().st_size
    path = stage / "train.jsonl"
    if path.is_symlink():
        raise ValueError(f"不接受软链接作为临时训练文件 {path}")
    with (
        source.open("rb", buffering=BUFFER) as src,
        path.open("a+b", buffering=BUFFER) as dst,
        (stage / "backfill.jsonl").open("rb") as log,
    ):
        if (
            not 0 <= state["written"] <= dst.tell()
            or not 0 <= state["read"] <= size
            or bool(state["written"]) != bool(state["read"])
        ):
            raise ValueError("回填断点不完整")
        dst.truncate(state["written"])
        dst.seek(state["written"])
        src.seek(state["read"])

        def advance(end):
            while end - state["read"] >= CHECKPOINT:
                # A long edited line can already have crossed the nominal checkpoint.
                copy_until(src, dst, max(src.tell(), state["read"] + CHECKPOINT))
                dst.flush()
                os.fsync(dst.fileno())
                state.update(read=src.tell(), written=dst.tell())
                cp.save(progress, state)
                print(f"[回填写出] {src.tell() / size:.1%}", flush=True)
            copy_until(src, dst, end)

        for edit in map(orjson.loads, log):
            pos = edit["source_offset"]
            if not edit["users"] or pos < state["read"]:
                continue
            advance(pos)
            row = orjson.loads(src.readline())
            for turn, hint in edit["users"]:
                row["messages"][2 * turn - 1]["content"] = hint
            dst.write(line(row))
        advance(size)
        dst.flush()
        os.fsync(dst.fileno())


def _first_offsets(path, stats):
    required = set()
    if stats["entity_rows"]:
        required.add("entity")
    if stats["entity_rows"] < stats["rows"]:
        required.add("plain")
    first = {}
    offset = 0
    with path.open("rb") as train:
        for raw in train:
            hints = mix.hint_turns(orjson.loads(raw))
            first.setdefault("entity" if hints else "plain", offset)
            if first.keys() == required:
                return first
            offset += len(raw)
    raise ValueError("无法定位对应的预检样本")


def _report(c, stats, summary):
    return (
        "# 第三批干预词回填\n\n"
        f"映射 {c['rows']:,} 条，输入顺序有变化 {c['reordered']:,} 条。"
        f"更新 {c['changed_rows']:,} 条、{c['changed_turns']:,} 轮。\n\n"
        f"第三批含热词录音 {c['before_rows']:,} → {c['after_rows']:,} 条，"
        f"含热词轮数 {c['before_turns']:,} → {c['after_turns']:,} 轮。"
        f"仍无热词 {c['rows'] - c['after_rows']:,} 条。\n\n"
        f"总计 {stats['rows']:,} 条，含独立静音 {summary['silence']['added']:,} 条。"
        f"全量带热词 {stats['entity_rows']:,} 条、{stats['entity_turns']:,} 轮。\n\n"
        f"原 2% Mix 目标 {summary['mix']['target']:,} 条，保留 {stats['mixed']:,} 条，"
        f"其中第三批 {c['mixed']:,} 条。保留原抽样分组和所有音频分块。\n\n"
        "第三批逐条检查音频头及训练格式，其他行沿用原预检。backfill.jsonl 记录映射和修改的 user 轮。\n"
    )


def run(root: Path, src: Path, workers: int):
    parent = cp.stage_root(root, "entities")
    base, output = parent / append_silence.OUTPUT, parent / OUTPUT
    stage = parent / ".backfilling"
    mapping = parent / "new_data/mapping.jsonl"
    src = src.expanduser().resolve(strict=True)
    if not (base / "summary.json").is_file():
        raise ValueError("请先运行 append-silence")
    inputs = (src, mapping, base / "summary.json")
    snapshot = {str(p): cp.identity(p) for p in inputs}
    summary = cp.read(base / "summary.json")

    def check_inputs():
        cp.require_files(base, summary["files"])
        if {str(p): cp.identity(p) for p in inputs} != snapshot:
            raise ValueError("回填输入已变动，未发布")

    check_inputs()
    audit = cp.read(base / "train.jsonl.preflight.json")
    stats, plan = Counter(summary["counts"]), summary["mix"]
    if (
        audit["prompt"] != ENTITY_SPEAKER_DIGITS
        or audit["audio_check"] != "headers"
        or [audit["source_size"], audit["source_mtime_ns"]]
        != cp.identity(base / "train.jsonl")
        or any(audit[k] != stats[k] for k in ("rows", "entity_rows", "entity_turns"))
        or plan["target"] != stats["rows"] * 2 // 100
        or plan["selected"] != stats["mixed"]
        or sum(plan["quotas"].values()) != stats["mixed"]
    ):
        raise ValueError("原训练集的预检或 2% Mix 记录不匹配")
    if output.exists():
        result = cp.read(output / "summary.json")
        if result["backfill"]["inputs"] != snapshot:
            raise ValueError(f"输入变化，未覆盖 {output}")
        cp.require_files(output, result["files"])
        print(f"[复用] {output / 'train.jsonl'}")
        return
    if not stage.exists():
        with new_dir(stage) as dest:
            _prepare(base, dest, mapping, src, snapshot, summary, workers)
            check_inputs()
    task = cp.read(stage / "plan.json")
    if task["inputs"] != snapshot:
        raise ValueError(f"输入与断点不符，未修改 {stage}")
    cp.require_files(stage, task["files"])
    counts = task["counts"]
    for key in ("rows", "turns"):
        stats["entity_" + key] += counts["after_" + key] - counts["before_" + key]
    _write(base / "train.jsonl", stage)
    if (stage / "train.jsonl").stat().st_size != audit["source_size"] + counts[
        "byte_delta"
    ]:
        raise ValueError("回填文件大小与已核验的修改量不符，未发布")
    first = _first_offsets(stage / "train.jsonl", stats)
    check_inputs()
    report = _report(counts, stats, summary)
    (stage / "report.md").write_text(report, encoding="utf-8")
    finish.seal(
        stage,
        output,
        stats,
        first,
        plan,
        silence=summary["silence"],
        backfill={"inputs": snapshot, "counts": counts},
    )
    print(report, f"[完成] {output / 'train.jsonl'}", sep="\n")
