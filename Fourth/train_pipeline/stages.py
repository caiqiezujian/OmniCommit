"""Independent CPU jobs for building, cleaning and moving entity references."""

from __future__ import annotations

import hashlib
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import islice

import entity_index
import entity_match
import mix_chunk_lengths as mix
import orjson
import sources

from fourth_asr.protocol import WAIT
from fourth_asr.sft_fillers import inspect_row
from fourth_asr.training_prompt import ENTITY_SPEAKER_DIGITS

SUCCESS = entity_match.EXACT | {"relocated", "split", "partial"}


def line(obj):
    return orjson.dumps(obj, option=orjson.OPT_APPEND_NEWLINE)


def build(root, part, stage):
    stats = Counter()
    source = part["source"]
    with (
        part["path"].open("rb") as src,
        (stage / "train.jsonl").open("xb") as train,
        (stage / "turns.jsonl").open("xb") as turns,
        (stage / "rejected.jsonl").open("xb") as rejects,
    ):
        src.seek(part["start"])
        for n, raw in enumerate(islice(src, part["rows"]), part["first"]):
            stats["input"] += 1
            data, info, error = sources.convert(source, raw, n, part["audio_root"])
            if error:
                if source != "main":
                    raise ValueError(f"{source} 第 {n} 条，{error}")
                rejects.write(
                    line({"source": source, "source_line": n, "error": error})
                )
                stats["rejected"] += 1
                continue
            train.write(data)
            turns.write(line(info))
            stats["rows"] += 1
            stats[source] += 1
            stats["trim_tail"] += (info.get("edge_triage") or {}).get(
                "action"
            ) == "trim_tail"
            stats["paired"] += info.get("source_batch") == "1230/new_data"
        if stats["input"] != part["rows"] or src.tell() != part["stop"]:
            raise ValueError(f"{source} 分片长度发生变化")
    return stats


def inspect_fillers(row, meta, stats):
    """Keep both halves of a deferred reply, speaker changes and all term recordings."""
    if meta["source"] != "main":
        return []
    edits = []
    protected = mix.protected_turns(row)
    for event in row["recast"]["events"]:
        if event["kind"] in mix.DEFERRED:
            protected.update((event["turn"], event["turn"] + 1))
    for hit in inspect_row(row, meta):
        t = hit["turn"]
        stats["candidate_turns"] += 1
        if t in protected or hit["before"] == hit["after"]:
            stats["protected_or_review"] += 1
            continue
        stats["changed_turns"] += 1
        stats["to_wait"] += hit["after"] == WAIT
        words = [item["word"] for item in hit["hits"] if item["remove"]]
        stats.update("removed_" + word.casefold() for word in words)
        edits.append(
            {"turn": t, "before": hit["before"], "after": hit["after"], "words": words}
        )
    return edits


def clean(root, part, stage):
    """Store sparse edits. Count matches before injection to detect duplicate new paths."""
    folder = root / "build" / part["id"]
    db = root / "index" / entity_index.DB_NAME
    stats = Counter()
    with (
        (folder / "train.jsonl").open("rb") as train,
        (folder / "turns.jsonl").open("rb") as meta,
        (stage / "edits.jsonl").open("xb") as out,
        (stage / "hits.jsonl").open("xb") as hits,
        closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as con,
    ):
        for i, (raw, entry) in enumerate(zip(train, meta, strict=True), 1):
            row, info = orjson.loads(raw), orjson.loads(entry)
            if hashlib.sha256(raw.rstrip(b"\r\n")).hexdigest() != info["train_sha256"]:
                raise ValueError(f"{part['id']} 训练行与来源索引错位 {i}")
            if part["source"] != "residual":
                hit = con.execute(
                    "SELECT line FROM old WHERE path=?",
                    (row["recast"]["source_audio"],),
                ).fetchone()
                if hit:
                    hits.write(line(hit[0]))
            stats["rows"] += 1
            edits = inspect_fillers(row, info, stats)
            if edits:
                stats["changed_rows"] += 1
                out.write(
                    line({"row": i, "train_line": part["base"] + i, "edits": edits})
                )
    return stats


def overlay(stream, changes):
    """Sequentially join one optional patch to each base line, rejecting dangling edits."""
    patches = map(orjson.loads, changes)
    item = next(patches, None)
    for i, raw in enumerate(stream, 1):
        row = orjson.loads(raw)
        row["messages"][0]["content"] = ENTITY_SPEAKER_DIGITS
        if item and item["row"] == i:
            for edit in item.get("edits", []):
                msg = row["messages"][2 * edit["turn"]]
                if msg["role"] != "assistant" or msg["content"] != edit["before"]:
                    raise ValueError(f"口水词清单与第 {i} 行不一致")
                msg["content"] = edit["after"]
            for t, hint in item.get("users", []):
                msg = row["messages"][2 * t - 1]
                if msg["role"] != "user" or msg["content"] != "<audio>":
                    raise ValueError(f"热词清单与第 {i} 行不一致")
                msg["content"] = hint
            yield i, row, item
            item = next(patches, None)
        else:
            yield i, row, None
    if item is not None:
        raise ValueError("变更清单行号越界、重复或乱序")


def mix_class(row, has_hint):
    if not mix.mergeable_runs(mix.full_seconds(row), mix.protected_turns(row)):
        return 0
    if has_hint:
        kind = "entity"
    else:
        kind = (
            "all_wait"
            if all(m["content"] == WAIT for m in row["messages"][2::2])
            else "plain"
        )
    return 1 + mix.KINDS.index(kind)


def _inject(row, hit, stats, log, train_line, duplicates):
    old_line, old, count = hit
    # Repeated paths, including multiple *new* recordings, are charged once
    # per old path during the global reconciliation, never once per new copy.
    if old is None or old_line in duplicates:
        return []
    results = entity_match.inject(row, old)
    if len(results) != count:
        raise ValueError(f"旧训练集第 {old_line} 行热词数量不符")
    targets = set()
    for outcome in results:
        status = outcome["status"]
        stats["status_" + status] += 1
        turns = outcome["new_turns"]
        if bool(turns) != (status in SUCCESS):
            raise ValueError(f"旧训练集第 {old_line} 行迁移状态与目标轮次不一致")
        if turns:
            stats["migrated_turns"] += 1
            stats["split_groups"] += len(turns) > 1
            targets.update(turns)
        for term in outcome["terms"]:
            stats["occurrences"] += 1
            stats["term_" + term["status"]] += 1
            if "new_turn" in term:
                stats["matched_occurrences"] += 1
                stats["cross_turn_occurrences"] += term["new_turn"] != term["end_turn"]
                stats["over_two_seconds"] += abs(term["shift_ms"]) > 2000
    log.write(line({"old_line": old_line, "train_line": train_line, "moves": results}))
    users = [
        [t, row["messages"][2 * t - 1]["content"]] for t in sorted(mix.hint_turns(row))
    ]
    if {t for t, _ in users} != targets:
        raise ValueError(f"旧训练集第 {old_line} 行注入结果与目标轮次不符")
    return users


def entities(root, part, stage):
    stats = Counter()
    db = root / "index" / entity_index.DB_NAME
    duplicates = set(orjson.loads((root / "clean/duplicates.json").read_bytes()))
    with (
        (root / "build" / part["id"] / "train.jsonl").open("rb") as train,
        (root / "clean" / part["id"] / "edits.jsonl").open("rb") as edits,
        (stage / "patches.jsonl").open("xb") as out,
        (stage / "migration.jsonl").open("xb") as log,
        (stage / "classes.bin").open("xb") as classes,
    ):
        for i, row, patch in overlay(train, edits):
            stats["rows"] += 1
            users = []
            if part["source"] != "residual":
                hit = entity_index.lookup(db, row["recast"]["source_audio"])
                if hit:
                    users = _inject(row, hit, stats, log, part["base"] + i, duplicates)
            if users:
                stats["output_hint_rows"] += 1
                stats["output_hint_turns"] += len(users)
            if patch or users:
                out.write(
                    line(
                        {
                            "row": i,
                            "edits": patch["edits"] if patch else [],
                            "users": users,
                        }
                    )
                )
            classes.write(bytes([mix_class(row, bool(users))]))
    return stats
