"""Freeze 8+4 segmentation answers and build a standalone, row-level remainder."""
from __future__ import annotations

from collections import Counter
import json

from bc_realign import resegment as pipe, resegment_share as share
from bc_realign.run import dump, load, sha


def _choose(primary, foreign):
    # Equal successful answers prefer the primary. A pending slot on either
    # host still deserves its outstanding attempt unless a success exists.
    def score(row):
        return ("cuts" in row, bool(row.get("pending")), row.get("retry_round", 0)
                if row.get("pending") else 0, row["attempts"] if row.get("pending") else 0)

    choices = [(host, row) for host, row in (("eight", primary), ("four", foreign)) if row is not None]
    return max(choices, key=lambda item: score(item[1])) if choices else (None, None)


def _freeze_part(work, part, sig, other, child, foreign, retries, stage, offset):
    name = part["name"]
    entries = pipe.read_part(work, part)
    primary = pipe.read_result(work, part, sig) if (work / "answers" / name).is_file() else None
    remote = pipe.read_result(other, child, foreign) if child else None
    for answers in (primary, remote):
        if answers is not None:
            share.validate(part, entries, answers, retries)
    decisions, todo, stats = [], [], Counter()
    for i, entry in enumerate(entries):
        meta = entry["meta"]
        if meta["merged_line"] != offset + i + 1:
            raise ValueError(f"{name} 第 {i+1} 行与原始行号不符")
        left, right = primary and primary[i], remote and remote[i]
        host, answer = _choose(left, right)
        record = dict(meta=meta, job_hash=sha(dump(entry["job"])) if "job" in entry else None,
                      origin=host, answer=answer)
        if left is not None and right is not None:
            stats["both"] += 1
            if left != right:
                record["alternate"] = left if host == "four" else right
            if "cuts" in left and "cuts" in right and left["cuts"] != right["cuts"]:
                stats["different_valid_cuts"] += 1
        if "job" not in entry:
            stats["invalid_source"] += 1
            record["answer"] = dict(error=entry["error"], attempts=0, source_error=True)
        elif answer is None:
            stats["unstarted"] += 1
            todo.append(dump(entry))
        elif answer.get("pending"):
            stats["pending"] += 1
            todo.append(dump(dict(entry, retry_seed=answer)))
        elif "cuts" in answer:
            stats["ready"] += 1
            stats["from_" + host] += 1
        else:
            # The model already exhausted its retries. Preserve the review
            # reason and raw output. It is not a valid alignment target.
            stats["review"] += 1
        decisions.append(dump(record))
    payload = b"".join(decisions)
    (stage / "decisions" / name).write_bytes(payload)
    return dict(name=name, count=len(entries), digest=sha(payload)), todo, stats


def split(work, other, output, workers):
    """Never merge into either old answers/ directory. Publish only a complete snapshot."""
    for source in (work, other):
        share.separate(source, output)
    with pipe.exclusive(work), pipe.new_dir(output) as stage:
        info, cfg, sig = share.checkpoint(work)
        if info["partial"] or "share" in info:
            raise ValueError("请指定完整 B/C 八卡工作目录，不能使用试跑或四卡导出目录")
        mapping, foreign = share.paired(info, cfg, sig, other)
        remote = pipe.manifest(other)
        if (other / "inputs").exists():
            raise ValueError("请传入四卡 pack 的结果快照，避免读取运行中的四卡工作目录")
        if not any(mapping.values()):
            raise ValueError("四卡快照为空，请检查路径和文件传输")
        # Detect a result-only pack that was only partially copied.
        if (other / "packed.json").exists():
            check_pack(other, remote)
        (stage / "decisions").mkdir()
        compact = stage / "remaining"
        parts, frozen, totals = [], [], Counter()
        print(f"[交接] 八卡 {len(info['parts']):,} 片，四卡已有 {sum(map(bool, mapping.values())):,} 片，"
              f"{workers} 进程逐行核对", flush=True)

        def tasks():
            offset = 0
            for part in info["parts"]:
                yield work, part, sig, other, mapping.get(part["name"]), foreign, cfg["retries"], stage, offset
                offset += part["count"]

        def open_lines():
            for i, (decision, todo, stats) in enumerate(
                    pipe.abc.audit.parallel(_freeze_part, tasks(), min(workers, len(info["parts"]))), 1):
                frozen.append(decision)
                totals.update(stats)
                if i % 50 == 0 or i == len(info["parts"]):
                    print(f"[交接] {i}/{len(info['parts'])} 片，通过 {totals['ready']:,}，"
                          f"待重试 {totals['pending']:,}，未开始 {totals['unstarted']:,}", flush=True)
                yield from todo

        for (batch,) in pipe.chunks(open_lines(), pipe.PART_SIZE):
            name = f"{len(parts):06d}.jsonl"
            data = b"".join(batch)
            (compact / "inputs").mkdir(parents=True, exist_ok=True)
            (compact / "inputs" / name).write_bytes(data)
            parts.append(dict(name=name, digest=sha(data), count=len(batch)))
        remaining = totals["pending"] + totals["unstarted"]
        if (sum(p["count"] for p in parts) != remaining or totals["invalid_source"] != info["invalid"]
                or totals["ready"] + totals["review"] + remaining != info["jobs"]):
            raise ValueError("交接总数与八卡清单不符")
        child_sha = None
        if remaining:
            transfer = dict(remote["share"], kind="remaining", pending=totals["pending"],
                            decisions=sha(dump(frozen)))
            child = dict(version=1, partial=True, rows=remaining, jobs=remaining, invalid=0,
                         has_index=info["has_index"], parts=parts, share=transfer)
            (compact / "manifest.json").write_bytes(dump(child))
            child_sha = sha(dump(child))
            (compact / "assignment.json").write_bytes(dump(dict(manifest=child_sha)))
            share.bundle_code(compact)
        counts = {key: totals[key] for key in ("ready", "from_eight", "from_four", "review", "invalid_source",
                                               "pending", "unstarted", "both", "different_valid_cuts")}
        summary = dict(version=1, parent=sig, remote=foreign, code=cfg["code"], rows=info["rows"],
                       counts=counts, remaining=remaining, manifest_sha256=child_sha, parts=frozen)
        (stage / "summary.json").write_bytes(dump(summary))
        (stage / "report.md").write_text(
            "# 两机切分交接\n\n"
            f"总行数 {info['rows']:,}。通过 {totals['ready']:,}，其中采用八卡 {totals['from_eight']:,}，"
            f"采用四卡 {totals['from_four']:,}。两端均有断点 {totals['both']:,}，"
            f"其中合法切点不同 {totals['different_valid_cuts']:,}，优先八卡，另一份也保存在 decisions。\n\n"
            f"四卡补跑 {remaining:,}，含未开始 {totals['unstarted']:,}、待重试 {totals['pending']:,}。"
            f"旧最终复核 {totals['review']:,}，源数据异常 {totals['invalid_source']:,}，保留原行并单列。\n",
            encoding="utf-8")
    print(f"[交接完成] 首批可标注 {totals['ready']:,}，四卡补跑 {remaining:,}，见 {output / 'report.md'}",
          flush=True)
    return summary


def check_pack(folder, info):
    contents = load(folder / "packed.json")
    actual = [p["name"] for p in info["parts"] if (folder / "answers" / p["name"]).is_file()]
    if contents != dict(manifest=sha(dump(info)), parts=actual):
        raise ValueError(f"打包清单与已传回的结果不匹配，请完整复制 {folder}")


def snapshot_info(folder):
    info = load(folder / "summary.json")
    totals = info["counts"]
    if (info["version"] != 1 or info["code"] != pipe.code_id()
            or info["rows"] != sum(x["count"] for x in info["parts"])
            or info["remaining"] != totals["unstarted"] + totals["pending"]
            or info["rows"] != totals["ready"] + totals["review"] + totals["invalid_source"] + info["remaining"]):
        raise ValueError("交接快照总数或推理版本不匹配")
    return info


def returned_info(folder, info, other):
    """Only accept the exact exported assignment, even if job counts coincide."""
    child = pipe.manifest(folder / "remaining")
    remote, sig = share.helper(other)
    if (child != remote or sha(dump(child)) != info["manifest_sha256"] or child["rows"] != info["remaining"]
            or child["share"].get("kind") != "remaining" or child["share"]["parent"] != info["parent"]
            or child["share"]["decisions"] != sha(dump(info["parts"]))):
        raise ValueError("四卡补跑结果与本次交接快照不匹配")
    check_pack(other, remote)
    if any(not (other / "answers" / p["name"]).is_file() for p in child["parts"]):
        raise ValueError("四卡补跑结果缺片")
    return child, sig


def _returned(folder, info, other):
    child, sig = returned_info(folder, info, other)
    for part in child["parts"]:
        entries = pipe.read_part(folder / "remaining", part)
        results = pipe.read_result(other, part, sig)
        # The parallel projection workers validate each cut on the original
        # source text. Do not serialize the same expensive check here.
        share.validate(part, entries, results, child["share"]["policy"]["retries"], check_cuts=False)
        for entry, result in zip(entries, results, strict=True):
            if result.get("pending") or result["attempts"] < entry.get("retry_seed", {}).get("attempts", 0):
                raise ValueError(f"补跑结果仍在等待重试或尝试次数回退 {part['name']}")
            yield entry, result


def decisions(folder, info, other=None):
    """One slot per original merged line. None means that the other wave owns it."""
    returned = _returned(folder, info, other) if other is not None else None
    number = opened = 0
    for i, part in enumerate(info["parts"]):
        if part["name"] != f"{i:06d}.jsonl":
            raise ValueError("快照分片错序")
        data = (folder / "decisions" / part["name"]).read_bytes()
        rows = data.splitlines()
        if sha(data) != part["digest"] or len(rows) != part["count"]:
            raise ValueError(f"交接快照分片损坏 {part['name']}")
        for raw in rows:
            record = json.loads(raw)
            number += 1
            if record["meta"]["merged_line"] != number:
                raise ValueError(f"快照第 {number} 行错序")
            answer = record["answer"]
            todo = answer is None or answer.get("pending")
            opened += bool(todo)
            if bool(todo) != (returned is not None):
                yield None
                continue
            if returned is not None:
                item = next(returned, None)
                if (item is None or item[0]["meta"] != record["meta"]
                        or sha(dump(item[0]["job"])) != record["job_hash"] or item[0].get("retry_seed") != answer):
                    raise ValueError(f"第 {number} 行与补跑包的任务或重试状态不一致")
                answer = item[1]
            yield record["meta"], record["job_hash"], answer
    if opened != info["remaining"] or number != info["rows"] or (returned and next(returned, None)):
        raise ValueError("快照中待补行数或补跑结果数量不一致")
