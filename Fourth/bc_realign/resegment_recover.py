"""CPU-only migration of signed B/C checkpoints. Never mutate the old answers."""
from __future__ import annotations

from collections import Counter
import re
from time import monotonic

from bc_realign import resegment as pipe, resegment_text as text
from bc_realign.resegment_response import checked_cuts
from bc_realign.run import dump, load, sha


def _restore(job, old):
    attempts = old["attempts"]
    if type(attempts) is not int or attempts < 0:
        raise ValueError("旧断点的推理次数无效")
    if "error" not in old:
        # A success must still pass the unchanged boundary rules.
        cuts = old["cuts"]
        if not isinstance(cuts, list) or len(cuts) != len(job["blocks"]) or old.get("pending"):
            raise ValueError("旧成功断点与原文块数或状态不匹配")
        for n, (block, ends) in enumerate(zip(job["blocks"], cuts), 1):
            text._check(block, job["terms"], ends, n)
        return old, "kept"
    raw = old.get("raw")
    reason = old["error"]
    # Old versions kept at most 4096 characters. Do not accept a possible
    # prefix of a longer completion or a generation stopped by the token cap.
    if isinstance(raw, str) and 0 < len(raw) < 4096 and reason != "Qwen response reached token limit":
        try:
            cuts, regrouped = checked_cuts(job, raw)
        except ValueError as exc:
            reason = str(exc)[:512]
        else:
            item = dict(cuts=cuts, attempts=attempts, recovered=True, regrouped=regrouped)
            if "prompt_level" in old:
                item["prompt_level"] = old["prompt_level"]
            return item, "recovered"
    carry = dict(old, error=reason, pending=True)
    carry.pop("retry_round", None)  # A new recovery pass has its own retry budget.
    return carry, "pending"


def _part(old_work, stage, part, old_signature, signature):
    entries = pipe.read_part(old_work, part, copy_to=stage)
    stats, reasons = Counter(), Counter()
    stats["rows"] = len(entries)
    stats["source_errors"] = sum("job" not in entry for entry in entries)
    if not (old_work / "answers" / part["name"]).is_file():
        stats["unstarted"] = len(entries) - stats["source_errors"]
        return stats, reasons
    previous = pipe.read_result(old_work, part, old_signature)
    stats["old_parts"] = 1
    results = []
    for entry, old in zip(entries, previous, strict=True):
        if "job" not in entry:
            # Invalid source slots must never be sent to Qwen.
            results.append(dict(error=entry["error"], attempts=0, source_error=True))
            continue
        try:
            answer, category = _restore(entry["job"], old)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{part['name']} 合并行 {entry['meta']['merged_line']} 旧断点异常，{exc}") from exc
        results.append(answer)
        stats[category] += 1
        if category == "pending":
            reasons[re.sub(r"\d+", "#", answer["error"])] += 1
    pipe.write_result(stage, part, signature, results)
    return stats, reasons


def recover(old_work, output, workers=32, retries=1):
    """Copy immutable inputs and upgrade only complete, verified answer files."""
    if workers < 1 or retries < 0:
        raise ValueError("进程数需为正，重试次数不能为负")
    if old_work.resolve() in output.resolve().parents:
        raise ValueError("新目录请放在旧工作目录之外")
    started = monotonic()
    totals, reasons = Counter(), Counter()
    with pipe.exclusive(old_work), pipe.new_dir(output) as stage:
        info = pipe.manifest(old_work)
        old = load(old_work / "inference.json")
        if old["manifest"] != sha(dump(info)):
            raise ValueError("旧推理配置和分片清单不匹配")
        current = pipe.code_id()
        if any(old["code"].get(key) != current[key] for key in ("resegment_text.py", "text_screen.py")):
            raise ValueError("旧断点原文映射或切点校验规则不同，不能直接复用")
        if not (old_work / "answers").is_dir():
            raise ValueError("找不到旧断点 answers 目录")
        old_signature = sha(dump(old))
        migrated = dict(info, recovered_from=old_signature)
        # Retain the exact original model/weights, TP and context settings.
        # A new signature binds every migrated answer to the new run.
        config = dict(old, manifest=sha(dump(migrated)), code=current, retries=retries)
        signature = sha(dump(config))
        (stage / "inputs").mkdir()
        (stage / "answers").mkdir()
        (stage / "manifest.json").write_bytes(dump(migrated))
        (stage / "inference.json").write_bytes(dump(config))
        parts = info["parts"]
        print(f"[恢复] {len(parts):,} 片，{workers} 个 CPU 进程，新目录 {output}", flush=True)
        tasks = ((old_work, stage, part, old_signature, signature) for part in parts)
        stream = pipe.abc.audit.parallel(_part, tasks, min(workers, len(parts)))
        for index, (stats, errors) in enumerate(stream, 1):
            totals.update(stats)
            reasons.update(errors)
            if index % 20 == 0 or index == len(parts):
                print(f"[恢复] {index:,}/{len(parts):,} 片，保留成功 {totals['kept']:,}，"
                      f"CPU 恢复 {totals['recovered']:,}，旧失败待推理 {totals['pending']:,}，"
                      f"未跑 {totals['unstarted']:,}，累计 {monotonic()-started:.1f}s", flush=True)
        jobs = sum(totals[key] for key in ("kept", "recovered", "pending", "unstarted"))
        if jobs != info["jobs"] or totals["source_errors"] != info["invalid"] or totals["rows"] != info["rows"]:
            raise ValueError("恢复结果与输入行数不一致")
        report = dict(source=str(old_work.resolve()), old_signature=old_signature, signature=signature,
                      parts=len(parts), old_parts=totals["old_parts"], rows=info["rows"],
                      kept=totals["kept"], recovered=totals["recovered"], pending=totals["pending"],
                      unstarted=totals["unstarted"], source_errors=totals["source_errors"],
                      to_infer=totals["pending"] + totals["unstarted"], pending_reasons=reasons,
                      retries=retries)
        (stage / "recovery.json").write_bytes(dump(report))
    print(f"[恢复完成] 复用 {report['kept'] + report['recovered']:,} 行，后续待送模 {report['to_infer']:,} 行，"
          f"源数据异常 {report['source_errors']:,} 行。请对 {output} 运行 infer，无需 --retry-failed", flush=True)
    return report
