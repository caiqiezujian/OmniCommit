"""Replay the same recordings. Only evidence from the new run seeds its full job."""
from __future__ import annotations

from collections import Counter
from copy import copy
import json
from pathlib import Path
import shutil

from bc_realign import phrase_timing, quality, run


def _compare_keys(plan):
    keys = ("phrases", "audio_root", "audio_map_sha256", "align", "ctc", "mms_fa")
    if not phrase_timing.is_native(plan.get("alignment_policy")):
        keys += ("asr", "multilingual_global", "similarity")
    return keys


def _reference(args, plan):
    """Compare a completed pilot directly, even if the first job has since advanced."""
    root = args.pilot_reference
    previous = run.load(root / "pilot/plan.json")
    run.check_inputs(previous)
    report = run.load(root / "reports/pilot/comparison.json")
    if (not report["after"]["complete"] or previous["pilot_rows"] != args.pilot_rows or
            report["rows"] != report["after"]["counts"]["rows"] or not 0 < report["rows"] <= args.pilot_rows):
        raise ValueError("参照试跑未完成或 --pilot-rows 与原试跑不符")
    for key in ("sources", "prepared", *_compare_keys(plan)):
        if previous.get(key) != plan.get(key):
            raise ValueError(f"参照试跑的 {key} 与本次不一致")
    full = {p["name"]: p for p in plan["parts"]}
    selected = []
    rows = 0
    for part in previous["parts"]:
        source = full.pop(part["name"], None)
        if (not source or dict(source, end=part["end"]) != part
                or not source["start"] < part["end"] <= source["end"]):
            raise ValueError(f"参照试跑不是当前分片前缀 {part['name']}")
        path = root / "pilot/align" / (part["name"] + ".jsonl")
        with path.open("rb") as evidence, _phrases(plan, part) as src:
            src.seek(part["start"])
            while src.tell() < part["end"]:
                raw, line = src.readline(), evidence.readline()
                if (not raw or not line.endswith(b"\n") or src.tell() > part["end"]
                        or run.sha(raw) != run.load_hash(line)):
                    raise ValueError(f"参照试跑断点与原文不一致 {path}")
                rows += 1
            if evidence.readline():
                raise ValueError(f"参照试跑分片有多余行 {path}")
        selected.append((part, path))
    if rows != report["rows"]:
        raise ValueError("参照试跑数量与报告不一致")
    return selected, rows


def _prefixes(args, plan):
    old = args.reuse_from / "first"
    previous = run.load(old / "plan.json")
    run.check_inputs(previous)
    for key in ("parts", *_compare_keys(plan)):
        if previous.get(key) != plan.get(key):
            raise ValueError(f"试跑需要和旧任务使用相同的 {key}，请核对路径、分片数和参数")

    # Follow the largest-first scheduling order, drawing from multiple GPUs
    # instead of benchmarking only the first recording type in the corpus.
    available = []
    for part in sorted(plan["parts"], key=lambda p: p["start"] - p["end"]):
        path = old / "align" / (part["name"] + ".jsonl")
        if not path.is_file():
            path = path.with_suffix(".partial")
        if path.is_file():
            available.append((part, path))
    if not available:
        raise ValueError("旧目录缺少可对照的声学断点，请核对 --reuse-from")
    devices = min(len(args.gpus.split(",")), len(available))
    width = (args.pilot_rows + devices - 1) // devices
    selected, count = [], 0
    for part, path in available:
        if count == args.pilot_rows:
            break
        rows = 0
        with path.open("rb") as old_rows, _phrases(plan, part) as src:
            src.seek(part["start"])
            while rows < width and count < args.pilot_rows:
                line = old_rows.readline()
                if not line.endswith(b"\n"):
                    break
                raw = src.readline()
                if not raw or src.tell() > part["end"] or run.sha(raw) != json.loads(line)["source_sha256"]:
                    raise ValueError(f"旧声学断点与短语不一致 {path} 第 {rows+1} 行")
                rows += 1
                count += 1
            if rows:
                selected.append((dict(part, end=src.tell()), path))
    if not count:
        raise ValueError("旧断点没有完整行")
    return selected, count


def _phrases(plan, part):
    return (Path(plan["phrases"]) / (part["grade"] + ".jsonl")).open("rb")


def compare(args, plan, index):
    """Independent pilot plan; the full run always keeps its original shard endpoints."""
    reference = getattr(args, "pilot_reference", None)
    selected, count = _reference(args, plan) if reference else _prefixes(args, plan)
    trial = copy(args)
    trial.work = args.root / "pilot"
    trial.work.mkdir(exist_ok=True)
    subset = dict(plan, parts=[p for p, _ in selected], partial=True, pilot_rows=args.pilot_rows)
    if reference:
        subset["reference"] = dict(root=str(reference), files=[run.fingerprint(path) for _, path in selected])
        print(f"[对照来源] {reference / 'pilot/align'}", flush=True)
    run.pin(trial.work / "plan.json", subset)
    print(f"[同批试跑] 选择旧断点 {len(selected)} 片共 {count:,} 行，原始断点不写入", flush=True)
    run.launch(trial, subset)

    before, after = (quality.Stats(count, index["overlap_index"]) for _ in range(2))
    transitions = Counter()
    regressions = []
    native = phrase_timing.is_native(plan.get("alignment_policy"))
    actions = None
    if plan.get("alignment_policy") == phrase_timing.SWITCH:
        from .switch_report import Pilot
        actions = Pilot(plan)
    preview, paired = [], Counter()
    for part, path in selected:
        target = trial.work / "align" / (part["name"] + ".jsonl")
        with path.open("rb") as old, target.open("rb") as new, _phrases(plan, part) as src:
            src.seek(part["start"])
            while src.tell() < part["end"]:
                raw = src.readline()
                job = json.loads(raw)
                prev, curr = json.loads(old.readline()), json.loads(new.readline())
                if not prev["source_sha256"] == curr["source_sha256"] == run.sha(raw):
                    raise ValueError(f"试跑输入、旧结果、新结果错位 {path}")
                before.add(job, prev)
                after.add(job, curr)
                if actions is not None:
                    actions.add(job, curr)
                if native and not job.get("issue"):
                    if "joint_check" in prev:
                        old_ok = bool(prev["joint_check"].get("valid"))
                        if curr["issues"] or (actions and curr["switch_check"]["outcome"] != "new"):
                            paired["previous_only" if old_ok else "neither"] += 1
                        else:
                            paired["both" if old_ok else "current_only"] += 1
                    if not curr["issues"] and not curr.get("retained_row") and len(preview) < 64:
                        from bc_realign.precut import timestamps
                        sample = {k: job[k] for k in ("merged_line", "grade", "grade_line", "original_line", "audio")}
                        sample.update(timestamps=timestamps(job, curr, annotated=True),
                                      native_check=curr["native_check"])
                        if actions:
                            sample.update(switch_check=curr["switch_check"], runs=curr["runs"])
                        preview.append(run.dump(sample))
                if job.get("issue") and not (actions and curr.get("retained_row")):
                    transitions["not_aligned"] += 1
                elif prev["issues"] and not curr["issues"]:
                    transitions["recovered"] += 1
                elif not prev["issues"] and curr["issues"]:
                    transitions["regressed"] += 1
                    regressions.append(job["merged_line"])
                else:
                    transitions["failed_both" if curr["issues"] else "passed_both"] += 1
            if src.tell() != part["end"] or new.readline():
                raise ValueError("试跑行数与计划不一致")
    if sum(transitions.values()) != count:
        raise ValueError("同批对照行数不符")
    if reference:
        run.check_inputs(dict(sources=subset["reference"]["files"]))
        pinned = run.load(reference / "reports/pilot/comparison.json")["after"]
        if before.counts != pinned["counts"] or before.issues != pinned["issues"]:
            raise ValueError("参照试跑的统计与保存的报告不符")
    folder = args.root / "reports/pilot"
    quality.write(folder, after, "pilot", complete=True)
    comparison = dict(rows=count, before=before.summary(True), after=after.summary(True),
                      transitions=transitions, regressed_merged_lines=regressions)
    if native:
        comparison["paired_native"] = paired
        quality.atomic(folder / "preview.jsonl", b"".join(preview))
    if actions:
        comparison["recast"] = actions.stats
        quality.atomic(folder / "action_changes.jsonl", b"".join(actions.changes))
    quality.atomic(folder / "comparison.json", run.dump(comparison))
    lines = ["# 同批短语时间对照" if native else "# 旧版与新版同一批录音对照", "",
             f"参照目录 `{reference or args.reuse_from}`，本次策略 `{plan.get('alignment_policy', '未标明')}`。", "",
             f"共 {count:,} 行，切分或源数据异常且未恢复 {transitions['not_aligned']:,} 行。"
             "这些是旧断点里的分片前缀，不能当成全量随机样本。", ""]
    if actions:
        t = after.timing
        lines.extend([f"参照流程最终通过 {before.counts['passed']:,} 行。本次全部重标 {t['switch_new']:,} 行，"
                      f"含回退可用 {after.counts['passed']:,} 行，待复核 {t['switch_pending']:,} 行。",
                      "回退保留的行不计为全部重标。时间结构通过不代表已经确认真实语音边界。"])
        if paired:
            lines.extend(["", f"参照有整条预测的 {sum(paired.values()):,} 行中，旧原生时间规则通过 "
                          f"{paired['both']+paired['previous_only']:,} 行，本次完全重标 "
                          f"{paired['both']+paired['current_only']:,} 行，二者均满足 {paired['both']:,} 行。"])
        lines.extend(quality.native_report(t))
        lines.extend(actions.lines())
        lines.extend(["", f"preview.jsonl 保留 {len(preview)} 条有新时间的示例。完整统计见 latest.md。"])
    elif native:
        checked = count-transitions["not_aligned"]
        lines.extend(["以下单独比较原生时间规则，不能据此推断语音识别准确率。", "",
                      f"参照流程最终通过 {before.counts['passed']:,} 行。本次进入对齐 {checked:,} 行，"
                      f"时间结构通过 {after.counts['passed']:,} 行，对齐异常 {after.counts['failed']:,} 行，"
                      f"通过率 {quality._rate(after.counts['passed'], checked)}。"])
        if paired:
            lines.extend(["", f"旧版有整条预测对照的 {sum(paired.values()):,} 行中，旧版原生时间规则通过 "
                          f"{paired['both']+paired['previous_only']:,} 行。两次均通过 {paired['both']:,} 行，"
                          f"仅旧版通过 {paired['previous_only']:,} 行，仅本次通过 {paired['current_only']:,} 行，"
                          f"均未通过 {paired['neither']:,} 行。"])
        lines.extend(quality.native_report(after.timing))
        lines.extend(["", f"preview.jsonl 保留了 {len(preview)} 条通过示例。完整统计见 latest.md。"])
    else:
        _strict_report(lines, before, after, transitions)
    report = "\n".join(lines) + "\n"
    quality.atomic(folder / "comparison.md", report.encode())

    # Copy only verified NEW prefixes. No hard links, no truncation of later
    # progress, no sealed full shards. Normal resume checks each line again.
    align = args.work / "align"
    align.mkdir(exist_ok=True)
    for part, _ in selected:
        sealed = align / (part["name"] + ".jsonl")
        prefix = sealed.with_suffix(".partial")
        if not sealed.exists() and not prefix.exists():
            with (trial.work / "align" / sealed.name).open("rb") as src, prefix.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    follow = "确认后运行 align_only.py first。" if native else "确认质量后移除试跑参数，保留 --alignment-policy。"
    if actions:
        follow = "检查后运行 align_switch.py first，保留当前工作目录。"
    print(report + f"[试跑完成] {folder / 'comparison.md'}。{follow}", flush=True)
    return comparison


def _strict_report(lines, before, after, transitions):
    lines.extend(["| 指标 | 旧版 | 新版 |", "|---|---:|---:|",
                  f"| 声学通过 | {before.counts['passed']:,} | {after.counts['passed']:,} |",
                  f"| 声学未通过 | {before.counts['failed']:,} | {after.counts['failed']:,} |"])
    for key in sorted(set(before.issues) | set(after.issues)):
        lines.append(f"| {key} | {before.issues[key]:,} | {after.issues[key]:,} |")
    lines.extend(["", "## 重试及失败明细", "", "一条录音可包含多个说话段。重叠两侧可能各记一次。", "",
                  "| 指标 | 旧版 | 新版 |", "|---|---:|---:|"])
    for key, label in (("retried_rows", "重试录音"), ("retry_passed_rows", "重试后声学通过的录音"),
                       ("edge_runs", "搜索触边段"),
                       ("overlap_runs", "预测重叠段"), ("guarded_runs", "限制重试窗口的段"),
                       ("shared_pairs", "同短语共享区间的词对")):
        lines.append(f"| {label} | {before.timing[key]:,} | {after.timing[key]:,} |")
    for key in sorted(set(before.rejected) | set(after.rejected)):
        lines.append(f"| {key} 段 | {before.rejected[key]:,} | {after.rejected[key]:,} |")
    lines.extend(quality.joint_report(after.timing))
    lines.extend(["", f"恢复通过 {transitions['recovered']:,} 行，原通过现失败 {transitions['regressed']:,} 行，"
                  f"两版都通过 {transitions['passed_both']:,} 行，两版都失败 {transitions['failed_both']:,} 行。",
                  "异常原因可重叠。复核原通过现失败的行号见 comparison.json 中的 regressed_merged_lines。",
                  "时间校正、长短语和分语种统计见 latest.md。声学通过后还要重建并筛选。"])
