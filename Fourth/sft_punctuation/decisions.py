"""按整批 INCOMPLETE 位置的总数分配删除比例。工作进程数量和调度顺序不影响抽样。"""
from collections import Counter, defaultdict
import hashlib
import random

from artifacts import encoded, load, parallel, publish, read_candidates, save
from review import load_batch
from switch_rules import comma, validate_labels


def decide_batch(task):
    work, job, signature, expected, deletes = task
    packet = load_batch(work, job, signature)
    candidates = read_candidates(work, job)
    counts = Counter()
    pairs = defaultdict(Counter)
    decisions, failures, examples = [], [], {}
    for item, result in zip(candidates, packet["rows"]):
        line = item["source_line"]
        if line != result["source_line"]:
            raise RuntimeError(f"推理结果和候选行号不匹配，第 {line} 行")
        points = item["boundaries"]
        if "error" in result:
            failures.append(encoded({**item, **result}))
            counts["failed_rows"] += 1
            labels = {p["id"]: "UNCERTAIN" for p in points}
        else:
            labels = validate_labels(result["labels"], points)
        for point in points:
            label = labels[point["id"]]
            mark = point["original"]
            action = "kept"
            if label == "INCOMPLETE":
                if counts[label] in deletes:
                    mark, action = "", "removed"
                else:
                    mark, action = comma(point["from"]), "to_comma"
            point.update(decision=label, replacement=mark)
            counts.update([label, action])
            pairs[point["from"] + "->" + point["to"]].update([label, action])
            key = (label, action)
            if key not in examples:
                examples[key] = encoded(dict(source_line=line, text=item["text"], boundary=point))
        decisions.append(encoded(dict(source_line=line, sha256=item["sha256"],
                                      source_audio=item["source_audio"], boundaries=points)))
    if counts["INCOMPLETE"] != expected or counts["removed"] != len(deletes):
        raise RuntimeError(f"第 {job['id']} 批判断数量与推理汇总不一致")
    return b"".join(decisions), b"".join(failures), counts, dict(pairs), examples


def decide(args, manifest):
    work = args.work_dir
    inference = load(work / "inference.json")
    jobs = manifest["jobs"]
    sizes = inference["incomplete"]
    if inference["plan"] != manifest["signature"] or len(jobs) != len(sizes):
        raise ValueError("推理结果与筛选计划不匹配")
    total = sum(sizes)
    n = (total * args.delete_percent + 50) // 100
    selected = set(random.Random(args.seed).sample(range(total), n))

    def tasks():
        first = 0
        for job, size in zip(jobs, sizes):
            deletes = {i for i in range(size) if first+i in selected}
            yield work, job, inference["signature"], size, deletes
            first += size

    print(f"[分配] 不完整 {total:,} 处，改停顿 {total-n:,}，删除 {n:,}，{args.workers} 进程", flush=True)
    checksum = hashlib.sha256()
    totals = Counter()
    pairs = defaultdict(Counter)
    samples = Counter()
    with publish(work / "decisions.jsonl") as out, publish(work / "failed.jsonl") as failed, \
            publish(work / "examples.jsonl") as audit:
        for i, (rows, errors, counts, by_pair, examples) in enumerate(
                parallel(decide_batch, tasks(), args.workers), 1):
            checksum.update(rows)
            out.write(rows)
            failed.write(errors)
            totals.update(counts)
            for pair, values in by_pair.items():
                pairs[pair].update(values)
            for key, raw in examples.items():
                if samples[key] < 20:
                    audit.write(raw)
                    samples[key] += 1
            if i % 25 == 0 or i == len(jobs):
                print(f"[分配] {i:,}/{len(jobs):,} 批", flush=True)
        if (totals["removed"] != n or totals["to_comma"] != total-n
                or totals["kept"] + total != manifest["counts"]["periods"]):
            raise RuntimeError("标点总数校验失败")
    summary = dict(plan=manifest["signature"], inference=inference["signature"], seed=args.seed,
                   delete_percent=args.delete_percent, decisions_sha256=checksum.hexdigest(),
                   scan=manifest["counts"], decisions=totals, by_language_pair=pairs)
    save(work / "summary.json", summary)
    print(f"[决策完成] 保留 {totals['kept']:,} 处，推理失败保留原文 {totals['failed_rows']:,} 条，"
          f"审查结果 {work / 'summary.json'}", flush=True)
    return summary
