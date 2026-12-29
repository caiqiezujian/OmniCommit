"""Score stored transcripts and publish one ordered, non-destructive action per candidate."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
from heapq import merge
from pathlib import Path
from tempfile import TemporaryDirectory

import orjson

from zero_asr import checkpoint as ck

from . import match
from .screen import ordered, signature

REASONS = {
    **match.REASONS,
    "itn_match": "首轮候选端归一化后匹配",
    "head_suspect": "开头疑似多字，归一化后仍不匹配",
    "head_number": "开头仅有数字疑点，归一化后仍不确定",
    "short_tail": "末尾归一化后仍有疑点，音频不超过短音频阈值",
    "read_error": "二次取窗或读取失败",
    "asr_error": "二次识别失败",
    "overlap": "末段与其他标注交叠，无法可靠分离",
    "mixed_last": "最后一个外层语义块含换人或换语种",
    "partial_ref": "复核窗未完整覆盖末块",
    "too_short_after_trim": "去掉最后一块后无有效正文或保留区间太短",
}


def classify(job, second, min_ms):
    """Only one outer semantic block may be removed. Never infer a per-character cut."""
    if "error" in second:
        evidence = {"action": "review", "reason": second["error"]}
    else:
        evidence = match.decide(
            second["blocks"], second["lang"], second["text"], job["tail"], second["language"]
        )
    action, reason = evidence["action"], evidence["reason"]
    head = job["itn"].get("head")
    if action in ("trim_tail", "drop"):
        for key in ("mixed_last", "overlap", "partial_ref"):
            if second.get(key):
                action, reason = "review", key
                break
    if action == "trim_tail":
        end = second["previous_end_ms"]
        if second["block_count"] < 2:
            action, reason = "drop", "too_short_after_trim"
        elif not second["has_previous"]:
            action, reason = "review", "unstable_previous"
        elif not 0 < end <= second["last_start_ms"] < second["duration_ms"]:
            action, reason = "review", "overlap"
        elif end - max(0, second["first_start_ms"]) < min_ms:
            action, reason = "drop", "too_short_after_trim"
    if action in ("keep", "trim_tail") and head and not head["matched"]:
        action, reason = "review", "head_number"
    record = dict(job, action=action, reason=reason, alignment=evidence, second=second)
    if action == "trim_tail":
        record["trim"] = {
            "remove_block": second["block_count"],
            "keep_blocks": second["block_count"] - 1,
            "remove_text": second["blocks"][-1],
            "keep_audio_ms": [0, end],
        }
    return record


def _batch(task):
    root, part, min_ms = task
    with (root / "jobs.jsonl").open("rb") as f:
        jobs = ck.read_block(f, part)
    rows = []
    with ck.result_file(root, part).open("rb") as answers:
        for job, raw in zip(jobs, answers, strict=True):
            answer = orjson.loads(raw)
            if not raw.endswith(b"\n") or any(job[k] != answer[k] for k in ("line", "audio", "source_sha256")):
                raise ValueError(f"复跑分片 {part['id']} 与预筛行不匹配")
            rows.append(classify(job, answer, min_ms))
    return rows


def _rows(args, state):
    parts = state["parts"]
    if not parts:
        return
    tasks = ((args.output_dir, part, args.min_keep_ms) for part in parts)
    for i, rows in enumerate(ordered(_batch, tasks, min(args.workers, len(parts))), 1):
        yield from rows
        if i == 1 or i % 25 == 0 or i == len(parts):
            print(f"[判定] 已比较 {i:,}/{len(parts):,} 个复跑分片", flush=True)


ACTIONS = {
    "keep": "完整保留",
    "drop": "建议整条排除",
    "trim_tail": "建议去掉最后一个语义块",
    "review": "单列待复核",
}


def describe(s):
    c = Counter(s["screen"])
    lines = [
        "# 首尾 ITN 与末尾复跑",
        "",
        (
            f"原始清单共 {s['total']:,} 条。本轮候选 {s['candidates']:,} 条，"
            f"其余 {s['untouched']:,} 条未参与本轮判定。所有记录按时间戳文件行号计数。"
        ),
        "",
        (
            f"开头疑似 {c['head_suspect_candidates']:,} 条，另有数字疑点 {c['head_number_candidates']:,} 条，"
            f"归一化后开头匹配 {c['head_matched']:,} 条。"
        ),
        (
            f"末尾疑似 {c['tail_suspect_candidates']:,} 条，另有数字疑点 {c['tail_number_candidates']:,} 条，"
            f"归一化后末尾匹配 {c['tail_matched']:,} 条。首尾可重叠。"
        ),
        "",
        (
            f"预筛直接保留 {c['itn_match']:,} 条，开头排除 {c['head_suspect']:,} 条，"
            f"末尾异常且 ≤ {s['short_ms'] / 1000:g} 秒排除 {c['short_tail']:,} 条。"
        ),
        (
            f"复跑任务 {c['tail_unresolved']:,} 条，使用干声 {s['tracks'].get('clean', 0):,} 条，"
            f"取窗或模型失败 {s['failures']:,} 条。去尾后至少保留 {s['min_keep_ms'] / 1000:g} 秒标注跨度。"
        ),
        "",
        "| 候选处理建议 | 总数 | 其中复跑 |",
        "|---|---:|---:|",
    ]
    for k, label in ACTIONS.items():
        lines.append(f"| {label} | {s['counts'][k]:,} | {s['rechecked'].get(k, 0):,} |")
    lines.extend(["", "## 最终原因", ""])
    for k, n in s["reasons"].most_common():
        lines.append(f"- {REASONS[k]}　{n:,} 条")
    lines += [
        "",
        "同一 ASR 在不同窗口下仍可能出现相同误识别。判定仅为筛选建议。",
        "本轮未改写录音、时间戳、训练标签或首轮结果。keep.jsonl 只含候选中的保留项。",
    ]
    return "\n".join(lines) + "\n"


def publish(args, src, state):
    root = args.output_dir
    counts = Counter(dict.fromkeys(ACTIONS, 0))
    reasons, tracks, repeated = Counter(), Counter(), Counter()
    languages = defaultdict(Counter)
    previous = 0
    with TemporaryDirectory(dir=root) as tmp, ExitStack() as stack:
        folder = Path(tmp)
        streams = {k: stack.enter_context((folder / (k + ".jsonl")).open("wb")) for k in ACTIONS}
        first = stack.enter_context((root / "screened.jsonl").open("rb"))
        for row in merge(map(orjson.loads, first), _rows(args, state), key=lambda r: r["line"]):
            n = row["line"]
            if not previous < n <= state["total"]:
                raise ValueError(f"候选行号 {n} 重复或越界")
            previous = n
            action, reason = row["action"], row["reason"]
            row["explanation"] = REASONS[reason]
            counts[action] += 1
            reasons[reason] += 1
            edge = "head" if reason.startswith("head_") else "tail" if "tail" in row else "head"
            languages[row[edge].get("lang") or "?"][action] += 1
            if "second" in row:
                repeated[action] += 1
                tracks[row["second"].get("track", "unavailable")] += 1
            streams[action].write(ck.line(row))
        stack.close()
        c = state["counts"]
        if sum(counts.values()) != c.get("candidates", 0) or sum(repeated.values()) != c.get(
            "tail_unresolved", 0
        ):
            raise ValueError("预筛与最终判定数量不符")
        if state["identity"] != signature(args, src):
            raise ValueError("处理期间输入发生变化，未发布报告")
        s = {
            "total": state["total"],
            "candidates": sum(counts.values()),
            "untouched": state["total"] - sum(counts.values()),
            "short_ms": args.short_ms,
            "min_keep_ms": args.min_keep_ms,
            "context_ms": args.context_ms,
            "screen": c,
            "counts": counts,
            "reasons": reasons,
            "tracks": tracks,
            "rechecked": repeated,
            "failures": reasons["asr_error"] + reasons["read_error"],
            "languages": languages,
            "source": state["identity"]["source"][0],
            "model": orjson.loads((root / "model.json").read_bytes())["model"] if state["parts"] else None,
        }
        (folder / "report.md").write_text(describe(s), encoding="utf-8")
        (folder / "summary.json").write_bytes(orjson.dumps(s, option=orjson.OPT_INDENT_2) + b"\n")
        dest = root / "report"
        dest.mkdir(exist_ok=True)
        for name in [*(k + ".jsonl" for k in ACTIONS), "report.md", "summary.json"]:
            (folder / name).replace(dest / name)
    print("[完成]", "，".join(f"{v} {counts[k]:,}" for k, v in ACTIONS.items()), dest / "report.md", flush=True)
    return s
